"""Deaf Mode: live ASL letter recognition from the webcam, sign-to-text, and practice.

Per video frame (Packet 6):
    webcam frame -> MediaPipe HandLandmarker (Tasks API, IMAGE mode)
    -> utils.landmarks.extract_features (63 values, the same function used in training)
    -> saved classifier (models/sign_model.joblib) -> letter + confidence
    -> majority vote over the last VOTE_WINDOW frames (no flicker)
No camera frame is ever saved to disk (proposal NFR4).
"""

import logging
import random
import threading
import time
from collections import Counter, deque
from pathlib import Path

import av
import cv2
import joblib
import mediapipe as mp
import numpy as np
import streamlit as st
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from utils.landmarks import extract_features

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "sign_model.joblib"
HAND_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

SIGN_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K"]
CONFIDENCE_THRESHOLD = 0.6   # frames below this confidence count as "unclear"
VOTE_WINDOW = 10             # number of recent frames used for the majority vote
VOTE_MIN_COUNT = 6           # a letter must win at least this many of the last VOTE_WINDOW frames
NO_HAND_FRAMES = 5           # this many frames in a row without a hand -> "No hand detected"
STABLE_SECONDS = 2.0         # a letter must stay steady this long before it is accepted
LIVE_TIMEOUT_SECONDS = 2.0   # no new frames for this long -> camera counts as stopped
REFRESH_SECONDS = 0.5        # how often the panels re-read the live result

# Set by the page on every run. When mirror is on, the camera image is flipped left-right
# before recognition. Use it to test whether the camera orientation matches the training images.
SETTINGS = {"mirror": False}

RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}

HINTS = {
    "A": "Make a fist. The thumb rests against the side of the index finger.",
    "B": "Hold the hand flat, fingers together and straight up. Fold the thumb across the palm.",
    "C": "Curve the whole hand into a C shape, as if holding a small ball.",
    "D": "Index finger points up. Touch the thumb to the middle finger, other fingers curled.",
    "E": "Curl all fingers down so the fingertips touch the thumb.",
    "F": "Touch the index fingertip to the thumb tip. The other three fingers point up.",
    "G": "Point the index finger sideways, with the thumb extended alongside it.",
    "H": "Index and middle fingers together, pointing sideways. Other fingers curled.",
    "I": "Make a fist with only the little finger raised.",
    "K": "Index and middle fingers up in a V. The thumb sits between them and touches the middle finger.",
}


def _stopped_result():
    return {"letter": None, "status": "stopped", "confidence": 0.0,
            "raw_letter": None, "raw_confidence": 0.0, "updated": 0.0}


class LiveResult:
    """Latest recognition result. Written by the video thread, read by the page.

    letter/status/confidence: smoothed result (after the majority vote).
    raw_letter/raw_confidence: the classifier's top answer for this single frame, before smoothing.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._data = _stopped_result()

    def set(self, letter, status, confidence, raw_letter=None, raw_confidence=0.0):
        with self._lock:
            self._data = {"letter": letter, "status": status, "confidence": confidence,
                          "raw_letter": raw_letter, "raw_confidence": raw_confidence,
                          "updated": time.time()}

    def get(self):
        with self._lock:
            data = dict(self._data)
        if time.time() - data["updated"] > LIVE_TIMEOUT_SECONDS:
            return _stopped_result()
        return data


LIVE = LiveResult()


class HandDetector:
    """One MediaPipe HandLandmarker shared by all frames. The lock makes it safe for the video thread."""

    def __init__(self, model_path):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)
        self._lock = threading.Lock()

    def detect(self, rgb):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            return self._detector.detect(mp_image)


@st.cache_resource(show_spinner="Loading hand tracker...")
def get_hand_detector():
    return HandDetector(HAND_MODEL_PATH)


@st.cache_resource(show_spinner="Loading sign classifier...")
def get_classifier():
    return joblib.load(MODEL_PATH)


class SignProcessor(VideoProcessorBase):
    """Runs in streamlit-webrtc's video thread. One call to recv() per camera frame."""

    def __init__(self, bundle, detector):
        self.model = bundle["model"]
        self.classes = [str(c) for c in self.model.classes_]
        self.detector = detector
        self.votes = deque(maxlen=VOTE_WINDOW)  # (letter or None, confidence) per frame
        self.no_hand_streak = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        if SETTINGS["mirror"]:
            img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = self.detector.detect(rgb)

        letter, conf = None, 0.0
        raw_letter, raw_conf = None, 0.0
        if result.hand_landmarks:
            self.no_hand_streak = 0
            feats = np.asarray(extract_features(result.hand_landmarks[0]), dtype=float).reshape(1, -1)
            proba = self.model.predict_proba(feats)[0]
            idx = int(np.argmax(proba))
            conf = float(proba[idx])
            raw_letter, raw_conf = self.classes[idx], conf
            if conf >= CONFIDENCE_THRESHOLD:
                letter = self.classes[idx]
        else:
            self.no_hand_streak += 1

        self.votes.append((letter, conf))
        smoothed, status, mean_conf = self._smooth()
        LIVE.set(smoothed, status, mean_conf, raw_letter, raw_conf)
        _draw_overlay(img, smoothed, status, mean_conf, raw_letter, raw_conf)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _smooth(self):
        if self.no_hand_streak >= NO_HAND_FRAMES:
            return None, "no_hand", 0.0
        counts = Counter(letter for letter, _ in self.votes if letter is not None)
        if not counts:
            return None, "unclear", 0.0
        letter, n = counts.most_common(1)[0]
        if n < VOTE_MIN_COUNT:
            return None, "unclear", 0.0
        confs = [c for lt, c in self.votes if lt == letter]
        return letter, "ok", float(np.mean(confs))


def _draw_overlay(img, letter, status, conf, raw_letter, raw_conf):
    if status == "ok":
        text, color = f"{letter}  ({conf:.0%})", (0, 200, 0)
    elif status == "no_hand":
        text, color = "No hand detected", (0, 180, 255)
    else:
        text, color = "Unsupported or unclear sign", (0, 0, 255)
    raw = f"raw frame: {raw_letter} ({raw_conf:.0%})" if raw_letter else "raw frame: no hand"
    cv2.rectangle(img, (0, 0), (img.shape[1], 80), (0, 0, 0), -1)
    cv2.putText(img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(img, raw, (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)


class StableLetter:
    """Reports a letter once it has been shown steadily for STABLE_SECONDS.
    Each steady run is reported only once, so a held sign is not counted again and again."""

    def __init__(self):
        self.letter = None
        self.since = 0.0
        self.reported = False

    def update(self, letter, now):
        if letter != self.letter:
            self.letter, self.since, self.reported = letter, now, False
            return None
        if letter is None or self.reported:
            return None
        if now - self.since >= STABLE_SECONDS:
            self.reported = True
            return letter
        return None


def _init_state():
    defaults = {
        "deaf_text": "",
        "deaf_text_stable": StableLetter(),
        "deaf_practice_stable": StableLetter(),
        "deaf_done": set(),
        "deaf_target": None,
        "deaf_score": 0,
        "deaf_attempts": 0,
        "deaf_message": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _status_text(live):
    if live["status"] == "ok":
        return f"Detected: **{live['letter']}** ({live['confidence']:.0%})"
    if live["status"] == "no_hand":
        return "No hand detected. Show your hand to the camera."
    if live["status"] == "stopped":
        return "Camera is off. Press START above to begin."
    return "Unsupported or unclear sign"


def _raw_text(live):
    if live["raw_letter"]:
        return f"Raw frame prediction: {live['raw_letter']} ({live['raw_confidence']:.0%})"
    return "Raw frame prediction: no hand"


@st.fragment(run_every=REFRESH_SECONDS)
def _sign_to_text_panel():
    ss = st.session_state
    live = LIVE.get()
    stable_letter = live["letter"] if live["status"] == "ok" else None
    added = ss.deaf_text_stable.update(stable_letter, time.time())
    if added:
        ss.deaf_text += added

    st.markdown("### Predicted letter")
    st.markdown(f"# {live['letter'] if live['status'] == 'ok' and live['letter'] else '—'}")
    st.markdown(_status_text(live))
    st.caption(_raw_text(live))
    if live["status"] in ("ok", "no_hand", "stopped"):
        st.caption("A letter is added to the text after you hold it steady for about 2 seconds.")
    st.markdown("#### Text")
    st.markdown(f"### {ss.deaf_text or '...'}")

    c1, c2, c3, c4 = st.columns(4)
    if c1.button("Add letter", key="deaf_add"):
        if stable_letter:
            ss.deaf_text += stable_letter
        else:
            st.warning("No clear letter to add. Show a supported sign first.")
    if c2.button("Space", key="deaf_space"):
        ss.deaf_text += " "
    if c3.button("Delete", key="deaf_delete"):
        ss.deaf_text = ss.deaf_text[:-1]
    if c4.button("Clear", key="deaf_clear"):
        ss.deaf_text = ""
        ss.deaf_text_stable = StableLetter()


def _pick_target(done):
    remaining = [letter for letter in SIGN_LETTERS if letter not in done]
    return random.choice(remaining) if remaining else None


@st.fragment(run_every=REFRESH_SECONDS)
def _practice_panel():
    ss = st.session_state
    live = LIVE.get()
    if ss.deaf_target is None and len(ss.deaf_done) < len(SIGN_LETTERS):
        ss.deaf_target = _pick_target(ss.deaf_done)

    stable_letter = live["letter"] if live["status"] == "ok" else None
    shown = ss.deaf_practice_stable.update(stable_letter, time.time())
    if shown and ss.deaf_target is not None:
        ss.deaf_attempts += 1
        if shown == ss.deaf_target:
            ss.deaf_score += 1
            ss.deaf_done.add(shown)
            ss.deaf_message = f"Correct! You signed {shown}."
            ss.deaf_target = _pick_target(ss.deaf_done)
        else:
            ss.deaf_message = f"Try again. The camera read {shown}, but the target is {ss.deaf_target}."

    st.metric("Score", f"{ss.deaf_score} / {len(SIGN_LETTERS)}")
    st.caption(f"Attempts: {ss.deaf_attempts}")

    if ss.deaf_target is None:
        st.success("All 10 letters done. Press Reset to practise again.")
    else:
        st.markdown(f"### Sign the letter: **{ss.deaf_target}**")
        st.info(HINTS[ss.deaf_target])
    if ss.deaf_message:
        st.write(ss.deaf_message)
    st.markdown(f"Camera now: {_status_text(live)}")
    st.caption(_raw_text(live))

    if st.button("Reset practice", key="deaf_reset"):
        ss.deaf_done = set()
        ss.deaf_score = 0
        ss.deaf_attempts = 0
        ss.deaf_message = ""
        ss.deaf_target = _pick_target(ss.deaf_done)
        ss.deaf_practice_stable = StableLetter()


def show_deaf_mode():
    st.title("Deaf Mode – Sign Language Assistant")
    st.caption(
        "Show one of the 10 supported ASL letters to the camera: "
        + ", ".join(SIGN_LETTERS)
        + ". Allow camera access when the browser asks."
    )

    _init_state()

    if not HAND_MODEL_PATH.exists():
        st.error(f"Hand model missing: {HAND_MODEL_PATH.name} in the models folder.")
        return
    if not MODEL_PATH.exists():
        st.error("Sign classifier missing. Run `scripts\\train_classifiers.py` first.")
        return
    try:
        bundle = get_classifier()
        detector = get_hand_detector()
    except Exception as exc:  # show the problem on screen instead of crashing the page
        log.exception("Could not load Deaf Mode models")
        st.error(f"Could not load the sign recognition models: {exc}")
        return

    SETTINGS["mirror"] = st.checkbox(
        "Mirror camera image (try this if letters look wrong)",
        key="deaf_mirror",
    )

    webrtc_streamer(
        key="deaf-camera",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: SignProcessor(bundle, detector),
        async_processing=True,
    )

    view = st.radio(
        "View",
        ["Sign to text", "Practice Mode"],
        horizontal=True,
        key="deaf_view",
        label_visibility="collapsed",
    )
    # A radio, not st.tabs: Streamlit runs every tab body, so two live panels would
    # both react to the same stable letter. Only the chosen panel runs here.
    if view == "Practice Mode":
        _practice_panel()
    else:
        _sign_to_text_panel()
