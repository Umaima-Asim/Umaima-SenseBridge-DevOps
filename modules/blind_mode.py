"""
Blind Mode module - AI Vision Assistant for SenseBridge AI.

Complete accessibility assistant with:
- Text-to-Speech (TTS) audio guidance using gTTS played in the browser
- Speech-to-Text (STT) voice commands using SpeechRecognition
- YOLOv8n object detection
- EasyOCR text recognition
- Camera snapshot and image upload input

AI models use pre-trained weights only. No models are trained from scratch.
"""

import streamlit as st
import cv2
import numpy as np
import av
import threading
import time
from collections import Counter
from ultralytics import YOLO
import easyocr
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

# Import camera utilities
from utils.camera import capture_webcam_snapshot, load_uploaded_image

# Import speech utilities
from utils.speech import speak, listen, stop_speech, is_speaking, repeat_last

# COCO class names for YOLOv8n (80 classes)
COCO_CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "TV", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def _init_blind_session_state():
    """Initialize all Blind Mode session state variables."""
    defaults = {
        "blind_assistant_started": False,
        "blind_current_step": "welcome",
        "blind_welcome_announced": False,
        "blind_welcome_time": None,
        "blind_detections": None,
        "blind_annotated_image": None,
        "blind_ocr_texts": None,
        "blind_ocr_full_text": None,
        "blind_ocr_mode": None,
        "blind_ocr_frame": None,
        "blind_ocr_done": None,
        "blind_confidence": 0.25,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ============================================================================
# MODEL LOADERS (cached)
# ============================================================================

@st.cache_resource
def load_yolo_model():
    """Load the pre-trained YOLOv8n model with COCO weights."""
    model = YOLO("yolov8n.pt")
    return model


@st.cache_resource
def load_ocr_reader():
    """Load the EasyOCR reader for English text recognition."""
    reader = easyocr.Reader(["en"], gpu=False)
    return reader


# ============================================================================
# AI TASK FUNCTIONS
# ============================================================================

def run_object_detection(model, image, confidence_threshold=0.25):
    """Run YOLOv8n object detection on an image.

    Args:
        model: The loaded YOLO model.
        image: BGR numpy array.
        confidence_threshold: Minimum confidence score.

    Returns:
        tuple: (annotated_image_rgb, detections_list, summary_text)
    """
    results = model(image, conf=confidence_threshold, verbose=False)
    result = results[0]

    annotated_image = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)

    detections = []
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            class_name = (
                COCO_CLASS_NAMES[class_id]
                if class_id < len(COCO_CLASS_NAMES)
                else f"class_{class_id}"
            )
            detections.append(
                {
                    "label": class_name,
                    "confidence": confidence,
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                }
            )

    if len(detections) == 0:
        summary = "No objects were detected."
    elif len(detections) == 1:
        det = detections[0]
        summary = f"I detected one {det['label']}."
    else:
        label_counts = Counter(d["label"] for d in detections)
        parts = []
        for label, count in label_counts.items():
            if count == 1:
                parts.append(f"one {label}")
            else:
                parts.append(f"{count} {label}s")
        summary = "I detected " + ", ".join(parts) + "."

    return annotated_rgb, detections, summary


def run_ocr(reader, image):
    """Run OCR text recognition on an image using EasyOCR.

    Args:
        reader: The loaded EasyOCR reader.
        image: BGR numpy array.

    Returns:
        tuple: (detected_texts_list, full_text_string)
    """
    results = reader.readtext(image)
    detected_texts = []
    for (bbox, text, confidence) in results:
        detected_texts.append(
            {
                "text": text,
                "confidence": float(confidence),
                "bbox": bbox,
            }
        )

    full_text = " ".join([item["text"] for item in detected_texts])
    return detected_texts, full_text


def parse_voice_command(text: str) -> str:
    """Parse recognized speech into a command."""
    text = text.lower().strip()
    if any(word in text for word in ["stop", "quiet", "silence"]):
        return "stop"
    if any(word in text for word in ["object", "describe", "what", "see"]):
        return "objects"
    if any(word in text for word in ["read", "text", "ocr"]):
        return "ocr"
    if any(word in text for word in ["repeat", "again"]):
        return "repeat"
    if any(word in text for word in ["help"]):
        return "help"
    if any(word in text for word in ["back", "return", "menu"]):
        return "back"
    if any(word in text for word in ["exit", "quit", "leave", "home"]):
        return "exit"
    return "unknown"


def announce_welcome():
    """Announce the welcome message."""
    welcome = (
        "Welcome to SenseBridge AI Blind Mode. "
        "I am your AI vision assistant. "
        "Press the Start Assistant button to begin, or use keyboard navigation. "
        "You can choose to describe objects or read text from an image. "
        "You can also use voice commands by clicking the microphone button."
    )
    speak(welcome, interrupt=True)


def announce_main_menu():
    """Announce the main menu options."""
    menu = (
        "Main menu. Please choose an option: "
        "One, Describe Objects. "
        "Two, Read Text. "
        "Three, Repeat Instructions. "
        "Four, Help. "
        "Five, Go Back. "
        "You can also say the command name, such as 'Describe Objects' or 'Read Text'."
    )
    speak(menu, interrupt=True)


def announce_help():
    """Announce help information."""
    help_text = (
        "Help for SenseBridge AI Blind Mode. "
        "You can use the buttons on screen or speak commands. "
        "To describe objects, upload an image or take a webcam snapshot, "
        "then I will tell you what I see. "
        "To read text, upload an image of a document or sign, "
        "and I will read the text aloud. "
        "Use Repeat to hear the current instructions again. "
        "Use Stop to stop any speech. "
        "Use Go Back to return to the previous screen. "
        "Use Exit to leave Blind Mode and return to the homepage."
    )
    speak(help_text, interrupt=True)


def announce_task_selected(task: str):
    """Announce that a task has been selected."""
    if task == "objects":
        speak("You selected Describe Objects. I will help you identify objects in an image.", interrupt=True)
    elif task == "ocr":
        speak("You selected Read Text. I will read any text found in your image.", interrupt=True)


def show_image_input_section():
    """Display the shared image input controls (file upload only)."""
    st.markdown("### 📷 Image Input")
    st.write("Upload a photo file.")
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png"],
        help="Upload a photo to analyze.",
        key="blind_file_uploader",
    )
    image = None
    if uploaded_file is not None:
        image = load_uploaded_image(uploaded_file)
        if image is not None:
            st.success("Image loaded successfully.")
    return image


class DetectionLive:
    """Latest live-detection result, written by the video thread and read by the page."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data = {"summary": "", "detections": [], "updated": 0.0}

    def set(self, summary, detections):
        with self._lock:
            self._data = {"summary": summary, "detections": detections, "updated": time.time()}

    def get(self):
        with self._lock:
            return dict(self._data)


LIVE_DETECTION = DetectionLive()


class LIVE_FRAME:
    """Latest live webcam frame (BGR numpy array), held in memory only.

    Written by the video thread; read by the page for on-demand OCR.
    Never saved to disk (proposal NFR4).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None

    def set(self, frame):
        with self._lock:
            self._frame = frame

    def get(self):
        with self._lock:
            return self._frame


LIVE_FRAME = LIVE_FRAME()


class DetectionProcessor(VideoProcessorBase):
    """Runs YOLO on every webcam frame and draws boxes (mirrors deaf_mode.SignProcessor)."""

    def __init__(self, model):
        self.model = model

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        bgr = frame.to_ndarray(format="bgr24")
        LIVE_FRAME.set(bgr)
        annotated_rgb, detections, summary = run_object_detection(self.model, bgr)
        annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        LIVE_DETECTION.set(summary, detections)
        return av.VideoFrame.from_ndarray(annotated_bgr, format="bgr24")


LIVE_TIMING_DEBUG = True
STABILITY_SECONDS = 1.0
COOLDOWN_SECONDS = 2.5


@st.fragment(run_every=0.5)
def _live_detection_panel():
    data = LIVE_DETECTION.get()
    if not data["summary"]:
        st.info("Live webcam ready. Show an object to the camera.")
        return
    st.markdown(f"**Summary:** {data['summary']}")
    if data["detections"]:
        for i, det in enumerate(data["detections"], 1):
            confidence_pct = det["confidence"] * 100
            st.write(f"{i}. **{det['label']}** — {confidence_pct:.1f}% confidence")

    now = time.time()
    labels = frozenset(det["label"] for det in data["detections"])
    if labels != st.session_state.get("blind_live_labels"):
        st.session_state["blind_live_labels"] = labels
        st.session_state["blind_live_since"] = now
    stable_wait = now - st.session_state.get("blind_live_since", now)
    stable = stable_wait >= STABILITY_SECONDS
    cooldown_ok = (now - st.session_state.get("blind_live_last_spoken", 0.0)) >= COOLDOWN_SECONDS
    last_summary = st.session_state.get("blind_live_summary")
    no_objects = data["summary"] == "No objects were detected."
    if stable and cooldown_ok and data["summary"] != last_summary and not no_objects:
        st.session_state["blind_live_summary"] = data["summary"]
        st.session_state["blind_live_last_spoken"] = now
        if LIVE_TIMING_DEBUG:
            print(f"[LIVE-TIMING] summary=\"{data['summary']}\", stable_wait={stable_wait:.2f} s")
        t0 = time.time()
        speak(data["summary"], interrupt=True)
        if LIVE_TIMING_DEBUG:
            print(f"[LIVE-TIMING] speak_call_took={time.time() - t0:.2f} s")


def show_live_webcam():
    """Start the live webcam stream and show the shared detection summary."""
    webrtc_streamer(
        key="blind-live-camera",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: DetectionProcessor(load_yolo_model()),
        async_processing=True,
        desired_playing_state=True,
    )
    _live_detection_panel()


CAMERA_DELAY_SECONDS = 10.0


@st.fragment(run_every=1.0)
def _live_camera_panel():
    """Gate the live camera behind a short welcome delay.

    Runs as its own fragment so camera refreshes do not retrigger the
    welcome announcement or the rest of the page.
    """
    welcome_time = st.session_state.get("blind_welcome_time")
    if welcome_time is None:
        st.info("Camera will turn on in a few seconds.")
        return
    elapsed = time.time() - welcome_time
    if elapsed < CAMERA_DELAY_SECONDS:
        st.info("Camera will turn on in a few seconds.")
        return
    show_live_webcam()


def show_blind_mode():
    """Display the complete Blind Mode assistant interface.

    New flow (no menu step):
    - Live camera starts automatically when Blind Mode opens.
    - Welcome spoken once on entry.
    - Live object detection speaks stable summaries (STABILITY_SECONDS /
      COOLDOWN_SECONDS / LIVE_TIMING_DEBUG).
    - "Read text" button OCRs the current live frame (in memory, not saved
      to disk), shows text, speaks once, then offers "Wapas live par".
    - A separate "Helper ke liye: photo upload" section keeps file-upload based
      Detect objects and Read text.
    """
    _init_blind_session_state()

    st.title("👁️ Blind Mode")
    st.subheader("AI Vision Assistant")

    st.markdown("---")

    # Welcome announcement once on entry.
    if not st.session_state.get("blind_welcome_announced", False):
        speak(
            "Blind Mode. The camera will turn on in a few seconds. "
            "I will describe objects when they appear. "
            "To read text, click Read text.",
            interrupt=True,
        )
        st.session_state["blind_welcome_announced"] = True
        st.session_state["blind_welcome_time"] = time.time()

    # Speech status indicator
    if is_speaking():
        st.info("🔊 Speaking... (you can click Stop Speech to interrupt)")

    # Stop speech and Repeat controls (always available)
    col_stop, col_repeat = st.columns(2)
    with col_stop:
        if st.button("🔇 Stop Speech", key="blind_stop_speech", help="Stop current speech"):
            stop_speech()
    with col_repeat:
        if st.button("🔊 Read aloud", key="blind_repeat", help="Repeat last announcement"):
            repeat_last()

    # Live webcam starts automatically after the welcome delay.
    st.markdown("### 📷 Live Webcam")
    st.write("Camera is on. Object boxes will appear on the video and the summary will be spoken.")
    _live_camera_panel()

    # Read text button: OCR the current live frame.
    st.markdown("---")
    col_tp, col_back = st.columns(2)
    frame = LIVE_FRAME.get()
    with col_tp:
        if st.button("📝 Read text", key="blind_text_padho", type="primary"):
            cur = LIVE_FRAME.get()
            if cur is not None:
                st.session_state["blind_ocr_mode"] = "showing"
                st.session_state["blind_ocr_done"] = None
                st.session_state["blind_ocr_frame"] = cur
                st.session_state["blind_ocr_full_text"] = None
                st.session_state["blind_ocr_texts"] = None
                st.rerun()
            else:
                st.warning("Camera frame is not available yet.")
    with col_back:
        if st.button("⬅️ Back to live view", key="blind_back_to_live"):
            st.session_state["blind_ocr_mode"] = None
            st.session_state["blind_ocr_done"] = None
            st.session_state["blind_ocr_frame"] = None
            st.rerun()

    # OCR result view (after Read text clicked). Runs OCR once.
    if st.session_state.get("blind_ocr_mode") == "showing":
        ocr_frame = st.session_state.get("blind_ocr_frame")
        if ocr_frame is None:
            st.warning("Live frame is not available.")
        elif not st.session_state.get("blind_ocr_done"):
            try:
                reader = load_ocr_reader()
                detected_texts, full_text = run_ocr(reader, ocr_frame)
                st.session_state["blind_ocr_texts"] = detected_texts
                st.session_state["blind_ocr_full_text"] = full_text
                st.session_state["blind_ocr_done"] = True
                if len(detected_texts) > 0:
                    speak(
                        f"I found {len(detected_texts)} text regions. Here is the text: {full_text}",
                        interrupt=True,
                    )
                    st.success(f"Found **{len(detected_texts)}** text region(s):")
                    for i, item in enumerate(detected_texts, 1):
                        confidence_pct = item["confidence"] * 100
                        st.write(
                            f"{i}. **{item['text']}** "
                            f"(confidence: {confidence_pct:.1f}%)"
                        )
                    st.markdown("### Full Text (combined)")
                    st.code(full_text)
                else:
                    speak("No text was detected in the image.", interrupt=True)
                    st.info("No text detected in the image.")
            except Exception as e:
                st.error(f"OCR error: {str(e)}")
                speak("An error occurred during text recognition.", interrupt=True)
        else:
            # Already OCR'd: redisplay stored text without re-running OCR.
            detected_texts = st.session_state.get("blind_ocr_texts") or []
            full_text = st.session_state.get("blind_ocr_full_text") or ""
            if len(detected_texts) > 0:
                st.success(f"Found **{len(detected_texts)}** text region(s):")
                for i, item in enumerate(detected_texts, 1):
                    confidence_pct = item["confidence"] * 100
                    st.write(
                        f"{i}. **{item['text']}** "
                        f"(confidence: {confidence_pct:.1f}%)"
                    )
                st.markdown("### Full Text (combined)")
                st.code(full_text)
            else:
                st.info("No text detected in the image.")

    st.markdown("---")
    st.markdown("### For helpers: photo upload")
    st.write("After file upload, Detect objects and Read text will both work.")
    image = show_image_input_section()

    if image is not None:
        col_detect, col_ocr = st.columns(2)
        with col_detect:
            if st.button("🔍 Detect objects", key="blind_upload_detect", help="Run object detection on uploaded image"):
                try:
                    model = load_yolo_model()
                    annotated_rgb, detections, summary = run_object_detection(
                        model, image, confidence_threshold=st.session_state["blind_confidence"]
                    )
                    st.session_state["blind_detections"] = detections
                    st.session_state["blind_annotated_image"] = annotated_rgb
                    st.session_state["blind_summary"] = summary
                    st.markdown("### Detection Results")
                    st.image(
                        annotated_rgb,
                        caption="Detected objects with bounding boxes",
                        use_container_width=True,
                    )
                    st.markdown(f"**Summary:** {summary}")
                    speak(summary, interrupt=True)
                    if len(detections) > 0:
                        st.success(f"Found **{len(detections)}** object(s):")
                        for i, det in enumerate(detections, 1):
                            confidence_pct = det["confidence"] * 100
                            st.write(f"{i}. **{det['label']}** — {confidence_pct:.1f}% confidence")
                    else:
                        st.info("No objects detected above the confidence threshold.")
                except Exception as e:
                    st.error(f"Detection error: {str(e)}")
                    speak("An error occurred during object detection.", interrupt=True)
        with col_ocr:
            if st.button("📝 Read text", key="blind_upload_ocr", help="Extract and read text from uploaded image"):
                try:
                    reader = load_ocr_reader()
                    detected_texts, full_text = run_ocr(reader, image)
                    st.session_state["blind_ocr_texts"] = detected_texts
                    st.session_state["blind_ocr_full_text"] = full_text
                    st.markdown("### Original Image")
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    st.image(
                        image_rgb,
                        caption="Image for text recognition",
                        use_container_width=True,
                    )
                    if len(detected_texts) > 0:
                        speak(
                            f"I found {len(detected_texts)} text regions. Here is the text: {full_text}",
                            interrupt=True,
                        )
                        st.success(f"Found **{len(detected_texts)}** text region(s):")
                        for i, item in enumerate(detected_texts, 1):
                            confidence_pct = item["confidence"] * 100
                            st.write(
                                f"{i}. **{item['text']}** "
                                f"(confidence: {confidence_pct:.1f}%)"
                            )
                        st.markdown("### Full Text (combined)")
                        st.code(full_text)
                    else:
                        speak("No text was detected in the image.", interrupt=True)
                        st.info("No text detected in the image.")
                except Exception as e:
                    st.error(f"OCR error: {str(e)}")
                    speak("An error occurred during text recognition.", interrupt=True)

    # Show stored live/objects results if available
    if st.session_state.get("blind_annotated_image") is not None:
        st.markdown("---")
        st.markdown("### Last result")
        st.image(
            st.session_state["blind_annotated_image"],
            caption="Detected objects with bounding boxes",
            use_container_width=True,
        )
        if st.session_state.get("blind_summary"):
            st.markdown(f"**Summary:** {st.session_state['blind_summary']}")

    st.markdown("---")
    st.caption(
        "SenseBridge AI Blind Mode — AI Vision Assistant. "
        "Powered by YOLOv8n and EasyOCR. "
        "Text-to-speech via gTTS in the browser."
    )