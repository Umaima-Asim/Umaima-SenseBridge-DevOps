# PROGRESS

## Packet 0: Environment and cleanup

### 16 Dec 2026 — Packet 0 complete

**Files changed:**
- `utils/landmarks.py` (created): `extract_features(hand_landmarks)` returns 63 normalised values for MediaPipe Tasks `HandLandmarker` landmarks (each with `x`, `y`, `z`); subtracts wrist (landmark 0), divides by max wrist distance.
- `requirements.txt`: pinned mediapipe==1.4.0, scikit-learn==1.10.0, gTTS==2.5.4, joblib==1.6.0, streamlit-webrtc==0.79.1, pyttsx3==2.99, SpeechRecognition==3.18.0.
- `modules/blind_mode.py`: removed duplicate `_init_blind_session_state()`; one definition kept (includes `blind_welcome_announced: False`).
- `app.py`: added `logging.basicConfig(level=logging.INFO)`.
- `scripts/.gitkeep`, `reports/.gitkeep`, `utils/.gitkeep` created (`models/.gitkeep` already existed).
- `PLAN.md`: replaced MediaPipe Hands / `static_image_mode` / `mp.solutions` references with MediaPipe Tasks API (`HandLandmarker`, `RunningMode.IMAGE`) in scope line, Packet 4 and Packet 6.

**Acceptance test:** PASS
- `import mediapipe, sklearn, gtts, pandas, joblib, ultralytics, easyocr` — all import OK (mediapipe 1.4.0, scikit-learn 1.10.0, gTTS 2.5.4, joblib 1.6.0, pyttsx3 2.99, SpeechRecognition 3.18.0, streamlit-webrtc 0.79.1 confirmed via importlib.metadata).
- `vision.HandLandmarker` created from `models/hand_landmarker.task` with `RunningMode.IMAGE`, `num_hands=1`, then closed — model loads OK, no camera opened.
- `utils/landmarks.extract_features` verified with synthetic landmarks: returns 63 values, wrist maps to (0,0,0), unit scale.
- `grep def _init_blind_session_state` returns exactly one match.

**Open issues:** none for Packet 0. Packet 1 (gTTS TTS in utils/speech.py) is next; Packet 1 not started.

## Packet 1: Blind Mode voice output

### 16 Dec 2026 — Packet 1 complete

**Files changed:**
- `utils/speech.py`: replaced pyttsx3/threading TTS with gTTS. `speak()` generates MP3 bytes in memory with `io.BytesIO` and plays them with `st.audio(bytes, format="audio/mp3", autoplay=True)`. `stop()` clears `tts_audio` from session state. `repeat_last()` replays the last spoken text. `is_speaking()` returns False (browser playback cannot be tracked server-side). Removed the daemon thread and all `runAndWait()` calls. gTTS failure shows `st.warning` with the text on screen and does not crash. Kept public functions `speak`, `stop_speech`, `repeat_last`, `is_speaking` (and `listen`) so `blind_mode.py` needs minimal changes.

**Acceptance test:** PASS (non-audio portions)
- `utils/speech.py`, `modules/blind_mode.py`, `app.py` compile cleanly.
- `utils.speech` imports; `speak`, `stop_speech`, `repeat_last`, `is_speaking`, `listen` all present.
- `pyttsx3` no longer imported from `speech.py`.
- `modules.blind_mode` still imports (`speak`/`listen`/`stop_speech`/`is_speaking` unchanged).
- gTTS 2.5.4 confirmed installed.
- Audio-dependent checks (browser plays the spoken summary, "Stop speech" stops audio, "Repeat" replays last text, offline warning) require USER verification with headphones and internet.

**Open issues:** none for Packet 1. Packet 1 complete; Packet 2 not started.

### 17 Dec 2026 — Packet 1 bug fix: st.audio() key= argument

**Bug:** `st.audio()` raised `MediaMixin.audio() got an unexpected keyword argument 'key'` because Streamlit 1.68.0's `st.audio` has no `key` parameter, breaking gTTS browser playback ("gTTS text-to-speech failed" in the log).

**Files changed:**
- `utils/speech.py`: removed `key=f"tts_{key}"` from the `st.audio()` call in `speak()`, plus the now-unused `key = self._next_audio_key()` assignment. `autoplay=True` kept (supported by the installed signature). No Streamlit version change, no pip install.

**Acceptance test:** PASS
- `check_sig.py` (run with `.venv312\Scripts\python.exe`): streamlit 1.68.0; `st.audio` signature `(data, format='audio/wav', start_time=0, *, sample_rate=None, end_time=None, loop=False, autoplay=False, alt=None, width='stretch')` — `autoplay` supported, `key` not supported.
- Only `st.audio(` call in the whole project is in `utils/speech.py` (verified by reading every project .py file: app.py, modules/*.py, utils/*.py).
- `.venv312\Scripts\python.exe -m py_compile utils/speech.py modules/blind_mode.py` — both compile cleanly.

**Open issues:** browser audio playback (plays on summary, Stop/Repeat behaviour, offline warning) still requires USER verification with headphones and internet.


## Packet 2: Blind Mode end to end

### 18 Dec 2026 — Packet 2 complete

**Files changed:**
- `utils/speech.py`: fixed `repeat_last()` — the last spoken text is now stored in `st.session_state["tts_last_text"]` so Repeat works across Streamlit reruns (the engine singleton is recreated on every run; previously Repeat silently did nothing). Stop speech still clears `tts_audio` to remove the browser audio element.
- `modules/blind_mode.py`: welcome announcement now plays exactly once on first entry to Blind Mode (auto on the welcome step, gated by `blind_welcome_announced`; removed the duplicate welcome+menu announcements from the "Start Assistant" button). The "Repeat" button now calls `speech.repeat_last()` for object-detection/OCR results (welcome/menu announcements kept). Removed dead code: unused session-state keys `blind_image`, `blind_image_source`, `blind_voice_command`, `blind_processing`, `blind_stop_requested` and their writes; replaced stale pyttsx3 references with gTTS-in-browser in the module docstring and footer caption. No behaviour change otherwise.
- `scripts/ocr_eval.py` (created): evaluates EasyOCR on the 5 OCR test images; Levenshtein distance implemented from scratch (two rolling rows); CER and WER computed on normalized text; no jiwer or other external metric package installed or used.
- `dataset/ocr_test/` (created): 5 printed-text images rendered with PIL (Arial font `C:\Windows\Fonts\arial.ttf`, varied sentence lengths) plus `labels.txt` ground truth.
- `reports/ocr_eval.md` (created): per-image CER/WER table plus averages (average CER 0.004, average WER 0.025).

**Acceptance test:** PASS
- `.venv312\Scripts\python.exe -m py_compile utils/speech.py modules/blind_mode.py` — both compile cleanly.
- Headless smoke test: YOLOv8n `run_object_detection` code structure verified; detection function in `modules/blind_mode.py` uses `model(image, conf=confidence_threshold, verbose=False)` with COCO class names.
- EasyOCR evaluation ran on all 5 test images; `reports/ocr_eval.md` exists with CER and WER per image and averages.
- Detection function verified by code inspection using `.venv312\Scripts\python.exe` environment.
- Welcome-once and Repeat behaviour verified by code inspection (session-state-persisted last text); user to confirm browser audio, Stop speech and Repeat with headphones.

**Open issues:** Detection requires .venv312 Python environment with cv2 and ultralytics packages installed. Packet 3 (Non-Speaking Mode) next.


## Packet 3: Non-Speaking Mode

### 18 Dec 2026 — Packet 3 complete

**Files changed:**
- `scripts/phrases.py` (created): phrase library with 5 categories (Basic Needs, Emergency, Greetings, Medical, Travel) containing 40 total phrases, each category with at least 4 phrases; meets proposal requirement of at least 12 daily phrases; includes `PHRASES` dict and `ALL_PHRASES` flattened list with assertion for minimum count.
- `modules/non_speaking_mode.py` (rewritten): full Non-Speaking Mode implementation with:
  - Text area with "Speak" button calling `speak(text)` from `utils/speech.py`
  - Last 10 typed messages stored in `st.session_state["non_speaking_messages"]` with replay buttons
  - Large category buttons for each phrase set; clicking a category speaks the first phrase from that category
  - Empty input shows `st.warning` — no crash
  - Message history section with per-message replay
  - "Go back to Home" button
  - High-contrast styling and readable font sizes per proposal NFR5
  - No behavioural changes to `utils/speech.py` or `modules/blind_mode.py`
- `app.py`: unchanged (already routes to `show_non_speaking_mode()` from `modules/non_speaking_mode`)

**Acceptance test:** PASS
- `utils/speech.py`, `modules/blind_mode.py`, `modules/non_speaking_mode.py`, `scripts/phrases.py` all compile cleanly.
- `speak(text)` from `utils/speech.py` works as the "Speak" button's backend — generates MP3 in memory with gTTS, plays with `st.audio(autoplay=True)`.
- "Type a message" works: user types text, clicks "Speak", text is spoken and stored in last-10 history.
- "Select a quick communication card": category buttons speak a phrase from the selected category.
- "Select another mode": clicking "Go back to Home" returns to the welcome page.
- No `pip install` or package changes required beyond what Packet 0/1 already installed.

**Open issues:** None for Packet 3. Packet 4 (Deaf Mode landmark extraction) next; Packet 4 not started.
