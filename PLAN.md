# SenseBridge AI: Cline Work Packets

**Submission target:** 20 Dec 2026 (hard limit 21 Dec)
**Today:** 16 Dec 2026

---

## How to use this file

1. Save the **MASTER BRIEF** section below as `PLAN.md` in the project root.
2. Create an empty `PROGRESS.md` next to it.
3. Run packets **one at a time**. For each packet, start a **new Cline task** and paste:
   > Read PLAN.md and PROGRESS.md. Do only Packet N. Follow the rules in PLAN.md. Run the acceptance test, update PROGRESS.md, then stop.
4. Do not start the next packet until the current acceptance test passes.
5. Steps marked **USER** must be done by you. Cline cannot do them.

### Rough schedule

| Day | Packets | Notes |
|---|---|---|
| 16 Dec (today) | 0, 1 | Environment and voice fix. Start the Kaggle download. |
| 17 Dec | 2, 3, 4 | Blind end-to-end, Non-Speaking, landmark extraction (long-running). |
| 18 Dec | 5, 6 | Train classifiers, live Deaf recognition (sir requires live video). |
| 19 Dec | 7, 9, 10a | Practice mode, testing, report draft. |
| 20 Dec | 10b | Final report, slides, submission. |

Every packet is part of the proposal, so none is optional. If time runs short, shorten Packet 9 (keep the 10 test cases, skip extra checks) and reduce Packet 2's OCR test set. Do not drop Packets 6, 7, 9 or 10.

---

## MASTER BRIEF (save as PLAN.md)

**Project:** SenseBridge AI. A Streamlit app for blind, deaf and non-speaking users. The approved proposal (CS 3311, MAJU, Sir Furqan Ahmed) is the scope contract. Build exactly what it lists. Do not add features.

**Scope from the proposal:**
- Welcome screen with three mode buttons: Blind Mode, Deaf Mode, Non-Speaking Mode.
- **Blind Mode:** object detection (YOLOv8n, COCO) on a camera photo or upload. OCR (EasyOCR, English) on text images. Results are read aloud.
- **Deaf Mode:**
  - MediaPipe HandLandmarker extracts 21 landmarks per hand.
  - KNN and Decision Tree classifiers recognise 10 ASL letters: A, B, C, D, E, F, G, H, I, K.
  - Sign-to-text output.
  - Practice mode for these letters.
  - Evaluation: accuracy, precision, recall, F1, confusion matrix, 80/20 split.
- **Non-Speaking Mode:** type text and hear it spoken. Quick communication cards with common daily phrases. Custom messages.
- **Testing:** the 10 test cases in proposal Section 9.

**Out of scope (do NOT build):** ARIA or full screen-reader support, mobile or cross-browser testing, user manual, continuous or automatic listening, Pakistani Sign Language, full sentence recognition, obstacle detection, SQLite (use a Python list or JSON instead).

**Environment:**
- Windows machine. Always run Python from `.venv312\Scripts\python.exe`. Never use system Python 3.14.
- App entry point: `app.py`. Run with `python -m streamlit run app.py`.
- New folders: `scripts/` (offline data and training), `models/` (saved models and landmark CSV), `reports/` (metrics, plots, test results), `utils/` (shared code).
- `dataset/` holds the Kaggle ASL images, downloaded by the USER.

**Rules:**
- Work only inside the current packet. For in-scope code edits, do not wait for approval.
- Ask before: deleting files, changing the Python version, major library upgrades, or any network download. The dataset download is the user's job.
- Never save camera frames or uploaded images to disk (proposal NFR4, privacy).
- Keep the proposal's names and labels: "Blind Mode", "Deaf Mode", "Non-Speaking Mode".
- After each packet, append to PROGRESS.md: date, files changed, acceptance test result (pass or fail, with evidence), open issues.
- Final reply per packet: under 10 lines.

**Known issues from the audit (fix in Packets 0 and 1):**
- `modules/blind_mode.py` defines `_init_blind_session_state()` twice. Keep one definition, and include `blind_welcome_announced: False`.
- TTS produces no audible output. Root cause not confirmed (interpreter, threading or audio device).
- `requirements.txt` pins pyttsx3 2.90 and SpeechRecognition 3.10.0, but the venv has 2.99 and 3.18.0.
- `requirements.txt` is missing mediapipe, scikit-learn, gTTS, pandas, joblib.
- Logging is imported but never configured.

---

## Packet 0: Environment and cleanup (about 1 hour)

**Goal:** a stable base that every later packet depends on.

**Do:**
1. Confirm the app starts with `.venv312\Scripts\python.exe -m streamlit run app.py`.
2. Install and pin for Python 3.12: mediapipe, scikit-learn, gTTS, pandas, joblib, streamlit-webrtc. Update `requirements.txt` with exact versions. Also fix the pyttsx3 and SpeechRecognition version mismatch.
3. In `modules/blind_mode.py`, remove the duplicate `_init_blind_session_state()`. Keep one definition that includes `blind_welcome_announced: False`.
4. Configure logging in `app.py` with `logging.basicConfig(level=logging.INFO)`.
5. Create folders `scripts/`, `models/`, `reports/`, `utils/`, each with a `.gitkeep`.
6. Create `PROGRESS.md` with the first entry.

**Acceptance test:**
- `.venv312\Scripts\python.exe -c "import mediapipe, sklearn, gtts, pandas, joblib, ultralytics, easyocr"` runs with no error.
- The app opens and shows all three mode buttons.
- Searching the code for `def _init_blind_session_state` returns exactly one match.

**USER:** If `pip install mediapipe` fails, paste the full error to Cline and let it fix the install. Tell me if it stays stuck.

---

## Packet 1: Blind Mode voice output (about 2 hours)

**Goal:** text from detection and OCR is heard in the browser.

**Do:**
1. In `utils/speech.py`, replace server-side pyttsx3 playback with gTTS. Generate MP3 bytes in memory with `io.BytesIO`, then play them with `st.audio(bytes, format="audio/mp3", autoplay=True)`.
2. Keep the same public functions (`speak`, `stop_speech`, `repeat_last`, `is_speaking`) so that `blind_mode.py` needs minimal changes.
3. Remove the daemon thread and the `runAndWait()` calls.
4. "Stop speech" clears the audio element from session state. "Repeat" replays the last text.
5. If gTTS fails (no internet), show `st.warning` with the text on screen. Do not crash.

**Acceptance test:**
- Detect objects in a photo. The browser plays the spoken summary.
- "Stop speech" stops the audio.
- "Repeat" plays the last text again.
- With internet off, a warning appears and the app keeps running.

**USER:** Listen with headphones and confirm the audio plays. Tell Cline if it does not.

---

## Packet 2: Blind Mode end to end (about 1.5 hours)

**Goal:** Blind Mode matches proposal test cases 1 to 4.

**Do:**
1. The welcome announcement plays once, on first entry to Blind Mode.
2. Object detection: photo capture or upload, then labelled boxes, then a spoken summary.
3. OCR: image of printed text, then extracted text, then spoken.
4. Remove dead code and unused functions in `blind_mode.py`.
5. Create 5 OCR test images with PIL. Use printed sentences of varied length. Save them in `dataset/ocr_test/` with ground truth in `dataset/ocr_test/labels.txt`.
6. Compute Character Error Rate (CER) and Word Error Rate (WER) on those 5 images. Save the results to `reports/ocr_eval.md`.

**Acceptance test:**
- Proposal test cases "Select Blind Mode", "Capture an object", "Capture printed text", "Use Read Aloud" pass.
- `reports/ocr_eval.md` exists and shows CER and WER.

**USER:** Photograph 2 or 3 real objects (cup, bottle, phone) and one printed page. Run the app and confirm the results.

---

## Packet 3: Non-Speaking Mode (about 3 hours)

**Goal:** proposal FR7 and FR10.

**Do:**
1. Text area with a "Speak" button. It calls `speak(text)` from `utils/speech.py`.
2. Keep the last 10 typed messages in session state, each with a replay button.
3. In `modules/phrases.py`, create a list of at least 12 daily phrases in categories: basic needs, emergency, greetings, medical, travel. Each phrase is a large button. Clicking it speaks the phrase and shows it on screen.
4. Use large buttons, high-contrast colours and a readable font size (proposal NFR5).
5. Empty input shows a warning. It must not crash.

**Acceptance test:**
- Proposal test cases "Type a message", "Select a quick communication card", "Select another mode" pass.

**USER:** Read the phrase list. Tell Cline about any wording you want changed.

---

## Packet 4: Deaf Mode landmark extraction (about 2 hours, mostly compute)

**Goal:** turn ASL images into landmark features.

**USER first:**
1. Download the Kaggle dataset `grassknoted/asl-alphabet` (you need a Kaggle account).
2. Extract the `asl_alphabet_train` folder into `dataset/asl_alphabet_train/`.
3. Tell Cline the path when you start this packet.

**Do:**
1. Create `utils/landmarks.py` with one function, `extract_features(hand_landmarks)`, that returns 63 values:
   - Take the 21 landmarks, each with x, y, z.
   - Subtract the wrist (landmark 0) from every point.
   - Divide by the maximum distance from the wrist.
   - This makes the features independent of hand position and size.
   - The app (Packet 6) must import this same function. Do not write the normalisation twice.
2. Create `scripts/extract_landmarks.py`:
   - Process classes A, B, C, D, E, F, G, H, I, K.
   - Use MediaPipe HandLandmarker (Tasks API) with RunningMode.IMAGE and num_hands=1.
   - Write `models/landmarks.csv` with columns: `label`, `f0` to `f62`, `source` (the file path only, never the image).
   - Count images with no detected hand and exclude them.
3. Write `reports/landmark_extraction.md` with total images, hands detected and detection rate per class.
4. Use all 10 classes and the full image set (about 30,000 images, as the proposal states). If the run is slow, process in batches and resume from where it stopped. Do not reduce the classes.

**Acceptance test:**
- `models/landmarks.csv` exists with 63 feature columns.
- `reports/landmark_extraction.md` shows per-class detection rates.
- No image files are written anywhere.

---

## Packet 5: Train and evaluate classifiers (about 2 hours)

**Goal:** KNN and Decision Tree trained and evaluated. The better one is saved.

**Do:**
1. Create `scripts/train_classifiers.py`. It reads `models/landmarks.csv`.
2. Make a stratified 80/20 split with `random_state=42`.
3. KNN: try k in [1, 3, 5, 7, 9] with 5-fold cross-validation on the training split. Keep the best k.
4. Decision Tree: try max_depth in [5, 10, 15, None] with the same method.
5. On the 20% test split, compute accuracy, precision, recall and F1 (macro, plus per class).
6. Save confusion matrix plots: `reports/confusion_knn.png` and `reports/confusion_dt.png`.
7. Save the better model with joblib to `models/sign_model.joblib`, along with the label order.
8. Write `reports/classifier_metrics.md` with a comparison table and the chosen model.

**Acceptance test:**
- All files above exist.
- Re-running the script gives the same numbers (fixed random seed).
- Note in the report: the Kaggle dataset has no person IDs, so the proposal's person-level split is not possible. Write this as a limitation.

---

## Packet 6: Live Deaf Mode recognition (about 4 hours)

**Goal:** the user signs in front of the webcam. The app predicts the letter live and builds text. Sir requires live recognition.

**Do:**
1. In `modules/deaf_mode.py`, use `streamlit-webrtc` with a VideoProcessor. Each frame goes through MediaPipe HandLandmarker (Tasks API, RunningMode.IMAGE), then `utils/landmarks.extract_features`, then the saved classifier.
2. Load `models/sign_model.joblib` once with `@st.cache_resource`.
3. Show the predicted letter and its confidence as an overlay on the video.
4. Smooth predictions with a majority vote over the last 10 frames, so the letter does not flicker.
5. If confidence is below 0.6, or no hand is found for several frames, show "Unsupported or unclear sign". Make the threshold a named constant. This covers the proposal test case "Test unsupported sign".
6. Sign-to-text box with buttons: Add letter, Space, Delete, Clear. A letter is added only when the same stable letter is shown for a few seconds, so letters are not added by accident.
7. Do not save any frame. The camera stops cleanly when the user leaves the tab.
8. Fallback, only if streamlit-webrtc cannot be installed or run on Windows by 18 Dec at 4 pm: use `st.camera_input` for snapshot recognition, and tell the USER so the report states it honestly.

**Acceptance test:**
- Proposal test case "Show supported hand sign" passes, on live video.
- Proposal test case "Test unsupported sign" passes.
- Each of the 10 letters is recognised stably on your own hand.
- Record results in `reports/live_test.md`: each of the 10 letters, 3 attempts each, correct or wrong.

**USER:** Make each of the 10 letters 3 times in front of the webcam. Use normal room lighting and a plain background. Tell Cline the results and it will record them in `reports/live_test.md`. Note any letter that fails repeatedly.

---

## Packet 7: Practice mode (about 2 hours)

**Goal:** proposal FR9 and the practice test case.

**Do:**
1. Add a "Practice" tab in Deaf Mode.
2. Pick a random target letter from the 10. The user signs it in front of the camera.
3. If the prediction matches the target with confidence at or above the threshold, add a point and move to the next letter. Otherwise show "Try again".
4. Show a one-line text hint for each letter describing the hand shape. Write these hints yourself. Do not copy images.
5. Keep score and attempts in session state. Include a Reset button.

**Acceptance test:**
- Proposal test case "Practice a supported sign" passes.
- Practice can go through all 10 letters.

---

## Packet 9: Testing and evidence (about 2 hours)

**Goal:** every number in the final report comes from a file.

**Do:**
1. Create `reports/test_results.md`. Map each of the 10 test cases in proposal Section 9 to its steps, expected result, actual result and pass or fail.
2. Re-run the OCR evaluation and classifier metrics from the final code. Confirm the numbers match the earlier files.
3. Object detection precision and recall need a labelled set. If there is no time, write "not measured" in the report. Do not invent numbers.
4. Write `reports/screenshots_needed.md`: a list of screens to capture (welcome, Blind, Deaf, Practice, Non-Speaking).

**Acceptance test:**
- `reports/test_results.md` is complete.
- The numbers in every `reports/*.md` file match the code.

**USER:** Capture the screenshots. Do the audio, microphone and camera test cases yourself, because Cline cannot hear or see the results.

---

## Packet 10a: Report draft (about 3 hours, 19 Dec)

**Do:**
1. Create `reports/final_report.docx` (use the docx skill) following the proposal's structure:
   Abstract, Introduction and problem statement, Objectives and scope, Existing systems, Proposed solution, Requirements, System design (reuse the proposal diagrams), Technology stack, AI component, Dataset, Training and evaluation, Testing, Limitations and future work, Conclusion, References (reuse the proposal's list).
2. Pull every number from the `reports/` files.
3. Limitations must be honest. Cover: live video limits (lighting, background, one hand only), no person-level split, no ARIA support, English OCR only, Pakistani Sign Language not covered, 10 letters only, internet needed for gTTS. If the snapshot fallback from Packet 6 was used, say so.

---

## Packet 10b: Final report, slides and submission (about 3 hours, 20 Dec)

**Do:**
1. Finish the report. Fix any gaps found in testing.
2. Create a 10 to 12 slide presentation from the report, using the pptx skill.
3. Zip the project. Exclude `.venv312/`, `yolov8n.pt` and the Kaggle dataset.

**USER:** Read the whole report yourself. Rewrite anything you cannot explain in a viva. Be ready to explain: KNN, Decision Tree, why landmarks are normalised, what a confusion matrix shows, and why the split is not person-level.
