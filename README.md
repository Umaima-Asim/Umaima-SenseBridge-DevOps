# SenseBridge AI

An AI-Powered Multi-Accessibility Assistant.

## Project Structure

```
SenseBridge_AI/
├── app.py                 # Main Streamlit application entry point
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation (this file)
├── .gitignore             # Git ignore rules
├── modules/               # Accessibility mode modules
│   ├── __init__.py
│   ├── blind_mode.py      # Blind Mode – AI Vision Assistant (placeholder)
│   ├── deaf_mode.py       # Deaf Mode – Sign Language Assistant (placeholder)
│   └── non_speaking_mode.py  # Non-Speaking Mode – Communication Assistant (placeholder)
├── utils/                 # Utility modules
│   ├── __init__.py
│   ├── camera.py          # Camera helpers (placeholder)
│   └── speech.py          # Speech helpers (placeholder)
├── models/                # Trained AI models (future)
├── dataset/               # Training datasets (future)
└── assets/                # Images, icons, and static assets
```

## How to Run

1. Make sure you have Python installed (3.9 or newer).

2. Open a terminal in the project folder (`SenseBridge_AI`).

3. Activate your virtual environment (if you have one):

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

4. Install the required dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

5. Run the Streamlit application:

   ```powershell
   streamlit run app.py
   ```

6. The app will open in your default web browser. Select an accessibility
   mode from the sidebar or from the mode cards on the welcome page.

## Notes

- AI models are not implemented yet. All mode pages currently show
  placeholder content.
- No datasets or large model files are included.
## DevOps Project
This project is prepared for Docker, Docker Compose, GitHub Actions, and cloud deployment.
