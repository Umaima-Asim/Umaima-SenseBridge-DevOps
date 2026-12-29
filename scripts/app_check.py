"""Smoke test for the SenseBridge AI app. Fails on any exception in each page."""

import os
import sys
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, PROJECT_ROOT)
APP_PATH = os.path.join(PROJECT_ROOT, "app.py")


def blind_script():
    from modules.blind_mode import show_blind_mode
    import modules.blind_mode as bm
    bm.webrtc_streamer = lambda **kwargs: None
    show_blind_mode()



def non_speaking_script():
    from modules.non_speaking_mode import show_non_speaking_mode
    show_non_speaking_mode()


def deaf_script():
    from modules.deaf_mode import show_deaf_mode
    import modules.deaf_mode as dm
    dm.webrtc_streamer = lambda **kwargs: None
    show_deaf_mode()


def check_no_exception(at, step):
    if len(at.exception) > 0:
        raise RuntimeError(f"{step}: app raised exception: {at.exception[0].value}")
    print(f"{step}: OK")



def run_welcome():
    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    check_no_exception(at, "Welcome page (app.py)")


def run_blind():
    at = AppTest.from_function(blind_script, default_timeout=60).run()
    check_no_exception(at, "Blind Mode page")


def run_non_speaking():
    at = AppTest.from_function(non_speaking_script, default_timeout=60).run()
    check_no_exception(at, "Non-Speaking page")
    boxes = list(at.text_area) + list(at.text_input)
    if not boxes:
        raise RuntimeError("No text box found on Non-Speaking page")

    boxes[0].input("Hello test").run()
    speak_button = next(b for b in at.button if "Speak" in b.label)
    speak_button.click().run()
    check_no_exception(at, "Non-Speaking Speak")


def run_deaf():
    at = AppTest.from_function(deaf_script, default_timeout=120).run()
    check_no_exception(at, "Deaf Mode page")


def main():
    run_welcome()
    run_blind()
    run_non_speaking()
    run_deaf()

    print("All checks passed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Test failed: " + str(e))
        import traceback
        traceback.print_exc()
        sys.exit(1)