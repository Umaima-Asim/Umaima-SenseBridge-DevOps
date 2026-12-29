"""
Speech utility module for SenseBridge AI.

Provides Text-to-Speech (TTS) and Speech-to-Text (STT) functionality
for the Blind Mode accessibility assistant.

TTS uses gTTS: MP3 bytes are generated in memory with ``io.BytesIO`` and
played in the browser with ``st.audio(bytes, format="audio/mp3",
autoplay=True)``. STT uses SpeechRecognition with Google Web Speech API
(requires internet).
"""

import io
import logging

import streamlit as st
from gtts import gTTS
import speech_recognition as sr

logger = logging.getLogger(__name__)


class SpeechEngine:
    """Manages text-to-speech playback with gTTS in the browser.

    Generates MP3 bytes in memory and plays them with Streamlit's audio
    element so the browser handles playback. Only one message plays at a
    time; ``stop()`` clears the audio element from session state.
    """

    def __init__(self):
        # Last spoken text lives in session state so it survives Streamlit
        # reruns: the module singleton (and this instance) is recreated on
        # every run, so a plain attribute would be lost and "Repeat" would
        # silently do nothing.
        st.session_state.setdefault("tts_last_text", None)

    def _next_audio_key(self):
        """Return a new, monotonically increasing audio element key."""
        key = st.session_state.get("tts_audio_key", 0) + 1
        st.session_state["tts_audio_key"] = key
        return key

    def speak(self, text: str, interrupt: bool = False):
        """Speak text aloud using gTTS played in the browser.

        Args:
            text: The text to speak.
            interrupt: If True, stop any currently playing speech first.
        """
        if interrupt:
            self.stop()

        st.session_state["tts_last_text"] = text

        try:
            tts = gTTS(text=text, lang="en")
            mp3_bytes = io.BytesIO()
            tts.write_to_fp(mp3_bytes)
            mp3_bytes.seek(0)

            st.session_state["tts_audio"] = mp3_bytes.read()
            st.audio(
                st.session_state["tts_audio"],
                format="audio/mp3",
                autoplay=True,
            )
        except Exception as e:
            logger.error(f"gTTS text-to-speech failed: {e}")
            st.warning(f"Text-to-speech is unavailable (gTTS failed): {text}")

    def stop(self):
        """Stop any currently playing speech.

        Clears the audio element from session state so it no longer
        renders on the next rerun.
        """
        st.session_state["tts_audio"] = None
        self._next_audio_key()

    @property
    def is_speaking(self) -> bool:
        """Return whether speech is currently playing.

        Browser-based playback cannot be tracked precisely from the
        server, so this always returns False.
        """
        return False


# Singleton instance
speech_engine = SpeechEngine()


def speak_text(text: str, interrupt: bool = False):
    """Speak text aloud using gTTS played in the browser.

    Args:
        text: The text to speak.
        interrupt: If True, stop any currently playing speech first.
    """
    speech_engine.speak(text, interrupt=interrupt)


def stop_speech():
    """Stop any currently playing speech."""
    speech_engine.stop()


def is_speaking() -> bool:
    """Return True if speech is currently playing."""
    return speech_engine.is_speaking


def repeat_last():
    """Replay the last spoken text, if any.

    The last text is stored in session state (see ``speak()``), so this
    works across Streamlit reruns even though the speech engine instance
    is recreated on every run.
    """
    text = st.session_state.get("tts_last_text")
    if text:
        speak(text, interrupt=True)


def listen_for_command(timeout: int = 5, phrase_timeout: int = 10):
    """Listen for a voice command using the microphone.

    Uses SpeechRecognition with Google Web Speech API.
    Requires an internet connection for recognition.

    Args:
        timeout: Seconds to wait for speech to start before giving up.
        phrase_timeout: Seconds to wait for the phrase to complete.

    Returns:
        str: The recognized text, or empty string if recognition failed.
    """
    recognizer = sr.Recognizer()

    # Check microphone availability before attempting to record.
    # sr.Microphone() can succeed even with no physical mic, but the
    # context manager's __exit__ will call .close() on a None stream,
    # causing 'NoneType' object has no attribute 'close'.
    try:
        mic_names = sr.Microphone.list_microphone_names()
        if not mic_names:
            st.error("No microphone detected on this system.")
            st.write("Please connect a microphone to use voice commands.")
            return ""
    except Exception:
        # If enumeration itself fails, proceed and let the context
        # manager handle the error below.
        pass

    try:
        microphone = sr.Microphone()
    except Exception as e:
        st.error(f"Microphone initialization error: {e}")
        st.write("Please check that a microphone is connected and accessible.")
        return ""

    try:
        with microphone as source:
            st.info("🎤 Listening... Speak now.")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_timeout)

        st.info("🔄 Processing your voice command...")
        text = recognizer.recognize_google(audio)
        st.success(f"You said: {text}")
        return text

    except AttributeError as e:
        # Handle the specific 'NoneType' object has no attribute 'close'
        # error that occurs when the microphone stream is None during
        # context manager cleanup.
        error_msg = str(e).lower()
        if "close" in error_msg:
            st.error("Microphone device error: unable to access the microphone.")
            st.write("Please check that a microphone is connected and accessible.")
            return ""
        # Re-raise unexpected AttributeErrors — do not suppress them.
        raise

    except sr.WaitTimeoutError:
        st.warning("No speech detected within the time limit.")
        return ""
    except sr.UnknownValueError:
        st.warning("Could not understand the audio. Please try again.")
        return ""
    except sr.RequestError as e:
        st.error(f"Speech recognition service error: {e}")
        st.write("Make sure you have an internet connection for voice recognition.")
        return ""
    except OSError as e:
        st.error(f"Microphone error: {e}")
        st.write("Please check that a microphone is connected and accessible.")
        return ""
    except Exception as e:
        st.error(f"Voice recognition error: {e}")
        return ""


# Module-level convenience functions
def speak(text: str, interrupt: bool = False):
    """Speak text aloud."""
    speak_text(text, interrupt=interrupt)


def listen(timeout: int = 5, phrase_timeout: int = 10):
    """Listen for a voice command."""
    return listen_for_command(timeout=timeout, phrase_timeout=phrase_timeout)