"""
Camera utility module for SenseBridge AI.

Provides camera snapshot capture and image loading helpers for the
Blind Mode accessibility feature. Supports single-frame capture
(not continuous streaming) and image file loading from uploads.
"""

import cv2
import numpy as np
import streamlit as st


def capture_webcam_snapshot():
    """Capture a single snapshot from the default webcam.

    Opens the camera, takes one frame, and immediately releases the camera.
    Does not implement continuous streaming.

    Returns:
        numpy.ndarray or None: The captured frame as a BGR numpy array,
        or None if the camera is unavailable or capture fails.
    """
    try:
        # Open the default camera (index 0)
        cap = cv2.VideoCapture(0)

        # Check if camera opened successfully
        if not cap.isOpened():
            st.error(
                "Unable to access the webcam. "
                "Please make sure a camera is connected and not in use by another application."
            )
            return None

        # Capture a single frame
        ret, frame = cap.read()

        # Release the camera immediately after capture
        cap.release()

        if not ret or frame is None:
            st.error(
                "Failed to capture image from the webcam. "
                "Please try again or use the image upload option instead."
            )
            return None

        return frame

    except Exception as e:
        st.error(f"Camera error: {str(e)}")
        return None


def load_uploaded_image(uploaded_file):
    """Load an image file uploaded through Streamlit's file uploader.

    Args:
        uploaded_file: A Streamlit UploadedFile object from st.file_uploader.

    Returns:
        numpy.ndarray or None: The loaded image as a BGR numpy array,
        or None if the file cannot be read.
    """
    try:
        # Read the uploaded file as bytes
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)

        # Decode the image using OpenCV
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            st.error(
                "Unable to read the uploaded image. "
                "Please make sure it is a valid image file (JPG, JPEG, or PNG)."
            )
            return None

        return image

    except Exception as e:
        st.error(f"Image upload error: {str(e)}")
        return None