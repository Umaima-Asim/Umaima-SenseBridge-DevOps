"""Shared landmark normalisation.

Used by scripts/extract_landmarks.py (training data) and modules/deaf_mode.py (live camera).
Both must call this one function, so the features match exactly.
"""

import numpy as np

N_LANDMARKS = 21
WRIST = 0


def extract_features(hand_landmarks):
    """21 MediaPipe hand landmarks -> 63 floats.

    Every point is moved so the wrist is at the origin, then divided by the largest
    wrist-to-point distance. The result does not depend on where the hand is in the
    frame or how far it is from the camera.

    hand_landmarks: sequence of 21 objects with .x, .y, .z (MediaPipe NormalizedLandmark).
    """
    if len(hand_landmarks) != N_LANDMARKS:
        raise ValueError(f"expected {N_LANDMARKS} landmarks, got {len(hand_landmarks)}")
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=float)
    pts = pts - pts[WRIST]
    scale = np.linalg.norm(pts, axis=1).max()
    if scale > 0:
        pts = pts / scale
    return pts.flatten()
