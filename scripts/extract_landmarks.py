r"""Packet 4: landmark features for the 10 supported ASL letters.

Run from the project root:
    .venv312\Scripts\python.exe scripts\extract_landmarks.py

Reads:  dataset/asl_alphabet_train/asl_alphabet_train/<LETTER>/*.jpg
Writes: models/landmarks/<LETTER>.csv and <LETTER>.json  (per letter, resumable)
        models/landmarks.csv                              (merged, used by Packet 5)
        reports/landmark_extraction.md                    (detection rate per letter)

Images are read into memory and never written anywhere (proposal NFR4).
"""

import csv
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.landmarks import extract_features  # noqa: E402  (single shared normalisation)

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K"]
N_FEATURES = 63
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
DATASET_DIR = PROJECT_ROOT / "dataset" / "asl_alphabet_train" / "asl_alphabet_train"
HAND_MODEL = PROJECT_ROOT / "models" / "hand_landmarker.task"
PER_LETTER_DIR = PROJECT_ROOT / "models" / "landmarks"
MERGED_CSV = PROJECT_ROOT / "models" / "landmarks.csv"
REPORT = PROJECT_ROOT / "reports" / "landmark_extraction.md"
MIN_DETECTION_CONFIDENCE = 0.5
PROGRESS_EVERY = 500
HEADER = ["label"] + [f"f{i}" for i in range(N_FEATURES)] + ["source"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("extract_landmarks")


def make_detector():
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
    )
    return vision.HandLandmarker.create_from_options(options)


def letter_paths(letter):
    return PER_LETTER_DIR / f"{letter}.csv", PER_LETTER_DIR / f"{letter}.json"


def process_letter(detector, letter):
    images = sorted(
        p for p in (DATASET_DIR / letter).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    stats = {"letter": letter, "images": len(images), "detected": 0, "no_hand": 0, "unreadable": 0}
    csv_path, json_path = letter_paths(letter)
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")
    started = time.time()

    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for i, img_path in enumerate(images, start=1):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                stats["unreadable"] += 1
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect(mp_image)
                if result.hand_landmarks:
                    feats = [float(v) for v in extract_features(result.hand_landmarks[0])]
                    if len(feats) != N_FEATURES:
                        raise ValueError(f"extract_features returned {len(feats)} values, expected {N_FEATURES}")
                    writer.writerow([letter, *feats, f"{letter}/{img_path.name}"])
                    stats["detected"] += 1
                else:
                    stats["no_hand"] += 1
            if i % PROGRESS_EVERY == 0 or i == len(images):
                log.info("%s: %d/%d images, %d hands detected", letter, i, len(images), stats["detected"])

    os.replace(tmp_path, csv_path)  # only a finished letter gets the real file name
    stats["seconds"] = round(time.time() - started, 1)
    json_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def merge(all_stats):
    with open(MERGED_CSV, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(HEADER)
        for stats in all_stats:
            csv_path, _ = letter_paths(stats["letter"])
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader)  # skip header
                for row in reader:
                    writer.writerow(row)


def write_report(all_stats, total_seconds):
    lines = [
        "# Landmark extraction report (Packet 4)",
        "",
        f"Generated: {datetime.now():%d %b %Y %H:%M}",
        f"Source: `{DATASET_DIR.relative_to(PROJECT_ROOT)}`",
        f"Hand model: `models/hand_landmarker.task` (MediaPipe Tasks, IMAGE mode, num_hands=1, "
        f"min_detection_confidence={MIN_DETECTION_CONFIDENCE})",
        "Detection rate = hands detected / images in the letter folder.",
        "Images with no detected hand are excluded from `models/landmarks.csv`. No image is saved.",
        "",
        "| Letter | Images | Hand detected | No hand found | Unreadable | Detection rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    total = {"images": 0, "detected": 0, "no_hand": 0, "unreadable": 0}
    for s in all_stats:
        rate = s["detected"] / s["images"] * 100 if s["images"] else 0.0
        lines.append(f"| {s['letter']} | {s['images']} | {s['detected']} | {s['no_hand']} | "
                     f"{s['unreadable']} | {rate:.2f}% |")
        for k in total:
            total[k] += s[k]
    total_rate = total["detected"] / total["images"] * 100 if total["images"] else 0.0
    lines.append(f"| **Total** | **{total['images']}** | **{total['detected']}** | **{total['no_hand']}** | "
                 f"**{total['unreadable']}** | **{total_rate:.2f}%** |")
    lines += ["", f"Total run time (this run): {total_seconds / 60:.1f} minutes.", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main():
    if not HAND_MODEL.exists():
        sys.exit(f"Missing {HAND_MODEL}. Put hand_landmarker.task in models/ first.")
    if not DATASET_DIR.exists():
        sys.exit(f"Dataset folder not found: {DATASET_DIR}")
    missing = [letter for letter in LETTERS if not (DATASET_DIR / letter).is_dir()]
    if missing:
        sys.exit(f"Missing letter folders in dataset: {missing}")

    PER_LETTER_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    all_stats = []
    detector = make_detector()
    try:
        for letter in LETTERS:
            csv_path, json_path = letter_paths(letter)
            if csv_path.exists() and json_path.exists():
                log.info("%s: already done, skipping", letter)
                all_stats.append(json.loads(json_path.read_text(encoding="utf-8")))
                continue
            log.info("%s: processing", letter)
            all_stats.append(process_letter(detector, letter))
    finally:
        detector.close()

    merge(all_stats)
    write_report(all_stats, time.time() - started)
    rows = sum(s["detected"] for s in all_stats)
    log.info("Done. %d feature rows in %s", rows, MERGED_CSV)
    log.info("Report: %s", REPORT)


if __name__ == "__main__":
    main()
