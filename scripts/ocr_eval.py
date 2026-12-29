"""OCR evaluation for SenseBridge AI (Packet 2).

Computes Character Error Rate (CER) and Word Error Rate (WER) of EasyOCR
against the ground-truth labels in dataset/ocr_test/labels.txt for the
printed-text images in dataset/ocr_test/.

The Levenshtein distance is implemented here from scratch. No jiwer or
other external metric package is installed or used.
"""

from pathlib import Path

import easyocr

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "dataset" / "ocr_test"
LABELS = TEST_DIR / "labels.txt"
REPORT = ROOT / "reports" / "ocr_eval.md"


def levenshtein(a, b):
    """Levenshtein edit distance between two sequences (strings or token lists).

    Uses two rolling rows so only O(min(len(a), len(b))) memory is needed.
    """
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1
            current[j] = min(
                current[j - 1] + 1,      # insertion
                previous[j] + 1,         # deletion
                previous[j - 1] + cost,  # substitution
            )
        previous = current
    return previous[-1]


def normalize(text):
    """Lowercase, strip punctuation, collapse whitespace."""
    kept = [ch for ch in text.lower() if ch.isalnum() or ch.isspace()]
    return " ".join("".join(kept).split())


def cer(ref, hyp):
    """Character error rate: Levenshtein distance / reference length."""
    return levenshtein(ref, hyp) / max(1, len(ref))


def wer(ref, hyp):
    """Word error rate: Levenshtein distance on word lists / reference word count."""
    ref_words = ref.split()
    hyp_words = hyp.split()
    return levenshtein(ref_words, hyp_words) / max(1, len(ref_words))


def load_labels(path):
    """Parse labels.txt into [(image_name, true_text), ...]."""
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        name, text = line.split(":", 1)
        items.append((name.strip(), text.strip()))
    return items


def main():
    labels = load_labels(LABELS)
    reader = easyocr.Reader(["en"], gpu=False)

    rows = []
    for name, true_text in labels:
        result = reader.readtext(str(TEST_DIR / name))
        predicted = " ".join(item[1] for item in result)
        ref_norm = normalize(true_text)
        hyp_norm = normalize(predicted)
        rows.append((name, true_text, predicted, cer(ref_norm, hyp_norm), wer(ref_norm, hyp_norm)))

    avg_cer = sum(row[3] for row in rows) / len(rows)
    avg_wer = sum(row[4] for row in rows) / len(rows)

    lines = [
        "# OCR Evaluation (EasyOCR) - Packet 2",
        "",
        "Five printed-text images were rendered with PIL (Arial font,",
        r"C:\Windows\Fonts\arial.ttf) with different sentence lengths and saved",
        "in dataset/ocr_test/; ground truth is in dataset/ocr_test/labels.txt.",
        "",
        "Each image was run through EasyOCR (English, CPU) and the OCR output was",
        "compared with the ground truth. Metrics: Character Error Rate (CER) and",
        "Word Error Rate (WER). The Levenshtein distance is implemented in this",
        "script (scripts/ocr_eval.py); no jiwer or other external metric package",
        "is used. Text is normalized (lowercased, punctuation removed, whitespace",
        "collapsed) before scoring.",
        "",
        "## Per-image results",
        "",
        "| Image | True text | Predicted text | CER | WER |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, true_text, predicted, c, w in rows:
        lines.append(f"| {name} | {true_text} | {predicted} | {c:.3f} | {w:.3f} |")
    lines += [
        "",
        f"**Average CER: {avg_cer:.3f}**",
        f"**Average WER: {avg_wer:.3f}**",
        "",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
