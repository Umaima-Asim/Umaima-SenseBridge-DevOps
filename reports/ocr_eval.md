# OCR Evaluation (EasyOCR) - Packet 2

Five printed-text images were rendered with PIL (Arial font,
C:\Windows\Fonts\arial.ttf) with different sentence lengths and saved
in dataset/ocr_test/; ground truth is in dataset/ocr_test/labels.txt.

Each image was run through EasyOCR (English, CPU) and the OCR output was
compared with the ground truth. Metrics: Character Error Rate (CER) and
Word Error Rate (WER). The Levenshtein distance is implemented in this
script (scripts/ocr_eval.py); no jiwer or other external metric package
is used. Text is normalized (lowercased, punctuation removed, whitespace
collapsed) before scoring.

## Per-image results

| Image | True text | Predicted text | CER | WER |
| --- | --- | --- | --- | --- |
| ocr_01.png | Hello world. | Hello world. | 0.000 | 0.000 |
| ocr_02.png | The quick brown fox jumps over the lazy dog. | The quick brown fox jumps over the lazy dog: | 0.000 | 0.000 |
| ocr_03.png | SenseBridge AI reads printed text for blind users. | SenseBridge Al reads printed text for blind users. | 0.020 | 0.125 |
| ocr_04.png | Take one tablet twice daily after meals. | Take one tablet twice daily after meals. | 0.000 | 0.000 |
| ocr_05.png | Meeting at Room 101, Building B, at 2:30 pm. | Meeting at Room 101, Building B, at 2.30 pm: | 0.000 | 0.000 |

**Average CER: 0.004**
**Average WER: 0.025**

