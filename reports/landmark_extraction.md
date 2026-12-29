# Landmark extraction report (Packet 4)

Generated: 21 Dec 2026 23:45
Source: `dataset\asl_alphabet_train\asl_alphabet_train`
Hand model: `models/hand_landmarker.task` (MediaPipe Tasks, IMAGE mode, num_hands=1, min_detection_confidence=0.5)
Detection rate = hands detected / images in the letter folder.
Images with no detected hand are excluded from `models/landmarks.csv`. No image is saved.

| Letter | Images | Hand detected | No hand found | Unreadable | Detection rate |
|---|---:|---:|---:|---:|---:|
| A | 3000 | 2182 | 818 | 0 | 72.73% |
| B | 3000 | 2202 | 798 | 0 | 73.40% |
| C | 3000 | 1962 | 1038 | 0 | 65.40% |
| D | 3000 | 2457 | 543 | 0 | 81.90% |
| E | 3000 | 2307 | 693 | 0 | 76.90% |
| F | 3000 | 2864 | 136 | 0 | 95.47% |
| G | 3000 | 2428 | 572 | 0 | 80.93% |
| H | 3000 | 2373 | 627 | 0 | 79.10% |
| I | 3000 | 2379 | 621 | 0 | 79.30% |
| K | 3000 | 2699 | 301 | 0 | 89.97% |
| **Total** | **30000** | **23853** | **6147** | **0** | **79.51%** |

Total run time (this run): 17.0 minutes.
