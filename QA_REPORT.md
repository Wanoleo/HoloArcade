# HoloArcade — End-to-End QA Report

**Date:** 2026-12-08 · **Build:** current working tree (uncommitted) · **Reference templates:** `9b21296099e6e42c` · **Classifiers:** unchanged (2026-12-07)

## Verdict

**PASS.** One defect was found and fixed during QA: accepted diagnostics events could not be linked to their scored rows by ID. No blocking issues remain. The limitations are listed at the end.

## Scope and method

| # | Test | Type |
|---|---|---|
| 1 | Audit of your real gameplay data (sessions played after the reference fix) | Physical webcam play by the user, real data |
| 2 | Three application launches through the real `main.run_game` | Replay: real games, live evaluation, worker-process classifiers, reference and report; recorded landmarks replace the webcam |
| 3 | Demo-video footage through real MediaPipe, recognizer and live evaluation | Real footage, not in the dataset |
| 4 | Six gestures × two hands through the live evaluation pipeline (240 events, from the earlier fix) | Replay with live-like perturbation |
| 5 | Full regression suite | Automated |
| 6 | Dashboard rendering at 960×540, 1280×720 and 1920×1080 | Offscreen render |

## 1. Real gameplay data (your sessions)

| Check | Result |
|---|---|
| Live files / lines / corrupt lines | 26 / 131 / **0** |
| Reference-scored rows / duplicate trial IDs | 116 / **0** |
| Rows loaded into the cumulative report | **116 / 116** (23 sessions: escape 61, soccer 31, board 24) |
| Rows by reference version | 72 legacy, 14 old templates, 30 current: all re-verified and kept |
| All three classifiers scored every row | **Yes** (116/116; 30/30 inference complete) |
| Confusion-matrix total per model | 116 = scored count |
| Diagnostics decisions reproduced exactly by the current reference | **68 / 68** |
| Accepted events ↔ scored rows | 30 accepted → exactly 1 row each; 38 rejected → 0 rows |
| `player`/`evaluator` rows from earlier methods | 15, excluded as designed |

**Cumulative results** (agreement with the reference):

| Model | Accuracy | Macro F1 | Median latency |
|---|---|---|---|
| SVM | **89.66%** | 0.882 | 1.37 ms |
| KNN | 87.07% | 0.863 | 4.56 ms |
| RF | 69.83% | 0.792 | 23.19 ms |

**Per-gesture support (all 6 now present):** open_palm 20, fist 44, pointing 9, thumbs_up 5, pinch 31, two_fingers 7. RF's weaknesses are pinch (10/31 correct) and fist (34/44 correct; RF abstains below 0.50 confidence). SVM classifies all 44 fist rows correctly.

**Post-fix reference decisions in real play** (68 events, 7 sessions):

| | Count |
|---|---|
| Accepted | 30 (44%) |
| Rejected: ambiguous | 33 (49%) |
| Rejected: too far | 5 (7%), at distances 3.7–5.3 |

- **two_fingers:** 7 of the 8 events nearest to two_fingers were accepted.
- **Most frequent ambiguous pairs:** pinch vs fist, pinch vs pointing, open_palm vs pinch.

**Real-play performance:** median FPS at capture was escape 23.4, soccer 19.1 and board 18.2 (minimum 13.5).

## 2. Application E2E (three launches, final code)

| Step | Expected | Result |
|---|---|---|
| Launch 1: report before any play | Empty: N/A, best model N/A, 0/6 | ✅ |
| HoloEscape: 10 events | Scored automatically, no keys | ✅ 10 events, 10 scored |
| Report after the game | 10 cumulative; best model shown | ✅ (SVM) |
| Press `3` in the report | No third tab; stays on Per-Class | ✅ |
| Launch 2: report before play | History from launch 1 | ✅ 10 |
| HoloSoccer, HoloBoard, R restart | New session each time; cumulative grows | ✅ 10 → 19 → 26 → 30 |
| F11 fullscreen | Layout scales, no overlap | ✅ |
| Launch 3: straight into the report, reopened 3× | 30, no duplicates | ✅ 30 every time |
| Rows on disk = unique loaded = sum scored | Equal | ✅ 30 = 30 = 30 |
| Diagnostics events = session events | Equal | ✅ 31 = 31 |
| Accepted events linked by `trial_id` | All | ✅ 30/30 |
| App exit codes | 0 | ✅ 0, 0, 0 |
| Best-model tie-break | All three tied on accuracy and F1 → lowest latency | ✅ SVM (1.66 ms) |

## 3. Real footage (demo-video webcam inset, MediaPipe)

| | Result |
|---|---|
| Frames / hand detected | 3,179 / 572 |
| Gesture events | 10 |
| Accepted (old reference → final) | 2 → **4**, all correct |
| Rejected | 5 too far, 1 ambiguous |
| Classifier agreement on accepted | 4/4 for all three |

The inset is 192×108 upscaled 4×, so its landmarks are distorted. Ten events are too few for an accuracy claim.

## 4. Six gestures × both hands through the live pipeline (240 events)

| | Old reference | Final |
|---|---|---|
| Accepted | 132 (55%) | **186 (77.5%)** |
| Reference labels correct | 128 (97.0%) | **182 (97.8%)** |
| two_fingers accepted | 12/40 | **38/40** (all correct) |
| open_palm accepted | 11/40 | **36/40** (all correct) |
| New wrong labels introduced | — | **0** |

## 5. Regression suite

`python -m unittest discover -s tests -p "test_*.py"` → **78 tests, OK.**

## 6. Dashboard

| Check | Result |
|---|---|
| Navigation | 1. Overview · 2. Per-Class & CM · Export HTML · Back; widened, original styling |
| Overview content | Best Performing Model, Training Samples, Live Testing Samples, Gameplay Sessions, Gesture Coverage, table, caption, "Overall Model Performance" chart |
| Best model highlight | Matches the computed ranking (SVM) in the table and the HTML export |
| Per-Class & CM tab | Unchanged |
| Windowed (960×540, 1280×720) and fullscreen (1920×1080) | No overlap or clipping |
| HTML export | Works; shows Best Performing Model and highlights its row |
| Footer | "1/2 = tabs, M = hub" |

## Defect found and fixed during QA

| ID | Severity | Issue | Fix | Verified |
|---|---|---|---|---|
| QA-1 | Low (traceability) | Diagnostics `event_id` and scored-row `trial_id` were generated independently. Accepted events could only be matched to their scored rows by comparing landmarks (all 30 did match). | Accepted diagnostics events now record the scored row's `trial_id` (`src/live_evaluation.py`). | Unit test and E2E: 30/30 linked |

## Unchanged (verified)

- **Classifier files:** `best_model`, `knn`, `svm` and `random_forest` `.joblib` last written 2026-12-07.
- **Unchanged areas:** the training data, game graphics, mechanics, gesture controls, metric calculations and confusion-matrix design.
- **Saved history:** never rewritten.

## Limitations

1. **Reference labels are estimates.** They are automatic template labels, not human-verified ground truth; the dashboard reports agreement with the reference.
2. **Real-play acceptance is 44%.** Most rejections in real play are ambiguous (49%), not "too far" (7%), and pinch is the most often rejected (16 of 27 events nearest to pinch). This is the margin rule keeping wrong labels out. Raising acceptance further would trade off reliability and would need a separate change.
3. **Small real samples.** Sample sizes for some gestures in real play are small: thumbs_up 5, two_fingers 7 and pointing 9. Their per-class figures are not yet stable.
4. **In-sample replays.** Replays in tests 2 and 4 use training recordings, so classifier agreement there is in-sample.
5. **Per-Class tab footer line.** The accuracy line touches the right edge of its box but is not clipped. That tab was left unchanged by request.
6. **Harness FPS.** Header FPS in harness screenshots (8 FPS in fullscreen) comes from software rendering under the dummy video driver. Real-play FPS is in section 1.

Screenshots: `results/visual_verification/qa_final/`.
