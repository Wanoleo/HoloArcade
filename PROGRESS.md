# Implementation progress

- Grouped recorded-ID cross-validation and final full-data retraining implemented in `src/train_models.py`; optional verified mapping documented in README. 7,457 raw and cleaned rows; 4,682 Left, 2,775 Right. Physical session mapping unknown, selection provisional.
- Models retrained: KNN macro F1 0.87398, SVM 0.91132, Random Forest 0.94456; selected Random Forest. These are provisional offline scores, not gameplay accuracy.
- Live capture, independent keyboard labels, session JSONL persistence, metrics and overlay implemented in `src/live_evaluation.py` and `main.py`. Report loader and HTML export show latest live session; raw/fallback fields added to recognizer.
- `python -m unittest discover -s tests -q`: 43 tests passed; includes separate 100-trial fixture at 80%. `cmd /c run_holoarcade.bat --help`: exit 0. No physical gameplay webcam test performed.
- Remaining: full dashboard visualization and controls, response/coverage/tracking timing, stabilization and asynchronous sampling, webcam recovery, comprehensive requested test matrix, independently verified physical grouping, and physical webcam verification. Historical offline plots are legacy and do not describe retrained model performance.
- Added optional F7 guided capture with a three-second response window and 0.75 seconds of continuous hand presence. Independent confirmation remains mandatory. This is not pose stabilization; background inference, performance benchmarks, and full dashboard remain pending.

## Engineering and QA acceptance matrix (2026-12-08)

| Requirement | Status | Evidence / remaining work |
|---|---|---|
| Guided pose stability and reset | PENDING | Normalized pose threshold and tracking-loss reset implemented; focused tests pass. Hand-switch and physical behavior still need verification. |
| Manual capture and independent confirmation | PENDING | Existing unit tests cover confirmation; end-to-end game verification remains. |
| Bounded background inference and shutdown | PENDING | Inference remains synchronous. |
| Evaluation enabled/disabled benchmark | PENDING | No benchmark performed. |
| Complete live dashboard and session history | PENDING | Existing dashboard shows partial results; requested charts and selection remain. |
| Regenerate offline validation plots | PENDING | Historical plots remain. |
| Camera recovery and corrupted-file handling | PENDING | Not implemented or verified. |
| Full automated regression suite | PASS | `python -m unittest discover -s tests -q`: 45 tests passed in 11.770 seconds. |
| End-to-end game, report and launcher verification | PENDING | No end-to-end run during this update. Earlier BAT `--help` passed. |
| Physical webcam verification | PENDING | Not attempted in this update; hardware availability not established. |
| Physical recording-session mapping | PENDING | Requires independently verified mapping. |

## Follow-up evidence

- PASS: dedicated hand-switch stabilization regression; `python -m unittest tests.test_live_evaluation -q` passed six tests.
- PENDING: background evaluation uses one worker and at most one pending captured trial; all models share a read-only normalized observation. Focused test passes, but saturation, failures, interrupted trials and shutdown still require further tests. Closing a session with an unconfirmed pending trial currently discards it.
- PENDING: synthetic 10-trial microbenchmark using real saved models measured mean capture call 38.597 ms synchronous versus 0.541 ms asynchronous, and mean completion 38.601 versus 45.696 ms. This is not an FPS benchmark or a gameplay result.
- PASS: camera 0 opened and returned a 640x480 frame; `cmd /c run_holoarcade.bat --max-frames 10` exited 0. No person performed a physical evaluation.
- PASS: full regression prior to final capture guard: 47 tests, 20.194 seconds. Full regression must be repeated following that guard.
- PENDING: dashboard completion, session selection, offline plot regeneration, webcam recovery, persistence hardening, real gameplay evaluation and performance measurement remain incomplete. Physical recording-session mapping remains unverified.
- PASS: final full regression after capture guard: 47 tests in 18.488 seconds.

## Current-session dashboard correction

Gameplay now starts a fresh in-memory evaluation session automatically; returning to the report within the same launch uses that session rather than loading the newest archived session. The current report and its HTML export do not display legacy offline plots. Guided capture starts automatically and still requires independent keyboard confirmation. Restarting or entering another game creates a new session. Offline validation remains in metadata.

This correction is incomplete: full per-class statistics, detection coverage, a separate offline validation interface, exhaustive lifecycle tests, and physical verification are still required. The report displays a live numeric confusion matrix but has not been physically checked. Do not treat it as release-ready.
- Regression after current-session changes: `python -m unittest discover -s tests -q` passed 47 tests in 16.304 seconds. These existing tests do not establish acceptance tests A–J or physical gameplay performance.

## Dashboard follow-up

- Per-class precision, recall, F1 and support now use verified current-session observations; a deterministic test checks class values and confusion-matrix denominator.
- Runtime view records hand-tracking latency and frame detection coverage. Coverage is detected frames divided by gameplay frames; it is not classification accuracy. Unverified observations are excluded from classification metrics; misses and low-confidence predictions are abstentions counted as incorrect.
- Full automated suite: 48 tests passed in 16.451 seconds. This does not establish all acceptance scenarios A-J. Camera access was established in a previous run, but no new physical gesture evaluation was conducted.
- Pending: model comparison charts, complete runtime and per-hand presentation, separately accessible offline validation, complete export/session timestamps, dashboard layout verification, lifecycle acceptance tests and genuine gameplay performance measurements.

## Feature-freeze verification

- Live overview comparison bars use current-session accuracy; session start and last verified timestamps are included in the exported live summary. Offline validation is exported separately via `python -m src.report_view`.
- Automated suite before the final hand-summary display adjustment: 49 tests passed in 15.387 seconds, including a test that legacy comparison accuracy is absent from an empty live export. The final display adjustment requires a fresh full-suite run.
- Camera 0 opened and returned a 640x480 frame. No human performed independent gesture confirmation, so genuine gameplay classification and FPS were not measured.
- PENDING: complete dashboard layout and tab verification, runtime FPS/response/unverified counts, fully formatted matching HTML, mocked end-to-end lifecycle tests A-J, and gameplay performance. Next action: add integration fixtures driving `run_game` with mocked camera, events and evaluator, then verify each transition and export; physically validate the dashboard with an operator.
 - Final regression after display adjustment: 49 tests passed in 13.673 seconds.

## Release QA acceptance matrix

| Check | Status | Evidence / next action |
|---|---|---|
| A fresh launch | PENDING | Fresh-report UI integration still needs a mocked-camera assertion for zero trials and N/A. |
| B automatic session | PASS | `test_application_lifecycle` drives actual `run_game` and observes new sessions for Escape, Soccer and Board. |
| C labeled gestures | PENDING | Unit metrics pass; actual-loop capture and independent labeling remain to be exercised. |
| D hub persistence | PASS (empty session) | Actual loop retains the Board session ID in the report; repeat with verified trials. |
| E new game reset | PASS (empty sessions) | Actual loop creates distinct session IDs on switching games; repeat with labeled trials. |
| F restart | PASS (empty session) | Actual loop creates a new ID on Escape restart; repeat with labeled trials. |
| G application restart | PENDING | Add two `run_game` invocations with an archived session fixture and assert fresh report state. |
| H historical isolation | PENDING | Empty-export isolation has a unit test; add actual-loop archived fixture. |
| I all games | PENDING | All three automatic starts exercised; capture/confirmation/report flow per game remains. |
| J gameplay performance | PENDING | Equivalent enabled/disabled gameplay benchmark not run. Prior synthetic single-capture benchmark is not an FPS result. |
| Dashboard and export | PENDING | No resolution/fullscreen layout inspection or complete export equivalence check performed. |
| Full regression | PASS | `python -m unittest discover -s tests -q`: 50 tests in 41.465 seconds. |
| BAT startup | PASS | `cmd /c run_holoarcade.bat --max-frames 10` exited 0 with camera frames. |
| Physical gesture evaluation | PENDING | Camera accessible; independent human gesture labels and gameplay performance not measured. |

Next action: extend `tests/test_application_lifecycle.py` with mocked landmark detections, capture and confirmation events, and assert current and archived session isolation across two application runs; then inspect rendered tabs at supported sizes and measure equivalent gameplay loops.

## Non-empty lifecycle follow-up

- A/B/D/E/F/G: actual `run_game` mocked-camera fixture opens a fresh report, starts Escape, confirms 10 trials, returns to the report, starts Soccer, confirms one trial, restarts Soccer, starts Board, confirms one trial, and opens the report. A second launch with saved fixture files starts empty. Both lifecycle tests pass.
- C: the ten Escape trials have identical classifier inputs, 100% accuracy and confusion-matrix total 10; other macro metrics and independent reference comparison require additional assertions.
- H: fixture files persist across the second launch, but they are in an isolated temporary directory, and malicious historical offline and delayed-worker artifacts were not injected; remains pending.
- I: labeled trials were exercised for Escape, Soccer and Board; full report and guided-mode flows for each remain pending.
- J: mocked no-hand Board loop, 60 frames including startup, evaluation disabled 22.14 FPS, enabled 26.76 FPS. No classifier evaluation occurred; these are not representative performance measurements. Next action: benchmark controlled frames containing captured poses and report per-model latency and dropped observations.
- Dashboard: resolution/fullscreen inspection and export equivalence remain pending. Next action: render each tab at supported sizes with non-empty fixture data and compare exported values.
- Full final regression: 51 tests passed in 16.032 seconds.

## Final acceptance gap follow-up

- C: PASS for deterministic mixed-outcome metrics. `test_mixed_independent_reference_all_models` independently calculates each model's accuracy, six-class macro precision/recall/F1, support and confusion matrix with imbalance, errors, missed detection and abstention.
- H: PARTIAL. `test_delayed_old_session_cannot_change_new_session` verifies separate evaluator instances; a full application-level delayed-worker and historical-artifact injection remains unverified.
- I: PENDING. Manual labeled game-loop coverage exists; guided gameplay for all games, dashboard resolution/fullscreen layout and export equivalence still need testing. Next action: replay stable detections while advancing a mocked clock through guided capture, render and inspect each report tab.
- J: PENDING. A synthetic worker microbenchmark used 150 repeated landmark observations and saved classifiers; median/p95 work time was 0.070/0.136 ms disabled and 0.092/1.034 ms enabled, with 12 completed trials. Mean model latency was KNN 13.575 ms, SVM 1.802 ms, RF 32.540 ms. It is not a controlled full-game FPS benchmark and does not support a gameplay performance claim. Next action: benchmark repeatable replay-driven application frames with and without evaluation, excluding startup, over multiple runs.
- Full regression after gap tests: 53 tests passed in 22.944 seconds.

## H/I/J application-level follow-up

- H PARTIAL: `test_old_inference_and_historical_data_are_isolated_in_game_loop` injects nonzero legacy CSV/JSON, archived gameplay data and a legacy image; fresh report is empty and a new game's report has a distinct ID and zero trials after a controlled delayed worker. The fixture does not independently relaunch after this test (another lifecycle test covers a fresh launch). The old worker is waited on by `close()` before the new game starts; the test therefore demonstrates isolation by blocking, not concurrent completion. An unconfirmed old trial remains pending and is not persisted. Next action: decide and implement safe nonblocking transition and explicit handling of interrupted trials, then retest.
- I PENDING: adjusted per-class report vertical placement to avoid drawing content directly under model buttons; focused renderer tests pass. Screenshots, visual inspection, guided game-loop coverage across all games, and export equivalence have not been completed. Next action: capture each tab at supported sizes and run guided capture with controlled time and camera fixtures.
- J PENDING: full-game repeated replay benchmark with real classifiers and completed trials has not been implemented. Next action: instrument the actual loop after startup, replay identical stabilized detections for three enabled and disabled runs, and record frame-time percentiles and worker backlog.
- Release remains not ready. Physical webcam verification requires a human to independently label observed gestures.
- Full regression after application-level isolation test and layout adjustment: 54 tests passed in 21.789 seconds.

## Physical-test regression response

- Found concrete label mismatch: confirmation overlay listed a different order from `GESTURE_CLASSES`. Corrected the visible 1–6 mapping. Guided capture also requires the requested hand, three seconds, stable landmarks and an independent keyboard label; an unconfirmed trial blocked further captures. The physical report alone cannot identify which condition caused the zero trials.
- Added visible hand/stability, inference and confirmation states, verified trial count, an unconfirmed-trial timeout, and console transition logs. Pending labels are not inferred from predictions.
- Restored dark bordered report cards and an in-memory live confusion-matrix grid, removed the report webcam preview and formatted tracking latency and coverage. This is not a full restoration of the original graphical dashboard; screenshots and physical gameplay verification remain pending.
- Full regression after changes: 54 tests passed in 17.438 seconds. Original upstream renderer and report view were inspected; legacy plots and static accuracy were not reintroduced.

## Physical evaluation repair and original dashboard restoration (2026-12-08)

Root cause of zero physical trials: guided capture required max single-landmark xyz shift <= 0.08 from a fixed anchor for 0.75 s, and any dropped frame reset it. Real MediaPipe output in the demo video's webcam inset has a median frame-to-frame shift of 0.095, giving 0 captures over 130 detected frames. Additional defects: only the prompted hand was accepted (F6 with the other hand recorded a "miss"), guided capture and F6 in the same frame raised an uncaught ValueError, expiry only ran while guided mode was on, and there was no skip key.

- Fixed in `src/live_evaluation.py` and `main.py`: new stability rule (README), other-hand fallback, F6 never crashes, expiry every frame, Backspace discard, and separate counters. Unlabeled predictions are never scored.
- Restored the original `renderer.py` report panels, model comparison table, Accuracy/F1/Recall chart, per-class table, Blues confusion matrix, runtime and pipeline cards, and the original HTML export layout. All values come from the current live session; charts are drawn in memory by `src/report_charts.py`. No legacy PNG/CSV results are loaded.
- Layout fixes after screenshot inspection: windowed mode is at least 960x540 (640x480 webcams clipped the whole UI), report typography scales with window size, table text is vertically centred, chart titles shortened, MACRO AVG/accuracy overlap removed, report title shortened, in-game panel compacted and moved below the HoloBoard toolbar.
- Evidence: real-footage replay produces 4 guided captures (was 0). An end-to-end `run_game` harness using real classifiers and recorded landmark sequences produced 8 guided and 5 manual captures, 1 expiry, 1 discard and 13 verified trials (13 JSONL lines); a new game reset the report to 0. A real-webcam 420-frame run detected a hand in 202 frames, auto-captured one trial and ran all three models, but it was not labeled (no human present).
- Regression: `python -m unittest discover -s tests`: 58 tests OK (4 new tests; the jitter test fails on the old rule).
- UNVERIFIED: a human performing and labeling gestures on the physical webcam (stages 6-8 on real hardware). See the diagnostic procedure in the hand-off notes.

## Non-intrusive evaluation (2026-12-08, later)

- Removed the STEP 1/STEP 2 overlay, gesture challenges and in-game 1-6 confirmation. During play, evaluation captures held steady poses silently. It never prompts or waits. The only in-game element is a small `EVAL REC | N captured` badge under the webcam preview.
- Captures queue in the session's in-memory review list. All three models run on the identical frozen observation in one shared background worker process. A worker thread caused a 100-140 ms stall on the frame after every capture because inference held Python's GIL; the gameplay p99 frame time dropped from 108 ms to 75 ms. Models also load once per launch instead of at every game start.
- Post-game review (`L` from hub/report): label from the captured skeleton or opt-in in-memory hand crop (`--review-images`/F8). Predictions are hidden. Only these labels (`ground_truth_source: evaluator`) are scored and persisted. Starting or restarting a game resets everything.
- Workflow verification (real `run_game`, real models, replayed real landmark sequences, non-compliant player): HoloEscape 6, HoloSoccer 7, HoloBoard 7 background captures with no input and no blocking. Labeling after the game gave 6 and 7 labeled observations, persisted line for line; a new game or restart gave an empty session. One remaining ~480 ms frame in HoloSoccer also occurs with evaluation off (pre-existing game event, not changed).
- Regression: 61 tests OK.
- UNVERIFIED on hardware in this pass: the webcam stopped returning frames (MSMF read error), so the background flow was not re-run on the physical camera.

## Automatic reference-based live testing (2026-12-08, methodology correction)

- Training: verified from the saved artifacts that KNN (`_fit_X`), the SVM (`shape_fit_`), RF (`_n_samples`) and the scalers (`n_samples_seen_`) were all fit on exactly 7,457 cleaned rows (6 recorded IDs; Left 4,682 / Right 2,775). They were not retrained. Grouped CV over recorded IDs stays as the selection evidence; the physical-session mapping is still undocumented and was not invented.
- New `src/reference_evaluator.py`: an independent nearest-prototype template matcher with distance and ambiguity rejection. Leave-one-recorded-session-out validation (templates built on training folds only) gave 7,457 held-out observations: 5,244 accepted, 2,213 rejected, coverage 0.703, accuracy on accepted 0.965, macro F1 0.965. Per held-out recording, accepted accuracy ranged from 0.935 to 0.989. Final templates are built on all 7,457 rows. One design choice (orientation kept) was compared on the same validation and is disclosed.
- Removed from the workflow: F5, F6, F7, F8, `L`, the post-game review screen, number-key labeling, `--review-images` and in-memory hand images. Every game start creates a new session that samples gesture events, labels them with the reference (or rejects them), classifies them with all three models in the worker process, and scores them automatically.
- Metrics: macro averages now cover only gestures that occur in the session; previously, absent gestures contributed a 0, which turned 2/2 correct into a macro F1 of 0.167. Per-class precision is N/A when a gesture was never predicted. The confusion matrix holds raw integer counts with rows = reference and an abstain column.
- Report: same layout, charts and colours, with relabelled text only ("Reference-Scored", "Agreement with reference", "Reference label (template)", new counters, estimated-label note). The HTML export has the same note.
- Verification (REPLAY, not physical): real `run_game`, worker-process models and reference templates, with recorded landmark sequences replayed and only navigation keys pressed. Report before play: all N/A. HoloEscape: 9 events, 8 accepted, 8 scored. HoloSoccer: 10 events, 9 scored. HoloBoard: 10 events, 8 scored. Each new game or restart reset the session (0 scored). Screenshots are in `results/visual_verification/automatic_testing/`. These replays reuse training recordings, so their 100% agreement is in-sample and says nothing about real accuracy.
- Real footage (not in the dataset): the webcam inset of `demo_video.mp4` through real MediaPipe gave 572 hand frames, 10 gesture events, 2 accepted, 8 rejected (7 too far, 1 ambiguous) and 2 scored. The inset is 192x108 upscaled 4x, so the rejections mostly reflect low image quality; this is too few events for any accuracy claim.
- Tests: 67 passed (`python -m unittest discover -s tests -p "test_*.py"`), including new reference-evaluator tests (invariances, held-out recording built from training folds only, rejection, independence from the classifiers) and keyless lifecycle tests.
- UNVERIFIED: physical webcam play in this pass. The webcam previously failed with an MSMF read error.

## Cumulative live evaluation (2026-12-08, later)

- Evaluation is no longer reset per game. `src/live_evaluation.py` adds `load_history`, `compute_metrics`, `compatibility_signature` and `cumulative_report`. Each `LiveEvaluation` loads all saved compatible observations as `history` and computes metrics over history plus the current session. New rows carry a `compat` signature (model-file hash, reference-template hash, preprocessing and method versions). The report (pygame and HTML) receives `cumulative_report(live)` even without a running game. Results are cached until the set of observations changes: first load 67 ms, cached 2 ms.
- Report changes are text labels only: "cumulative" in the chart and matrix titles, the per-class heading, the overview lines, "Scored (this session / cumulative)", and the HTML headings. Layout, charts, colours and the confusion-matrix design are unchanged.
- Existing real gameplay data: `dataset/live` holds 72 compatible reference-scored observations from 10 real sessions recorded 16:00–17:59 (escape 51, soccer 14, board 7). Cumulative agreement with the reference: KNN 0.903, SVM 0.931, RF 0.722. RF abstained on 13 events with confidence below 0.50, mostly fist. Support: fist 38, pinch 16, open_palm 7, pointing 6, thumbs_up 5, two_fingers 0 (never performed). 16 older `player`/`evaluator` rows from previous methods are excluded.
- Verification (REPLAY, separate folder `results/visual_verification/cumulative_testing/`, three app launches): before any play, empty. After HoloEscape, 10. Relaunch before play, 10 (history). After HoloSoccer, 20. After HoloBoard plus R restart, 31. A relaunch straight into the report showed 31, and repeated reopening gave 31 with no duplicates. On disk, 31 rows = 31 unique loaded = 31 scored. Confusion-matrix totals were 31 for every model. Replay rows are training recordings, so agreement is in-sample.
- Tests: 72 passed, including new tests for history loading, recomputation from combined rows (not averaging), retained per-class results across games, de-duplication and incompatible/corrupted rows, append-only persistence, and keyless lifecycle across relaunch.

## two_fingers investigation and reference coverage fix (2026-12-08, evening)

Symptom: 80+ cumulative scored observations with zero two_fingers support for all three classifiers, and a session with 11 sampled events of which 1 was accepted and 10 were rejected.

Audit, stage by stage:
- **Training data:** two_fingers has 962 cleaned samples in 7 recording groups (s1 and s2 × 3 participants, plus s5), with both hands (Left 746, Right 216). No coverage defect.
- **Class-label mapping:** `GESTURE_CLASSES` order is used by the classifiers, the reference, metrics and the report. Labels are strings throughout, so there is no index mismatch.
- **Left/right normalization:** the camera mirrors the frame in both data collection and gameplay. MediaPipe handedness follows the geometry, and the reference mirrors Left onto Right. Held-out per-hand results are below. No defect.
- **Gesture sampling:** events were captured (11 in the reported session), so segmentation is not where two_fingers is lost. No per-gesture logic exists in segmentation.
- **Cumulative storage:** rows are stored and aggregated by string label, and the per-class support of zero was a true count, not an aggregation error.
- **Where two_fingers was lost: the reference "too far" rule.** Per-gesture distance limits were the 97th percentile of the training samples' distances to their own k-means prototypes. Gestures that were recorded very uniformly got very tight limits: two_fingers 0.67 and open_palm 0.83, against fist 2.09, pointing 1.92, thumbs_up 2.55 and pinch 1.55. Correct live gestures sit at 0.45–1.8 (median about 1.0; finger-curl angles confirm the poses). A real two_fingers pose was therefore rejected as `too_far` before any classifier ran, and so never scored.
- **Evidence from your own data:** 6 human-labeled open-palm live observations (older `evaluator` rows) were rejected 4/6 as too far, with a clearly correct nearest gesture (ratio 0.41–0.51). Live pipeline check with the old templates and live-like poses: two_fingers 2/10 accepted (8 too far) and open_palm 2/10, which reproduces the symptom.
- **Confusion with pointing and open_palm:** the ratio margin (0.80) handles this. On held-out recordings (new limit), 952 of 959 accepted two_fingers samples are labeled two_fingers; 6 are labeled pointing and 1 open_palm. The two_fingers label has precision 0.998 (1 pointing and 1 open_palm sample were labeled two_fingers).
- **Rejected events left no trace:** only counters were kept. Added a diagnostic log `dataset/live/diagnostics/<session>.jsonl` with one record per sampled event: decision, reason, nearest gesture, distance, ratio, distance to every gesture, the game's live prediction and normalized landmarks. It is never scored.

Fix (`src/reference_evaluator.py`): templates (prototypes) are unchanged. The distance limit is now one out-of-distribution limit shared by all gestures. It is the 97th percentile of distances from each recording group to prototypes built without that group (inner leave-one-group-out over 12 session × participant groups). Gesture identity and ambiguity are still decided by nearest prototype and ratio ≤ 0.80. Rule selection on nested grouped validation (outer: 12 held-out groups; limits fit on the training groups only):

| Limit rule | Recorded: coverage / accuracy on accepted | Live-like perturbed: coverage / accuracy | two_fingers coverage (perturbed) |
|---|---|---|---|
| Per-gesture, training samples (old) | 0.743 / 0.968 | 0.482 / 0.947 | 0.20 |
| Per-gesture, held-out groups | 0.816 / 0.967 | 0.661 / 0.947 | 0.51 |
| **Shared, held-out groups (adopted)** | 0.815 / 0.966 | 0.713 / 0.950 | 0.92 (precision 0.998) |

The perturbation applies ±20° in-plane rotation, 4% landmark jitter and 0.6–1.4 depth scaling to held-out recordings only. Rotation-normalized features were also re-checked: lower accuracy (0.945), so they were not adopted.

### Final verification (2026-12-08, 20:00)

Final templates: `models/reference_templates.npz`, version `9b21296099e6e42c`; prototypes unchanged from the original build; one shared distance limit 3.122; ratio margin 0.80. The version hash now rounds to 9 decimals, because two identical rebuilds had differed by ~1e-15 (k-means threading noise) and got different versions. The classifier files (`knn/svm/random_forest_model.joblib`, 2026-12-07) were not modified.

**Held-out recordings** (12 groups; limits fit on training groups only). Old = original per-gesture in-sample limits; New = shared held-out limit.

| | Recorded: accepted / accuracy | Perturbed: accepted / accuracy | two_fingers accepted (perturbed, L / R) |
|---|---|---|---|
| Old | 74.3% / 96.8% | 48.2% / 94.7% | 18% / 27% |
| New | 81.5% / 96.6% | 71.3% / 95.0% | 93% / 89% |

Wrong reference labels: recorded 176 → 204 (+28 for +534 accepted); perturbed 192 → 267 (+75 for +1,725 accepted; the rate on accepted fell from 5.3% to 5.0%). Largest per-label precision drop: pinch under perturbation, 0.920 → 0.884. two_fingers precision is 0.998.

**Actual live pipeline** (`LiveEvaluation` event segmentation → reference → worker-process KNN/SVM/RF → JSONL → cumulative report). The input was 240 events: 20 per gesture × hand, recorded poses with live-like perturbation, held about 1.2 s at 15 fps with per-frame jitter. Both runs used the same poses.

| Gesture | Old: accepted / correct | New: accepted / correct |
|---|---|---|
| open_palm | 11/40, 11/11 | 36/40, 36/36 |
| fist | 28/40, 27/28 | 28/40, 27/28 |
| pointing | 25/40, 25/25 | 26/40, 26/26 |
| thumbs_up | 30/40, 27/30 | 31/40, 28/31 |
| pinch | 26/40, 26/26 | 27/40, 27/27 |
| two_fingers | 12/40, 12/12 | 38/40, 38/38 |
| **Total** | 132/240 (55%), 128/132 correct (97.0%) | 186/240 (77.5%), 182/186 correct (97.8%) |

Rejections: old 68 too far and 40 ambiguous; new 1 too far and 53 ambiguous. The 4 wrong reference labels are the same 4 events in both runs, so the new limit added no wrong labels here. All three classifiers scored exactly the same 186 accepted observations. KNN agreed with the reference on 0.978, SVM 0.973, RF 0.973. These poses come from training recordings, so the classifier agreement is in-sample.

**Real footage** (demo-video webcam inset through real MediaPipe; not in the dataset): 10 events. Old: 2 accepted (both correct). New: 4 accepted (all pointing, all correct), 5 too far and 1 ambiguous. The remaining too-far events lie at distances 3.7–8.4, beyond the new limit; this 192x108 inset upscaled 4x gives distorted landmarks.

**Cumulative history:** all 86 saved `reference_template` rows (16 sessions) are kept. They were scored under the old reference and are re-verified: the new reference accepts every one of them with the same label. The 15 rows from earlier methods (`player`, `evaluator`) stay excluded. A new six-gesture session run on a copy of this history gave a cumulative 131 rows (86 + 45), with two_fingers support 8 for all three classifiers and confusion-matrix totals of 131. History two_fingers support remains 0: earlier two_fingers attempts were rejected and never stored, so they cannot be recovered without fabrication. New sessions now record them.

**Runtime & Pipeline tab:** rendered at 960x540 and 1920x1080 with the same two boxes, headings, fonts and colours. Left box: FPS, hand detection coverage, KNN/SVM/RF inference latency, and this session's testing samples with acceptance and rejection rates. Right box: logged reference acceptance, rejection reasons, 6/6 gesture coverage, and per-gesture scored counts with nearest-template rejections. All text fits.

**Tests:** 76 passed. `test_all_six_gestures_and_both_hands_on_a_held_out_recording` uses a coverage floor of 0.35 per gesture × hand: right-hand pointing on the held-out s1 recording is 0.41, rejected mostly as ambiguous, with accuracy on accepted 0.91.

Note: a game process started at 19:12, before the rebuild, was still running with the old templates loaded. Its 2 new rows were stored under the old reference version and are re-verified and kept. Restart the game to use the new templates and to write diagnostics logs.

## Evaluation dashboard refinement (2026-12-08, night)

Presentation only; evaluation methodology, reference evaluator, metrics, history and models unchanged.
- **Best Performing Model:** `best_performing_model()` in `src/report_view.py`. It picks the highest cumulative reference-based accuracy, then macro F1, then lower latency, and returns None (shown as N/A) with no scored data. It is recomputed on every draw. The best row is highlighted in the table and in the HTML export. `best_model.joblib` and gameplay are unaffected.
- **Overview:** shows Best Performing Model, Training Samples (7,457), Live Testing Samples, Gameplay Sessions and Gesture Coverage, then the existing table, a "Reference-based evaluation" caption, and the chart titled "Overall Model Performance". Removed from the Overview: model path, session IDs, accepted/rejected detail, saved-vs-current breakdown, explanatory paragraph.
- **Runtime & Pipeline tab removed:** its button, hitbox, `3` key in the report, and drawing method are gone. Runtime measurements, diagnostics logging and latency calculation are unchanged. Two tabs plus Export HTML and Back are widened across the bar; the footer reads "1/2 = tabs".
- **Verified:** rendered at 960x540, 1280x720 and 1920x1080, with real history (107 rows, SVM best at 91.59%) and with no data (N/A), with no overlap or clipping. Per-Class tab unchanged. Tests: 78 passed (new: ranking rules and ties, two tabs only, non-overlapping buttons).
