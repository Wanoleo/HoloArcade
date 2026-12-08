# HoloArcade — Webcam-Based Gesture-Controlled Game Suite

HoloArcade is a desktop game suite controlled through real-time hand gestures. It combines webcam input, MediaPipe hand-landmark detection, a trained scikit-learn gesture classifier, and Pygame-rendered interactive experiences.

The application includes three interactive experiences—**HoloEscape**, **HoloSoccer**, and **HoloBoard**—plus an in-app **ML Evaluation Report**. Keyboard controls are available for several actions.

> **Scope:** This is a webcam-based computer-vision game, not headset-based augmented reality or spatial tracking. A functioning webcam is required for the current application loop.

## Experiences

| Mode | Description | Main implementation |
| --- | --- | --- |
| **HoloEscape** | First-person sci-fi escape experience with puzzles, exploration, and narration | `src/game_logic.py`, `src/raycaster.py`, `src/renderer.py`, `src/narrator.py` |
| **HoloSoccer** | Gesture-controlled football experience | `src/soccer_game.py`, `src/renderer.py` |
| **HoloBoard** | Air-drawing canvas, virtual keyboard, and text-to-speech action | `src/board_game.py`, `src/renderer.py` |
| **ML Report** | Interactive view of model evaluation and per-class results; supports HTML export | `src/report_view.py` |

## How It Works

```text
Webcam frame
    ↓
OpenCV frame capture
    ↓
MediaPipe hand detection (21 landmarks per detected hand)
    ↓
Geometric feature normalization
    ↓
scikit-learn gesture classification
    ↓
Prediction smoothing and gesture triggers
    ↓
Pygame game state, interaction, and rendering
```

The six trained gesture classes are `open_palm`, `fist`, `pointing`, `thumbs_up`, `pinch`, and `two_fingers`. Their effects depend on the active mode. The implementation supports predictions for two hands.

## Technology

- **Language:** Python
- **Camera and image handling:** OpenCV
- **Hand tracking:** MediaPipe Hand Landmarker
- **Machine learning:** scikit-learn (KNN, SVM, Random Forest), NumPy, pandas, joblib
- **Game display and input:** Pygame (`pygame-ce` package)
- **Evaluation plots:** Matplotlib
- **Local assets:** CSV datasets, saved `.joblib` models, PNG images, JSON evaluation files

This is a **local desktop application**. It does not require a web frontend, backend server, cloud API, or database to run the committed game code.

## Getting Started (Windows PowerShell)

**Requirements:** Windows computer, working webcam, Git, and a Python installation compatible with the pinned dependencies. The repository's `requirements.txt` documents a Windows/Python 3.14.8 environment; other Python versions have not been verified here.

```powershell
git clone https://github.com/Wanoleo/HoloArcade.git
cd HoloArcade
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

If you already downloaded the source, open a terminal in its root folder and skip the `git clone` and `cd` steps. Windows may request webcam permission for the program.

The repository also provides `run_holoarcade.bat` as a Windows launcher.

### Launch a specific screen

```powershell
.\.venv\Scripts\python.exe main.py --game hub
.\.venv\Scripts\python.exe main.py --game escape
.\.venv\Scripts\python.exe main.py --game soccer
.\.venv\Scripts\python.exe main.py --game board
.\.venv\Scripts\python.exe main.py --game report
```

Optional arguments:

```powershell
.\.venv\Scripts\python.exe main.py --camera 1
.\.venv\Scripts\python.exe main.py --model models\svm_model.joblib
.\.venv\Scripts\python.exe main.py --fullscreen
```

### Keyboard navigation

| Key | Function |
| --- | --- |
| `1`, `2`, `3` | Select Escape, Soccer, or Board from the hub |
| `4` or `E` | Open the ML Report from the hub |
| `M` | Return to the main hub |
| `R` | Restart the active game or refresh the report |
| `F11` | Toggle fullscreen |
| `Q` or `Esc` | Exit application |

Within HoloEscape, `W/A/S/D` move, arrow keys turn, and `Space` or `F` interact. Within HoloSoccer, `W/A/S/D` or arrow keys move, `Space` shoots, and `E` passes. Some keys have different meanings depending on the screen.

## Machine Learning Pipeline

1. **Collect:** Capture labeled hand-landmark samples with session and participant identifiers in `dataset/raw/`.
2. **Preprocess:** Normalize geometric landmark features and split the processed samples by session to reduce leakage across nearby frames.
3. **Train:** Compare KNN, RBF SVM, and Random Forest classifiers.
4. **Evaluate:** Generate model comparisons, classification reports, confusion matrices, and runtime benchmarks.
5. **Infer:** Load a saved classifier and convert smoothed live predictions into in-game interactions.

The saved model artifacts, dataset files, and evaluation outputs are already included in this repository; retraining is not required for a normal first launch.

### Committed evaluation results

The following values are taken from [`results/metrics/model_comparison.csv`](results/metrics/model_comparison.csv):

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| KNN | 92.02% | 92.11% | 91.84% | 91.70% |
| SVM | 92.89% | 93.28% | 92.95% | 92.86% |
| **Random Forest** | **94.09%** | **94.36%** | **94.22%** | **94.10%** |

Random Forest is the selected model according to [`models/model_metadata.json`](models/model_metadata.json). These are recorded evaluation results, not a guarantee of accuracy for every user, camera, lighting condition, or background. For the evaluation details, see [`results/metrics/`](results/metrics/) and [`results/plots/`](results/plots/).

### Reproduce the ML workflow

```powershell
.\.venv\Scripts\python.exe -m src.collect_data --participant user1 --session s1
.\.venv\Scripts\python.exe -m src.train_models
.\.venv\Scripts\python.exe -m src.evaluate_models
.\.venv\Scripts\python.exe -m src.benchmark --frames 60
```

**Note:** Retraining can replace the committed model artifacts and evaluation outputs. Use a separate working branch or back them up if you want to preserve the supplied baseline.

## Repository Structure

```text
HoloArcade/
├── main.py                    # Application entry point and game hub
├── run_holoarcade.bat         # Windows launcher
├── requirements.txt          # Python dependencies
├── dataset/
│   ├── raw/                  # Gesture sessions s1–s6
│   └── processed/            # Train/test CSVs
├── models/                   # Gesture classifier artifacts and MediaPipe model
├── assets/images/            # Game background images
├── results/
│   ├── metrics/              # Evaluation and benchmark data
│   └── plots/                # Confusion matrices and comparison plot
├── src/
│   ├── camera.py             # Webcam capture
│   ├── hand_detection.py     # Hand landmark tracking
│   ├── preprocessing.py      # Feature preparation
│   ├── collect_data.py       # Gesture data collector
│   ├── train_models.py       # Model training
│   ├── evaluate_models.py    # Evaluation
│   ├── gesture_recognition.py # Real-time gesture inference
│   ├── game_logic.py         # Escape-room state and interactions
│   ├── raycaster.py          # First-person scene rendering logic
│   ├── soccer_game.py        # Soccer state and controls
│   ├── board_game.py         # Air drawing and virtual keyboard
│   ├── report_view.py        # Evaluation report screen and export
│   ├── renderer.py           # Pygame visual rendering
│   ├── narrator.py           # Speech/narration
│   ├── benchmark.py          # Performance measurement
│   └── config.py             # Shared paths and gesture definitions
└── tests/                    # Automated test modules M1–M10
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

This command runs the committed test suite. It does not replace an actual end-to-end test with a working webcam on the target machine.
## 🎮 Project Demo

Watch the HoloArcade demonstration:

[📥 Download HoloArcade Demo Video](https://github.com/Wanoleo/HoloArcade/raw/refs/heads/main/demo_video.mp4)

## Limitations and Responsible Use

- Gesture recognition performance depends on lighting, hand visibility, camera quality, and user movement.
- Some interactions also support keyboard input; the experience is not guaranteed to be fully hands-free.
- The included dataset contains gesture-landmark observations. Confirm participant consent and permissions before redistributing collected data or derivative datasets.
- No generalization claim is made beyond the committed evaluation setup.

## 👥 Contributors and License

### Project Contributors

**HoloArcade: A Webcam-Based Gesture-Controlled Game Suite** was developed as a university Machine Learning semester project at **Dawood University of Engineering & Technology (DUET), Karachi, Pakistan**.

**Team Members:**

- **Wania Arif** — [GitHub](https://github.com/Wanoleo)
- **Abdullah Shayan** — [GitHub](https://github.com/abdullahshono2006-ship-it)
- **Areeba Azam** — [GitHub](https://github.com/areebaazam1675-glitch)
- **Ibad Iftikhar** — [GitHub](https://github.com/VenomFather)

### 📜 License

This project was developed for academic and educational purposes.

**Copyright © 2026 HoloArcade Contributors.**

No open-source license has been assigned to this repository. All rights are reserved by the respective copyright holders. Public access to the repository does not automatically grant permission to copy, modify, or redistribute its contents.

For reuse, collaboration, or licensing inquiries, please contact the project contributors.


## Training and live evaluation

Run `python -m src.train_models` to clean recorded CSVs, compare the three models using leave-one-recorded-session-out cross-validation, and retrain each model on all cleaned recordings. Scaling is fitted within each training fold. Live data in `dataset/live` is never read by training. The supplied six recorded IDs have not been verified as three physical sessions: results and model selection are provisional and related recordings may leak between folds. When independently verified, place a JSON object mapping every recorded session ID to one of exactly three physical group names in `dataset/raw/physical_session_mapping.json`, then retrain. Never infer this mapping from filenames.

The saved KNN, SVM and Random Forest were each fit on all 7,457 cleaned observations (verified from the artifacts: 7,457 fitted rows each). They are not retrained during gameplay.

**Automatic live testing.** Starting or restarting HoloEscape, HoloSoccer or HoloBoard starts a new test session (a new file of observations). Evaluation results are **cumulative**: they are not reset by switching games, restarting, or closing and reopening the app (see *Cumulative evaluation* below). Nothing is asked of the player, and there are no evaluation keys. Each distinct hand pose held steady for 0.6 s is one *gesture event* (mean 2-D landmark shift of the wrist-centred, scale-normalized pose at most 0.10 from a smoothed reference; dropouts under 0.35 s tolerated). It is sampled once, and repeated frames of the same held pose are never counted again. For each event:

1. The **template reference evaluator** (`src/reference_evaluator.py`) assigns an *estimated* reference label, or rejects the event as too dissimilar or ambiguous. Rejected events are counted but never scored. Every sampled event, accepted or rejected, is also written to `dataset/live/diagnostics/<session>.jsonl` with the rejection reason, the nearest gesture template, the distances to every gesture and the normalized landmarks, so that rejected attempts can be traced afterwards. Diagnostics are never scored.
2. KNN, SVM and Random Forest classify the identical frozen observation in one background worker process. The deployed classifier keeps controlling the game, and reference matching costs about 1 ms on the game thread.
3. The predictions are compared with the reference label, accumulated, and appended to `dataset/live/<session>.jsonl` (`ground_truth_source: reference_template`).

The only in-game element is a small `AUTO TEST | N scored` badge under the webcam preview.

**Reference evaluator.** It is independent of the three classifiers and never sees their outputs.
- **Representation:** landmarks are wrist-centred, with the left hand mirrored onto the right, palm-length scaled and depth down-weighted, plus finger joint-curl angles. In-plane orientation is kept because thumbs-up is defined partly by orientation.
- **Matching:** each gesture has 10 k-means prototypes built from both hands. An event is labeled only if its nearest prototype lies within the distance limit and is clearly nearer than any other gesture's (distance ratio ≤ 0.80). Otherwise it is rejected.
- **Distance limit:** one out-of-distribution limit shared by all gestures. It is the 97th percentile of the distances from recordings to prototypes built *without* that recording (leave-one-recording-group-out over 12 session × participant groups). Which gesture it is, and whether that is clear, is decided by the nearest prototype and the ratio margin. The original per-gesture limits came from the training samples themselves. They measured how uniformly a gesture happened to be recorded rather than how far a valid new instance may lie, and gave two_fingers 0.67 and open_palm 0.83 against 1.5–2.5 for the others. Correct live gestures typically sit at 0.7–1.4, so live two_fingers was rejected as "too far" and never scored. See *two_fingers investigation* in PROGRESS.md.
- **Build:** `python -m src.reference_evaluator` validates it with leave-one-recorded-session-out grouped validation, building the templates on the training folds only. It then builds the final templates on all 7,457 cleaned observations (`models/reference_templates.npz`) and writes `results/metrics/reference_evaluator_validation.json`.
- **Held-out result** (leave-one-recording-group-out, 12 groups, limits fit on training groups only): 81.5% of observations accepted; on accepted observations, 96.6% accuracy and 0.966 macro F1. two_fingers: 99.7% (Left) / 99.5% (Right) accepted, label precision 0.998. With live-like perturbation (±20° rotation, 4% jitter, depth scaling): 71.3% accepted, 95.0% accuracy. Under the original limits the same perturbed recordings gave 48.2% accepted and two_fingers only 18% / 27%. Right-hand pointing is weakest (58% accepted, mostly rejected as ambiguous with thumbs_up/pinch, which keeps accepted labels reliable).
- **Disclosure:** the choice to keep orientation was compared once on this same validation, so these figures may be slightly optimistic.

**Reference labels are estimated, not human-verified ground truth.** The report therefore shows *agreement with the automatic dataset reference*, not verified accuracy. Model confidence and agreement between models are never used as labels.

**Cumulative evaluation.** Every scored observation is appended to `dataset/live/<session>.jsonl`; existing files are never rewritten. On every game start, and whenever the report is opened without a running game, all saved observations are loaded again. The report's metrics are recomputed with scikit-learn from the combined reference labels and predictions, never by averaging per-session metrics.
- **Rows that are combined:** valid `reference_template` rows whose compatibility signature matches the current one: a content hash of the three classifier files, a content hash of the reference templates, the preprocessing version and the evaluation-method version.
- **Rows from an earlier reference version** (same models, preprocessing and method; also rows saved before signatures existed): the current reference is re-applied to the row's stored observation, and the row is kept only if it is accepted with the same label. Rows it would reject or label differently are excluded, never relabeled.
- **Rows that are skipped:** duplicate `trial_id`s, corrupted lines, rows from earlier methods (`player`/`evaluator` labels) and incompatible rows. Retraining the models therefore starts a new cumulative set automatically.
- **Separation from training:** live data is never read by training.
- **Per-gesture results:** a gesture keeps its cumulative support and metrics even when the current game does not use it. A gesture that has never been evaluated shows N/A with support 0; nothing is fabricated.
- **Confusion matrices:** cumulative integer counts per classifier, with heatmap intensity scaled to the largest count. Their total equals the cumulative number of scored observations.

The report shows the cumulative results.
Navigation has two tabs (`1` Overview, `2` Per-Class & CM), plus Export HTML and Back (`M` or fist).
- **Overview:** Best Performing Model, Training Samples, Live Testing Samples (cumulative scored), Gameplay Sessions and Gesture Coverage, then the comparison table and the "Overall Model Performance" chart: accuracy, macro precision/recall/F1 (macro over the gestures that occur), average inference latency.
  - **Best Performing Model** is recomputed from the cumulative live results every time the report is drawn: highest reference-based accuracy, then higher macro F1, then lower inference latency. Its row is highlighted. With no scored observations it shows N/A. This is presentation only: the gameplay classifier (`models/best_model.joblib`) is never replaced.
- **Per-class tab:** precision, recall, F1 and support for all 6 gestures (N/A where undefined), correct/incorrect counts, and a count-based confusion matrix per model. Rows are reference labels, columns are predictions plus an `abstain` column for confidence below 0.50, and the total equals the number of scored events.
- **Runtime measurements** (FPS, hand detection coverage, per-classifier inference latency, reference acceptance and rejection counts) are still recorded with every session and in the HTML export, but they are no longer a dashboard tab. Per-event reference decisions are in `dataset/live/diagnostics/`. Classifier details: 63 landmark features, wrist-centred and max-distance scaled, plus 15 geometric features. RF has 200 trees with max_depth 18, the SVM uses an RBF kernel with C 5.0, and KNN uses k 7 with distance weighting, each with StandardScaler. Gameplay smoothing is a 3-frame vote.

Metrics read N/A only if nothing compatible has ever been scored. All metrics use scikit-learn.

Offline validation can be exported separately with `python -m src.report_view`; it writes `results/offline_validation.html` and retains the provisional grouping warning.

For physical verification, play each game with both hands, then open the report and check that events were accepted, rejected and scored, and that the counts are consistent. Switch and restart games to check resets. Replay-driven runs (`results/visual_verification/automatic_testing/`) verify the pipeline, not real-world performance.
