# AURA — Autism Understanding & Risk Analyzer

AURA is a multi-modal AI system for **early ASD risk screening**. It combines three models:

| # | Model | Architecture | Input | Accuracy |
|---|-------|--------------|-------|----------|
| 1 | Behavioural | XGBoost + LightGBM + GradientBoosting (Stacking) | Questionnaire (Q-CHAT-10 / AQ-10) + age, gender, jaundice, family history | 94.71% |
| 2 | Eye image | EfficientNet-B4 + Transformer Encoder | Eye images | 97%+ |
| 3 | Eye tracking | BiLSTM + Transformer Encoder | Eye-tracking CSV sequences | 89.92% |
| — | Fusion | Weighted average (0.4 / 0.2 / 0.4) | Models 1, 2, 3 | — |

## 🏆 Achievements

**First Place, Healthcare Category — FCAI Damietta University AI Hackathon (ICIAAI 2026)**

Team Eagles (Project #533) — Faculty of Artificial Intelligence, Delta University for Science and Technology.

The hackathon was organised by the Faculty of Computers and Artificial Intelligence, Damietta
University, alongside the
[1st IEEE International Conference on Innovations and Applications of Artificial Intelligence (ICIAAI 2026)](https://iciaai.du.edu.eg/),
held in July 2026 in partnership with the IEEE Egypt Section, with student teams from universities
across Egypt competing in several tracks.

> ⚠️ **Medical disclaimer.** AURA is a research prototype and a decision-support tool. It is
> **not** a diagnostic device and must not replace assessment by a qualified clinician.

---

## Screenshots

![Welcome and sign-in](docs/screenshots/welcome.jpg)

| Age-appropriate questionnaire | Eye-tracking analysis |
|:---:|:---:|
| ![Questionnaire](docs/screenshots/questionnaire.jpg) | ![Eye-tracking analysis](docs/screenshots/eye_tracking.jpg) |
| **Parent dashboard** | **Assessment results** |
| ![Parent dashboard](docs/screenshots/dashboard.jpg) | ![Assessment results](docs/screenshots/results.jpg) |

---

## Project structure

```
AURA/
├── aura_core/              # shared code used by training AND the web app
│   ├── config.py           # all paths (relative to the project root) and constants
│   ├── models.py           # model architectures (defined once)
│   ├── preprocessing.py    # feature engineering, eye-tracking parsing, windowing
│   ├── inference.py        # loading trained models + prediction functions
│   └── fusion.py           # late fusion and risk levels
├── training/
│   ├── train_behavioral.py # Model 1
│   ├── train_image.py      # Model 2
│   └── train_eye_tracking.py # Model 3
├── web/
│   ├── app.py              # Flask application
│   ├── database.py         # SQLite storage
│   └── templates/
├── tests/                  # pytest suite
├── requirements.txt
├── requirements-dev.txt
└── SETUP.bat               # one-click setup on Windows
```

Not versioned (create them locally — see below): `data/`, `results/`, `videos/`.

---

## Setup

Python 3.10 or 3.11.

**Windows:** double-click `SETUP.bat`, or:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For an NVIDIA GPU, install the CUDA build of PyTorch first
(see [pytorch.org](https://pytorch.org/get-started/locally/)), then install the requirements.

---

## Data layout

Datasets and trained weights are **not** included in the repository. Place them like this
(or point `AURA_DATA_DIR`, `AURA_RESULTS_DIR` and `AURA_VIDEOS_DIR` elsewhere):

```
data/
├── behavioral/AURA_Data_B.csv            # columns A1..A10, age, gender, jaundice, family_history, Final_Class
├── eye_images/{Low,Mild,Medium,High}/    # eye images per severity class
└── eye_tracking/
    ├── csv/                              # eye-tracker exports (file names start with a digit)
    └── Metadata_Participants.csv         # ParticipantID, Class (ASD / TD)
videos/
├── social.mp4
└── nonsocial.mp4
```

---

## Training

Run from the project root:

```bash
python -m training.train_behavioral      # Model 1   (--trials N for Optuna)
python -m training.train_image           # Model 2   (--epochs, --patience, --batch-size)
python -m training.train_eye_tracking    # Model 3   (--rebuild-cache to re-read the CSVs)
```

Each script writes its artifacts and a `model_info.json` with its metrics to
`results/<model>/`.

### Training protocol

- **Model 1:** the test set is held out *before* SMOTE and hyper-parameter tuning; SMOTE runs
  only inside training folds, so the test set contains real samples only.
- **Model 2:** stratified train / validation / test (70 / 15 / 15). The checkpoint and learning
  rate schedule are chosen on validation; the test set is used once.
- **Model 3:** split **by participant** (`StratifiedGroupKFold`), so windows from the same
  child never appear in more than one split. The scaler is fitted on the training split and saved
  (`scaler.pkl`) so inference uses exactly the same preprocessing.

---

## Run the web application

```bash
# Windows:  set AURA_SECRET_KEY=<a long random string>
export AURA_SECRET_KEY="<a long random string>"
python web/app.py
```

Open <http://127.0.0.1:5000>. Set `FLASK_DEBUG=1` for development only.
If a model's files are missing, its endpoint returns a clear error (HTTP 503) instead of a
made-up result.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

---

## Known limitations

- The web eye-tracking page estimates gaze from a **webcam** (MediaPipe Face Mesh), while Model 3
  is trained on **dedicated eye-tracker** recordings. The two signals differ (e.g. pupil size and
  gaze coordinates are approximations), so webcam-based predictions should be treated as
  experimental.
- Model 2 outputs a severity class; the fusion maps it to a score with a fixed heuristic
  (Low 10, Mild 40, Medium 70, High 100), not a calibrated probability.
- Fusion weights are fixed, not learned; when a test is skipped, the remaining weights are
  renormalised.

---

## Team

| Name | ID |
|------|----|
| Mohamed Mohamed Mostafa Agena | 4241349 |
| Mohamed Abdelkhaleq Abdelfattah | 4241907 |
| Menna Essam Rashash | 42411022 |
| Ola Asad Anwar | 4241332 |
| Mennatullah Mourad Awad Ali | 4241344 |
| Shimaa Mansour Elshahat | 4241580 |

**Supervisor:** Dr. Reham AbdElbaset AbdElwahab
