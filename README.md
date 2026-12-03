# SecureShop — Shoplifting Detection with Semi-Supervised Active Learning

SecureShop detects shoplifting in CCTV footage. A **CNN-LSTM** model classifies short clips as *Normal* or *Shoplifting*. It was trained with **semi-supervised learning (pseudo-labelling)** followed by **active learning (uncertainty sampling)** to make the most of a small labelled dataset. A **Streamlit** web app lets a user upload a video. The app annotates the video with predictions, keeps flagged clips for review and sends an email alert when shoplifting is detected.

---

## Repository layout

```
SecureShop/  (repository root)
├── SecureShop/          # Streamlit application
│   ├── main.py              # Entry point: sidebar navigation (Home / Upload / View)
│   ├── streamlit_ui.py      # Upload page: preprocess → predict → annotate → alert
│   ├── video_processor.py   # Frame sampling, sequence building, annotated-video export (ffmpeg)
│   ├── video_view.py        # Review page for saved detections
│   ├── model_loader.py      # Cached Keras model loader
│   ├── config.py            # Settings loaded from environment variables / .env
│   ├── .env.example         # Template for local settings and secrets
│   ├── email_sender.py      # SMTP alert with the annotated clip attached
│   ├── cctv.py              # "Live Camera" page: real-time webcam/CCTV detection
│   ├── detected_videos/     # Annotated clips where shoplifting was detected
│   ├── requirements.txt
│   └── *_log.txt            # CPU / memory / latency logs
├── Model/
│   ├── ssal_model.ipynb     # Training notebook (Google Colab)
│   └── ssal_model.py        # Script export of the notebook
├── modAL/                   # Vendored copy of the modAL active-learning library (MIT)
├── DOCS/                    # Thesis, research papers, presentation, study notes
└── .github/workflows/       # CodeQL security scan on push to main
```

---

## How it works

### 1. Preprocessing
- Sample about **1 frame per second** (skip `fps` frames each time).
- Resize to **128×128**, convert to **grayscale** and normalise to `[0, 1]`.
- Group the frames into non-overlapping **sequences of 10**, which gives a model input of shape `(10, 128, 128, 1)`. Each sequence covers about 10 seconds of video.
- During training, every second video also gets a horizontally flipped copy as augmentation.

### 2. Model (CNN-LSTM)
```
TimeDistributed(Conv2D 32, 3×3, ReLU) → TimeDistributed(MaxPool 2×2)
TimeDistributed(Conv2D 64, 3×3, ReLU) → TimeDistributed(MaxPool 2×2)
TimeDistributed(Flatten)
LSTM(64, return_sequences) → Dropout(0.2) → LSTM(32)
Dense(1, sigmoid, L2 0.01)
```
The model is trained with binary cross-entropy and Adam, and the learning rate is divided by 10 every 10 epochs. Seven architecture variants were compared, and this one (variant 7) gave the best balance across both classes.

### 3. Training pipeline (`Model/ssal_model.py`)
1. **Supervised warm-up:** the model trains on the labelled sequences.
2. **Semi-supervised step:** the model predicts on unlabelled sequences, keeps only confident predictions (p > 0.8 or p < 0.2) as pseudo-labels, and retrains on the labelled and pseudo-labelled data together.
3. **Active learning step:** in each of 10 iterations, modAL's `ActiveLearner` queries the 10 sequences whose predictions are closest to 0.5. Their true labels are revealed by a simulated annotator, they are added to the labelled set and removed from the pool, and the model is retrained.
4. **Evaluation:** confusion matrix, precision/recall/F1 per class, ROC/AUC.

### 4. Inference app
Upload an `.mp4` → sequences → `model.predict` → each frame gets a **Normal / Shoplifting** overlay (threshold **0.7**) → the video is re-encoded to H.264 with ffmpeg → if any sequence goes over the threshold, the clip is saved in `detected_videos/` and an email alert is sent → the result plays in the browser.

---

## Dataset
- **UCF-Crime** (shoplifting subset) plus publicly available **gas-station shoplifting** footage, for more variety in camera angles and store layouts.
- About 100 shoplifting and 107 normal videos. Half of each class is used as labelled data (split 60/20/20 into train/val/test) and the other half is treated as unlabelled.
- The data is **not** included in this repository. The training script expects it on Google Drive in this layout:
  ```
  Dataset/
  ├── Normal/*.mp4
  └── Shoplifting/*.mp4
  ```

## Results (test set, SSAL model)

| Metric | Normal | Shoplifting |
|---|---|---|
| Precision | 0.81 | 0.73 |
| Recall | 0.72 | 0.82 |
| F1-score | 0.76 | 0.77 |

**Test accuracy ≈ 77% · Validation accuracy ≈ 81% · AUC-ROC ≈ 0.82**

The documentation reports that semi-supervised learning raised AUC from 0.80 (supervised only) to 0.82, and that active learning raised validation accuracy from 80.6% to 83.1%. See `DOCS/Thesis.docx` and the papers in `DOCS/Papers/` for the full evaluation.

---

## Getting started

### Prerequisites
- Python **3.9** (TensorFlow 2.7 does not support newer versions)
- [**ffmpeg**](https://ffmpeg.org/download.html) on your `PATH` (used to re-encode the annotated video to H.264)
- The trained model file `ssal_model_x_5_1.h5`, which is not in the repo because of its size

### Install
```powershell
cd SecureShop
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Configure
All settings are in [`SecureShop/config.py`](SecureShop/config.py) and are read from environment variables or a `.env` file. Copy the template and fill it in:
```powershell
Copy-Item .env.example .env
```

| Variable | Purpose | Default |
|---|---|---|
| `SECURESHOP_MODEL_PATH` | Path to the trained `.h5` model | `models/ssal_model_x_5_1.h5` |
| `SECURESHOP_THRESHOLD` | Probability above which a clip is flagged | `0.7` |
| `SECURESHOP_SMTP_SENDER` / `SECURESHOP_SMTP_PASSWORD` | Sender account (for Gmail, use an [App Password](https://myaccount.google.com/apppasswords)) | — |
| `SECURESHOP_ALERT_RECIPIENT` | Who receives alerts | — |

`.env` is git-ignored. If email isn't configured, the app still saves detected clips and shows a warning instead of sending an alert.

### Run
```powershell
streamlit run main.py
```
Open the URL Streamlit prints, then choose **Upload Video** to analyse a clip, **View Videos** to review earlier detections, or **Live Camera** for real-time webcam detection. Live mode samples 1 frame per second and predicts on a sliding window of the last 10 samples. It can also run on its own with `streamlit run cctv.py`.

### Retraining
Open `Model/ssal_model.ipynb` in Google Colab, point `data_dir` at your dataset on Drive and run the cells in order. The notebook clones modAL from GitHub. A copy is also vendored in `modAL/`.

---

## Known limitations
- Videos shorter than about 10 seconds can't be analysed, and the final partial 10-second window of a video is marked "Not analysed".
- The reported results come from the original training run. The training script has since been fixed: the active-learning oracle now uses real labels instead of random ones, pseudo-labels keep only confident predictions, flip augmentation is applied to training data only, and the configured learning rate is used. Retraining is needed to get updated numbers.
- Grayscale 128×128 input and a small dataset limit accuracy. The model overfits: training accuracy reaches 100% while validation accuracy is about 81%.
- This is a research prototype. It should not be used to accuse or act against people without human review.

## Tech stack
TensorFlow/Keras · OpenCV · NumPy · scikit-learn · modAL · Streamlit · ffmpeg · smtplib · GitHub Actions (CodeQL)

## Documentation
- `DOCS/Thesis.docx`: full project report
- `DOCS/Papers/`: research paper drafts (*Semi-Supervised Active Learning-Based Shoplifting Detection Using CNN-LSTM*)
- `DOCS/Final Presentation.pptx`: presentation slides
- `DOCS/Tech_Study_Guide.md`, `DOCS/Interview_Prep.md`: technical notes and Q&A

## Acknowledgements
- [modAL](https://github.com/modAL-python/modAL) (MIT License), vendored under `modAL/`
- UCF-Crime dataset: Sultani et al., *Real-world Anomaly Detection in Surveillance Videos*, CVPR 2018
