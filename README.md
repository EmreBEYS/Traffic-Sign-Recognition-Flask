# 🚦 Traffic Sign Recognition with Deep Learning

> A deep learning-powered web application for traffic sign recognition built with **Python**, **TensorFlow/Keras**, and **Flask**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Flask](https://img.shields.io/badge/Flask-Web%20Application-black)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-green)
![License](https://img.shields.io/badge/License-MIT-brightgreen)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

# 📖 About

Traffic Sign Recognition is a deep learning project that classifies road traffic signs using a Convolutional Neural Network (CNN).

The project includes a complete machine learning pipeline—from dataset preparation and model training to prediction through a user-friendly Flask web application.

Users can upload an image of a traffic sign, and the trained model instantly predicts the corresponding traffic sign class.

This project demonstrates practical applications of computer vision, deep learning, and web deployment using modern Python technologies.

---

# ✨ Features

- 🚦 Traffic sign image classification
- 🧠 CNN-based deep learning model
- 🌐 Flask web interface
- 📤 Image upload support
- ⚡ Instant prediction
- 📊 Training accuracy visualization
- 📉 Training loss visualization
- 🏷️ Automatic label mapping
- 💾 Saved model support
- 🖥️ Cross-platform support

---

# 📷 Application Preview

The responsive Turkish interface includes drag and drop, local file previews, animated analysis feedback, top-three probability bars, confidence and normalized entropy gauges. The theme follows the browser preference until you switch it. Only the theme preference is stored locally.

The Performans tab reads the latest default reports on page load. Training and validation curves come from `reports/training/history.csv`. Accuracy, macro precision, recall and F1 come from `reports/validation/metrics.json` and `reports/test/metrics.json` when available. Run training and evaluation for the same model before comparing these files. Missing or invalid reports show setup instructions instead of sample values. Refresh after generating reports.

Styles and JavaScript are served from `ui/`. The old upload directory remains inaccessible through Flask.

---

## 🏠 Home Page

The landing page of the Flask web application.

![Home Page](docs/screenshots/home.png)

---

## 📤 Upload Image

Users can upload a traffic sign image for classification.

<img src="docs/screenshots/upload.png" width="320" alt="Dark mobile upload preview">

---

## ✅ Prediction Result

The trained CNN predicts the uploaded traffic sign and displays the classification result.

The results page embeds a PNG preview and shows the top three predictions and uncertainty.

---

# 📈 Training Performance

## Training Accuracy

These historical curves used a random image split and may include the same physical signs in both subsets. Regenerate them with the grouped split before reporting new results.

The graph below shows the training and validation accuracy throughout the learning process.

![Training Accuracy](accuracy_graph.png)

---

## Training Loss

The graph below illustrates the convergence of the neural network during training.

![Training Loss](loss_graph.png)

---

# 🛠 Technologies

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning |
| Flask | Web Framework |
| NumPy | Numerical Computing |
| OpenCV | Image Processing |
| Pillow | Image Handling |
| Matplotlib | Visualization |
| HTML5 | Front-End |
| CSS3 | Styling |

---

# 📂 Project Structure

```text
Traffic-Sign-Recognition-Flask/
│
├── DataSet/
├── docs/
│   └── screenshots/
│       ├── home.png
│       ├── upload.png
│       └── result.png
│
├── models/
├── static/
├── templates/
├── ui/
│
├── app.py
├── predict.py
├── augmentation.py
├── cnn.py
├── calibration.py
├── training_callbacks.py
├── gtsrb_split.py
├── evaluate.py
├── train_model.py
├── labels.py
├── requirements.txt
│
├── accuracy_graph.png
├── loss_graph.png
│
├── README.md
├── LICENSE
└── .gitignore
```

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/EmreBEYS/Traffic-Sign-Recognition-Flask.git
```

Enter the project directory

```bash
cd Traffic-Sign-Recognition-Flask
```

Create a virtual environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### macOS / Linux

```bash
source venv/bin/activate
```

Install all required dependencies

```bash
pip install -r requirements.txt
```

---

# ▶ Running the Application

Train the model first using the dataset instructions below, then start the Flask server

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

Upload one static PNG, JPEG (.jpg or .jpeg) or PPM image. The maximum file size is 5 MiB and the decoded image may contain up to 12 million pixels. The multipart request has an additional 64 KiB allowance for headers.

## Upload handling

- Flask accepts one file part. Pillow checks the actual format against the extension, verifies and decodes the image, applies EXIF orientation and converts it to RGB.
- The model and preview use the same oriented pixels. The preview is a metadata-free PNG up to 360 × 360 embedded directly in the response. PPM files require no browser plugin.
- The application handles uploads in memory without creating persistent files or using the client filename as a path. Results carry a no-store cache policy. Flask's static route is disabled.
- Files previously committed under `static/uploads/` are still part of the repository. Do not publish this directory via a reverse proxy. The ignore rule only affects new files.
- The form shows errors for invalid images (400), size or part limits (413), unsupported or mismatched formats (415), and unavailable inference (503). Internal exception details stay in server logs.
- Use `python app.py` for local development. For public deployment, use a production WSGI server with request and concurrency limits. Keep debug mode off.

Run the upload tests without a trained model:

```bash
python -m unittest discover -s tests -p test_uploads.py -v
```

---

# 🧠 Training the Model

Train the CNN model using

```bash
python train_model.py
```

After training, the model will automatically be stored inside

```text
models/
```

---

## Validation-based training

Run `python train_model.py` for up to 50 epochs. Set a positive limit with `--epochs`, for example `python train_model.py --epochs 20`. Each run starts from scratch. The grouped validation set controls all three callbacks. The independent test set stays separate.

| Callback | Decision at the end of an epoch |
|---|---|
| ModelCheckpoint | Save the full model whenever validation loss reaches a new minimum. |
| ReduceLROnPlateau | After 3 epochs without a lower validation loss, halve the learning rate for the next epoch, down to 0.000001. |
| EarlyStopping | Stop after 8 epochs without improvement and restore the best weights. |

A tie counts as no improvement. Missing or non-finite validation loss aborts the run. The best checkpoint is exported even when training ends at the epoch limit.

| Default output | Contents |
|---|---|
| `models/best.keras` | Best checkpoint with optimizer state. Can be evaluated with `python evaluate.py --model models/best.keras`. |
| `models/traffic_sign_model.h5` | Inference copy of that checkpoint for Flask and default evaluation. |
| `reports/training/history.csv` | Epoch (zero-based), training and validation loss and accuracy, and learning rate used that epoch. |
| `accuracy_graph.png`, `loss_graph.png` | Curves with the minimum validation loss epoch marked. Graphs and terminal output count from 1. |

Outputs are replaced on each run with the same options. The suffixes `_legacy`, `_baseline` and `_legacy_baseline` apply to the checkpoint, inference model, CSV and graphs. Copy any results you want to keep before repeating a run.

## Confidence calibration

Run `python train_model.py` again to reserve new calibration tracks. Earlier models may already have seen those images. The training script selects the best model using validation loss, then fits one positive temperature T on clean calibration images only. Neither the test set nor the early-stopping validation set is used to fit T.

The classifier exposes its logits z before softmax. The calibrated distribution is softmax(z / T). We minimize mean negative log likelihood by bisection in inverse temperature, with T bounded to [0.05, 20]. Scaling preserves class rankings. Better ECE on unseen data is not guaranteed.

Keep each model with its matching JSON file, for example:

- `models/traffic_sign_model.h5.calibration.json` for Flask
- `models/best.keras.calibration.json` for the best checkpoint

Each record contains T, the calibration sample count and a SHA-256 fingerprint of the model. Restart Flask after replacing files. Missing, invalid or mismatched metadata falls back to uncalibrated scores (T = 1). The results page labels the score and displays the top three predictions, Shannon entropy in nats and normalized entropy H / ln(43). A high score or low entropy does not establish that the image contains a known sign.

Use `python evaluate.py` for validation diagnostics. For an independent measurement use the labeled test command below. The calibration section of `metrics.json` contains raw and, when available, calibrated NLL, mean entropy and top-class ECE. ECE is the sample-weighted mean absolute difference between accuracy and mean confidence across 15 equal-width bins. Empty bins are omitted. ECE is a dataset statistic, not an individual prediction score.

## CNN architecture comparison

The default model accepts normalized 32 × 32 RGB images and predicts 43 classes. Each convolution uses a bias-free kernel followed by Batch Normalization and ReLU. Two pooled blocks (32 and 64 channels) feed a 96-channel convolution on the 4 × 4 grid. Global Average Pooling reduces this to 96 values before dropout and softmax. A kernel L2 penalty of 0.0001 applies to all five convolutions and the output layer.

| Architecture | Total parameters | Trainable | Non-trainable |
|---|---:|---:|---:|
| legacy | 356,939 | 356,939 | 0 |
| optimized | 143,915 | 143,339 | 576 |

The parameter count drops by 59.68%. Accuracy and latency require separate measurements. The optimized loss includes L2, so compare validation Macro F1 and per-class recall under identical augmentation settings.

```bash
python train_model.py --architecture legacy
python evaluate.py --model models/traffic_sign_model_legacy.h5 --output reports/legacy
python train_model.py --architecture optimized
python evaluate.py --output reports/optimized
```

Both runs use the same grouped split, seed, batch size and maximum epoch count. Early stopping can select different epochs. Legacy outputs add `_legacy` before the optional `_baseline` suffix. Default training replaces the model used by Flask. Existing saved models keep their original architecture until retrained.

## Training-only data augmentation

Training uses online augmentation by default. The grouped split is computed first. Each epoch shuffles the original training samples and draws new transforms, leaving about 20% unchanged. No augmented files are written to disk. Validation, independent testing and Flask inference continue to use clean images.

For transformed images, one bilinear affine operation combines rotation (±8°), translation (±5% per axis) and zoom (0.93–1.07). Brightness and contrast factors range from 0.85 to 1.15. Mild Gaussian blur (15% probability) and noise (20%, standard deviation 0.015) simulate image degradation. Values stay in [0, 1]. No flips are applied because directions and digits must remain meaningful.

To compare with a clean baseline, keep the dataset unchanged and run:

```bash
python train_model.py --no-augmentation
python evaluate.py --model models/traffic_sign_model_baseline.h5 --output reports/baseline
python train_model.py
python evaluate.py --output reports/augmented
```

The baseline uses the `_baseline` suffix for model and graph files. The default training run replaces the usual `models/traffic_sign_model.h5` and training graphs. Both runs use seed 42 and the same training order. Compare `validation/metrics.json` and class recall in `validation/classification_report.csv` under each output directory. Reserve the independent test set for final evaluation.

---

# 🔍 Prediction

Prediction can be performed either

- Through the Flask web interface
- Using the prediction script

```bash
python predict.py
```

---

# 📂 Dataset

The dataset is **not included** in this repository because of its large size.

Place only GTSRB **training** images under `DataSet/WorkingDataSet`. Keep the official test set separate. For example:

```text
DataSet/WorkingDataSet/
├── 00000/
│   ├── 00000_00000.ppm
│   ├── 00000_00001.ppm
│   └── 00001_00000.ppm
├── 00001/
...
└── 00042/
```

Use either padded or unpadded class folders (0 through 42). Preserve the original numeric `track_frame` or `class_track_frame` names. The split assumes these IDs identify real tracks. Restore the original names if files were renumbered. CSV annotations are ignored. Training with calibration requires at least three distinct tracks per class.

Run these checks from the project root before training:

```bash
python -m unittest discover -s tests -v
python gtsrb_split.py
python train_model.py
```

The split keeps the same 20% validation tracks per class (seed 42). It reserves one eighth of the remaining tracks for calibration, giving roughly 70% training, 20% validation and 10% calibration. Each split has at least one track per class. All frames of each (class, track) stay together. Image fractions may differ from 20%. The check reports image and track counts and stops if tracks overlap. It cannot detect the same sign copied under unrelated track IDs.

---

# 🤖 Trained Model

The trained model file is not included because of GitHub file size limitations.

Generate the model locally by running

```bash
python train_model.py
```

The generated model will be saved inside

```text
models/
```

---

# Model evaluation

After training, run `python evaluate.py` to evaluate the saved model on the same grouped validation tracks (seed 42). Keep the training files and split configuration unchanged. Use `--model` to select a different checkpoint and `--data` to override the training root.

For a final independent evaluation, supply a labeled test CSV. Keep test images out of training and model selection. Use one command matching your layout:

```bash
# Filename;ClassId with images under DataSet/Test
python evaluate.py --test-csv DataSet/GT-final_test.csv --test-root DataSet/Test

# Path,ClassId with paths such as Test/00000.png relative to DataSet
python evaluate.py --test-csv DataSet/Test.csv
```

Paths default to the CSV directory. Results are overwritten on each run under `reports/validation/` or `reports/test/`. Use `--output` to change the parent directory.

| File | Contents |
|---|---|
| reliability.png | Mean confidence versus observed accuracy for each populated bin |
| metrics.json | Sample count, accuracy, macro precision, macro recall, macro F1, missing class IDs and split |
| classification_report.csv | Precision, recall, F1 and true sample count for each class |
| confusion_matrix.csv | 43 × 43 counts, true classes in rows and predictions in columns |
| confusion_matrix.png | Counts shaded by row fraction. Blue marks correct predictions and orange marks errors. Blank cells are zero. |

Scores range from 0 to 1. Macro F1 averages the 43 individual F1 scores, weighting each class equally. Undefined ratios are zero. Check missing classes before comparing runs because absent classes also contribute zero to Macro F1.

---

# 🎯 Future Improvements

- YOLO-based traffic sign detection
- Transfer Learning support
- Webcam real-time recognition
- Video stream prediction
- REST API integration
- Docker support
- Mobile deployment
- Performance optimization

---

# 📜 License

This project is licensed under the **MIT License**.

See the **LICENSE** file for complete details.

---

# 👨‍💻 Developer

**Emre BEYS**

Computer Engineering Student

GitHub: **https://github.com/EmreBEYS**

---

## ⭐ Support

If you found this project useful, please consider giving it a **Star ⭐** on GitHub.

It helps support the project and encourages future development.