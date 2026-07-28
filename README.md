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

The following screenshots demonstrate the complete workflow of the application.

---

## 🏠 Home Page

The landing page of the Flask web application.

![Home Page](docs/screenshots/home.png)

---

## 📤 Upload Image

Users can upload a traffic sign image for classification.

![Upload Image](docs/screenshots/upload.png)

---

## ✅ Prediction Result

The trained CNN predicts the uploaded traffic sign and displays the classification result.

![Prediction Result](docs/screenshots/result.png)

---

# 📈 Training Performance

## Training Accuracy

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
│
├── app.py
├── predict.py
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

Start the Flask server

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

Upload a traffic sign image and the trained model will predict the corresponding class.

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

Expected directory structure:

```text
DataSet/
├── Train/
├── Test/
└── Meta/
```

Place the dataset inside the `DataSet` directory before training the model.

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