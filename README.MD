# 🌸 FloraSight — AI-Powered Flower Recognition

A lightweight and powerful backend system for classifying flower species using a Convolutional Neural Network (CNN).
This project is built with **TensorFlow**, **OpenCV**, and **scikit-learn**, making it suitable for both research and production-level deployments.

---

## 🚀 Features

* CNN-based flower classification
* Image preprocessing with OpenCV
* Model training, evaluation, and prediction API
* Easy to extend with custom datasets
* GPU-supported training (TensorFlow-GPU)

---

## Environment Used

* Python 3.10
* MacOS M4

---

## 📦 Installation


---

## 2️⃣ Create and activate virtual environment

```bash
python3 -m venv ./
source bin/activate     # macOS / Linux
```

## OR

```bash
.\Scripts\activate      # Windows
```

---

## 3️⃣ Install required packages

Install all dependencies individually:

```bash
pip install tensorflow-macos
pip install tensorflow-metal
pip install numpy
pip install matplotlib
pip install opencv-python
pip install sklearn
pip install pandas
pip install imutils
```

## Or, 

After cloning the project and activating your virtual environment, install all required packages using:

```python
pip install -r requirements.txt
```
> **Note:**
>
> * If your system does not have a CUDA-compatible GPU, skip `tensorflow-gpu`.
> * For fast model training on GPU, install correct CUDA & cuDNN versions.

---

## 📁 Project Structure

```
flora_sight/
│── dataset/                 # Flower images (custom or public dataset)
│── models/                  # Saved trained models
│── src/
│   ├── train.py             # Model training script
│   ├── predict.py           # Single image prediction script
│   ├── preprocess.py        # Image preprocessing utilities
│   └── utils.py             # Helper methods
│── requirements.txt         # Optional package list
│── README.md
```

---

## 🧠 Training the Model

Run the training script:

```bash
python src/train.py
```

This will:

* load and preprocess images
* train a CNN model
* save the model inside `models/`

---

## 🔍 Running Predictions

```bash
python src/predict.py --image path/to/image.jpg
```

---

## 🛠 API Integration (Optional)

If you want to expose predictions via REST API (FastAPI or Flask):

* `POST /predict` → returns flower name + confidence
* Supports JSON + image upload

*(Add this section when your API is ready.)*

---

## 📜 License

This project is licensed under the **MIT License**.
You are free to use, modify, and distribute it.
