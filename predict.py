import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# ==========================================
# Load Trained Model
# ==========================================
MODEL_PATH = "final_model.h5"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)


# ==========================================
# Class Labels (Replace with your dataset labels)
# ==========================================
CLASS_INDICES = {
    0: 'daisy',
    1: 'dandelion',
    2: 'rose',
    3: 'sunflower',
    4: 'tulip'
}

IMG_SIZE = (224, 224)


# ==========================================
# Prediction Function
# ==========================================
def predict_flower(image_path: str):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load and preprocess image
    img = image.load_img(image_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize

    # Run prediction
    probabilities = model.predict(img_array)[0]  # softmax vector
    class_index = np.argmax(probabilities)
    class_name = CLASS_INDICES[class_index]

    confidence = float(probabilities[class_index] * 100)

    # Print results
    print(f"\n🌸 Predicted Flower: {class_name}")
    print(f"🎯 Confidence: {confidence:.2f}%\n")

    return {
        "class": class_name,
        "confidence": confidence,
        "probabilities": probabilities.tolist()
    }


# ==========================================
# Run prediction (Standalone Execution)
# ==========================================
if __name__ == "__main__":
    TEST_IMAGE = "flower.jpg"  # Change to your test image
    predict_flower(TEST_IMAGE)
