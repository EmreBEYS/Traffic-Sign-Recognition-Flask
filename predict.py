import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from labels import classes

IMG_SIZE = 32
MODEL_PATH = "models/traffic_sign_model.h5"

model = load_model(MODEL_PATH, compile=False)

def predict_traffic_sign(image_path):
    image = Image.open(image_path)
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image)

    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)
    class_id = int(np.argmax(prediction))
    confidence = float(np.max(prediction)) * 100

    return {
        "class_id": class_id,
        "class_name": classes[class_id],
        "confidence": round(confidence, 2)
    }