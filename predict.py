import numpy as np
from PIL import Image

from calibration import entropy, load_logits_model, log_probs, read_temperature
from labels import classes

IMG_SIZE = 32
MODEL_PATH = "models/traffic_sign_model.h5"

model = load_logits_model(MODEL_PATH)
temperature = read_temperature(MODEL_PATH)


def predict_traffic_sign(image_path):
    with Image.open(image_path) as image:
        return predict_rgb(image.convert("RGB"))


def predict_rgb(image):
    rgb = image.resize((IMG_SIZE, IMG_SIZE))
    batch = np.asarray(rgb, dtype=np.float32)[None] / 255.0

    logits = model.predict(batch, verbose=0)
    probabilities = np.exp(log_probs(logits, temperature or 1.0))[0]
    top = np.argsort(-probabilities, kind="stable")[:3]
    class_id = int(top[0])
    uncertainty = float(entropy(probabilities))
    return {
        "class_id": class_id,
        "class_name": classes[class_id],
        "confidence": round(float(probabilities[class_id]) * 100, 2),
        "calibrated": temperature is not None,
        "entropy_nats": round(uncertainty, 4),
        "normalized_entropy": round(uncertainty / float(np.log(len(classes))), 4),
        "top_three": [
            {"class_name": classes[int(i)], "score": round(float(probabilities[i]) * 100, 2)}
            for i in top
        ],
    }
