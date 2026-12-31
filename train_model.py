import argparse
import math
from pathlib import Path

from augmentation import training_batches
from calibration import calibrate
from gtsrb_split import split_for_calibration, load_images
from tensorflow.keras.utils import set_random_seed, to_categorical
from cnn import IMG_SIZE, NUM_CLASSES, build_model
from training_callbacks import build_callbacks, export_best
import matplotlib.pyplot as plt

DATASET_PATH = "DataSet/WorkingDataSet"

BATCH_SIZE = 64
SEED = 42
parser = argparse.ArgumentParser()
parser.add_argument("--no-augmentation", action="store_true", help="Train a baseline model")
parser.add_argument("--architecture", choices=("optimized", "legacy"), default="optimized")
parser.add_argument("--epochs", type=int, default=50, help="Maximum number of epochs")
args = parser.parse_args()
if args.epochs < 1:
    parser.error("--epochs must be positive")
set_random_seed(SEED)

train_rows, val_rows, calibration_rows = split_for_calibration(DATASET_PATH, NUM_CLASSES, seed=SEED)
print(f"Eğitim: {len(train_rows)} görüntü, doğrulama: {len(val_rows)} görüntü")
print("Ortak levha grubu: 0")

X_train, y_train = load_images(train_rows, IMG_SIZE)
X_val, y_val = load_images(val_rows, IMG_SIZE)

y_train = to_categorical(y_train, NUM_CLASSES)
y_val = to_categorical(y_val, NUM_CLASSES)

model = build_model(args.architecture)
print(f"Mimari: {args.architecture}, parametre sayısı: {model.count_params()}")

print("Model eğitimi başlıyor...")

augment = not args.no_augmentation
print("Veri artırma:", "açık" if augment else "kapalı")
suffix = "_legacy" if args.architecture == "legacy" else ""
if not augment:
    suffix += "_baseline"
model_path = Path(f"models/traffic_sign_model{suffix}.h5")
checkpoint = Path(f"models/best{suffix}.keras")
history_csv = Path(f"reports/training/history{suffix}.csv")

history = model.fit(
    training_batches(X_train, y_train, BATCH_SIZE, seed=SEED, augment=augment),
    steps_per_epoch=math.ceil(len(X_train) / BATCH_SIZE),
    shuffle=False,  # The generator already shuffles each epoch.
    epochs=args.epochs,
    callbacks=build_callbacks(checkpoint, history_csv),
    validation_data=(X_val, y_val)
)

losses = history.history["val_loss"]
best_epoch = losses.index(min(losses)) + 1
export_best(checkpoint, model_path)
calibrate(model_path, checkpoint, calibration_rows, NUM_CLASSES)
print(f"En iyi epoch: {best_epoch}/{len(losses)}, val_loss: {min(losses):.6f}")
print("Model kaydedildi:", model_path)
print("Eğitim geçmişi:", history_csv)

epochs = range(1, len(losses) + 1)
plt.figure()
plt.plot(epochs, history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(epochs, history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.title('Model Doğruluk Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.axvline(best_epoch, color="gray", linestyle="--", label="En düşük doğrulama kaybı")
plt.legend()
plt.savefig(f"accuracy_graph{suffix}.png")
plt.show()

plt.figure()
plt.plot(epochs, history.history['loss'], label='Eğitim Kaybı')
plt.plot(epochs, history.history['val_loss'], label='Doğrulama Kaybı')
plt.title('Model Kayıp Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.axvline(best_epoch, color="gray", linestyle="--", label="En düşük doğrulama kaybı")
plt.legend()
plt.savefig(f"loss_graph{suffix}.png")
plt.show()