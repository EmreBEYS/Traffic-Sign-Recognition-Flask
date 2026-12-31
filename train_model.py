import argparse
import math
import os

from augmentation import training_batches
from gtsrb_split import split_tracks, load_images
from tensorflow.keras.utils import set_random_seed, to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
import matplotlib.pyplot as plt

DATASET_PATH = "DataSet/WorkingDataSet"
IMG_SIZE = 32
NUM_CLASSES = 43

BATCH_SIZE = 64
SEED = 42
parser = argparse.ArgumentParser()
parser.add_argument("--no-augmentation", action="store_true", help="Train a baseline model")
args = parser.parse_args()
set_random_seed(SEED)

train_rows, val_rows = split_tracks(DATASET_PATH, NUM_CLASSES, seed=SEED)
print(f"Eğitim: {len(train_rows)} görüntü, doğrulama: {len(val_rows)} görüntü")
print("Ortak levha grubu: 0")

X_train, y_train = load_images(train_rows, IMG_SIZE)
X_val, y_val = load_images(val_rows, IMG_SIZE)

y_train = to_categorical(y_train, NUM_CLASSES)
y_val = to_categorical(y_val, NUM_CLASSES)

model = Sequential()

model.add(Conv2D(32, (5, 5), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)))
model.add(Conv2D(32, (5, 5), activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(NUM_CLASSES, activation='softmax'))

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

print("Model eğitimi başlıyor...")

augment = not args.no_augmentation
print("Veri artırma:", "açık" if augment else "kapalı")
history = model.fit(
    training_batches(X_train, y_train, BATCH_SIZE, seed=SEED, augment=augment),
    steps_per_epoch=math.ceil(len(X_train) / BATCH_SIZE),
    shuffle=False,  # The generator already shuffles each epoch.
    epochs=10,
    validation_data=(X_val, y_val)
)

os.makedirs("models", exist_ok=True)
suffix = "" if augment else "_baseline"
model_path = f"models/traffic_sign_model{suffix}.h5"
model.save(model_path)
print("Model kaydedildi:", model_path)

plt.figure()
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.title('Model Doğruluk Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig(f"accuracy_graph{suffix}.png")
plt.show()

plt.figure()
plt.plot(history.history['loss'], label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
plt.title('Model Kayıp Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(f"loss_graph{suffix}.png")
plt.show()