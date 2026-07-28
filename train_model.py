import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
import matplotlib.pyplot as plt

DATASET_PATH = "DataSet/WorkingDataSet"
IMG_SIZE = 32
NUM_CLASSES = 43

data = []
labels = []

print("Veri seti okunuyor...")
for class_id in range(NUM_CLASSES):
    class_folder_name = str(class_id).zfill(5)
    class_path = os.path.join(DATASET_PATH, class_folder_name)

    if not os.path.exists(class_path):
        print(f"Uyarı: Klasör bulunamadı: {class_path}")
        continue

    for img_name in os.listdir(class_path):
        try:
            img_path = os.path.join(class_path, img_name)

            image = Image.open(img_path)
            image = image.convert("RGB")
            image = image.resize((IMG_SIZE, IMG_SIZE))
            image = np.array(image)

            data.append(image)
            labels.append(class_id)

        except Exception as e:
            print(f"Hata oluştu: {img_name} -> {e}")

data = np.array(data)
labels = np.array(labels)

print("Toplam görüntü sayısı:", len(data))
print("Toplam etiket sayısı:", len(labels))

if len(data) == 0:
    print("Hiç görüntü okunamadı. WorkingDataSet klasör yapısını kontrol et.")
    exit()

data = data / 255.0

X_train, X_val, y_train, y_val = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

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

history = model.fit(
    X_train,
    y_train,
    batch_size=64,
    epochs=10,
    validation_data=(X_val, y_val)
)

os.makedirs("models", exist_ok=True)
model.save("models/traffic_sign_model.h5")

print("Model kaydedildi: models/traffic_sign_model.h5")

plt.figure()
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
plt.title('Model Doğruluk Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig("accuracy_graph.png")
plt.show()

plt.figure()
plt.plot(history.history['loss'], label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], label='Doğrulama Kaybı')
plt.title('Model Kayıp Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig("loss_graph.png")
plt.show()