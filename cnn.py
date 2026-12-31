"""CNN architectures for normalized 32x32 RGB GTSRB images."""

from tensorflow.keras import Sequential, layers, regularizers

IMG_SIZE = 32
NUM_CLASSES = 43
L2_WEIGHT = 1e-4


def build_model(architecture="optimized"):
    if architecture not in ("optimized", "legacy"):
        raise ValueError(f"Unknown architecture: {architecture}")
    optimized = architecture == "optimized"
    model = Sequential(name=f"traffic_sign_{architecture}")
    model.add(layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)))

    def conv(filters, kernel, padding="valid"):
        if optimized:
            model.add(layers.Conv2D(
                filters, kernel, padding=padding, use_bias=False,
                kernel_regularizer=regularizers.l2(L2_WEIGHT),
            ))
            model.add(layers.BatchNormalization())
            model.add(layers.ReLU())
        else:
            model.add(layers.Conv2D(filters, kernel, activation="relu"))

    for filters, kernel in ((32, 5), (64, 3)):
        conv(filters, kernel)
        conv(filters, kernel)
        model.add(layers.MaxPooling2D(2))
        model.add(layers.Dropout(0.25))

    if optimized:
        # Mix nearby features on the 4x4 grid before averaging each channel.
        conv(96, 3, padding="same")
        model.add(layers.GlobalAveragePooling2D())
        model.add(layers.Dropout(0.3))
    else:
        model.add(layers.Flatten())
        model.add(layers.Dense(256, activation="relu"))
        model.add(layers.Dropout(0.5))

    model.add(layers.Dense(
        NUM_CLASSES, activation="softmax",
        kernel_regularizer=regularizers.l2(L2_WEIGHT) if optimized else None,
    ))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model
