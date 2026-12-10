from src.config import CLASS_NAMES, DROPOUT, IMAGE_SIZE, LEARNING_RATE


def build_model(
    num_classes: int = len(CLASS_NAMES),
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
    learning_rate: float = LEARNING_RATE,
    dropout: float = DROPOUT,
    weights: str | None = "imagenet",
):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to build or train the model.") from exc

    inputs = tf.keras.Input(shape=input_shape)
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights=weights, input_tensor=inputs
    )
    base.trainable = False
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
