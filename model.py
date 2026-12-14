import keras
from keras import layers
## function that builds model. i will import this in train.py

def build_cnn(
    input_shape=(48, 48, 1),
    num_classes=7,
    augmentation=None,
    rescale=True,
    conv_filters=(32, 64),
    kernel_size=(3, 3),
    pool_size=(2, 2),
    activation="relu",
    padding="same",
    batch_norm=False,
    conv_dropout=0.0,
    dense_units=(),
    dropout=0,
    optimizer="adam",
    learning_rate=0.001,
    loss="sparse_categorical_crossentropy",
    metrics=("accuracy",),
):
    model = keras.Sequential([keras.Input(shape=input_shape)])

    for layer in augmentation or []:
        model.add(layer)
    if rescale:
        model.add(layers.Rescaling(1.0 / 255))

    for filters in conv_filters:
        model.add(layers.Conv2D(filters, kernel_size, padding=padding))
        if batch_norm:
            model.add(layers.BatchNormalization())
        model.add(layers.Activation(activation))
        model.add(layers.MaxPooling2D(pool_size))
        if conv_dropout:
            model.add(layers.Dropout(conv_dropout))

    model.add(layers.Flatten())
    for units in dense_units:
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(units, activation=activation))
    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(num_classes, activation="softmax"))

    if isinstance(optimizer, str):
        optimizer = keras.optimizers.get({"class_name": optimizer, "config": {"learning_rate": learning_rate}})
    model.compile(optimizer=optimizer, loss=loss, metrics=list(metrics))
    return model


