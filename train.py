import os
os.environ["KERAS_BACKEND"] = "torch"
from data_loader import load_data, get_class_weights
import time
import keras
from tensorflow import data as tf_data
from model import build_cnn
from keras.applications import MobileNetV3Small



class EpochTimer(keras.callbacks.Callback):
    # adds epoch_time (s) to logs; must come before CSVLogger in callbacks
    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["epoch_time"] = time.perf_counter() - self._t0


#Augmentation
data_augmentation_layers=[
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomTranslation(0.1, 0.1),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomBrightness(0.2),
        keras.layers.RandomContrast(0.2)
]

def data_augmentation(images):
    for layer in data_augmentation_layers:
        images = layer(images, training=True)
    return images


train_ds, val_ds = load_data()
class_names = train_ds.class_names

train_ds_aug = train_ds.map(
    lambda x, y: (data_augmentation(x), y),
    num_parallel_calls=tf_data.AUTOTUNE,
).prefetch(tf_data.AUTOTUNE)
train_ds = train_ds.prefetch(tf_data.AUTOTUNE)
val_ds = val_ds.prefetch(tf_data.AUTOTUNE)


#1ST MODEL-basleline. 
baseline_cnn=build_cnn()


epochs = 100

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    EpochTimer(),
    keras.callbacks.CSVLogger("models/baseline_cnn_history.csv"),
    keras.callbacks.ModelCheckpoint("models/baseline_cnn.keras", monitor="val_loss", save_best_only=True),
]

baseline_cnn.fit(
    train_ds,
    epochs=epochs,
    callbacks=callbacks,
    validation_data=val_ds,
)

#cnn 3 layers model

cnn_3layers=build_cnn(conv_filters=(32,64,128))
callbacks_3layers = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    EpochTimer(),
    keras.callbacks.CSVLogger("models/cnn_3layers_history.csv"),
    keras.callbacks.ModelCheckpoint("models/cnn_3layers.keras", monitor="val_loss", save_best_only=True),
]

cnn_3layers.fit(
    train_ds,
    epochs=epochs,
    callbacks=callbacks_3layers,
    validation_data=val_ds,
)



# cnn 3 layers models with augmented data, this model needs much more epochs

cnn_3layers_augmented=build_cnn(conv_filters=(32,64,128),batch_norm=True)
callbacks_3layers_augmented = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    EpochTimer(),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    keras.callbacks.CSVLogger("models/cnn_3layers_augmented_history.csv"),
    keras.callbacks.ModelCheckpoint("models/cnn_3layers_augmented.keras", monitor="val_loss", save_best_only=True),
]

cnn_3layers_augmented.fit(
    train_ds_aug,
    epochs=epochs,
    callbacks=callbacks_3layers_augmented,
    validation_data=val_ds,
)


# cnn 3 layers models with class_weights used.

cnn_3layers_weights=build_cnn(conv_filters=(32,64,128))
callbacks_3layers_weights = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    EpochTimer(),
    keras.callbacks.CSVLogger("models/cnn_3layers_weights_history.csv"),
    keras.callbacks.ModelCheckpoint("models/cnn_3layers_weights.keras", monitor="val_loss", save_best_only=True),
]

cnn_3layers_weights.fit(
    train_ds,
    epochs=epochs,
    callbacks=callbacks_3layers_weights,
    validation_data=val_ds,
    class_weight= get_class_weights(train_ds, class_names)
)

#cnn 3 layers model with both data augmentation and class wieghts

cnn_3layers_both=build_cnn(conv_filters=(32,64,128),batch_norm=True)
callbacks_3layers_both = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    EpochTimer(),
    keras.callbacks.CSVLogger("models/cnn_3layers_both_history.csv"),
    keras.callbacks.ModelCheckpoint("models/cnn_3layers_both.keras", monitor="val_loss", save_best_only=True),
]

cnn_3layers_both.fit(
    train_ds_aug,
    epochs=epochs,
    callbacks=callbacks_3layers_both,
    validation_data=val_ds,
    class_weight= get_class_weights(train_ds, class_names)
)

#cnn 4layers model with augmentation batch norm and ReduceLROnPLateau, whithout class weights. with dropout cuz of bigger size of the net

cnn_4layers=build_cnn(conv_filters=(32,64,128,256),batch_norm=True,dropout=0.2)
callbacks_4layers = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    EpochTimer(),
    keras.callbacks.CSVLogger("models/cnn_4layers_history.csv"),
    keras.callbacks.ModelCheckpoint("models/cnn_4layers.keras", monitor="val_loss", save_best_only=True),
]

cnn_4layers.fit(
    train_ds_aug,
    epochs=epochs,
    callbacks=callbacks_4layers,
    validation_data=val_ds,
)

# mobilenetv3small - trained without ImageNet classes
# same preprocessing as the ImageNet version: 48x48 grayscale -> 96x96 -> 3 channels (RGB)
# so the only difference between the two MobileNets are the starting weights
scratch_inputs = keras.Input(shape=(48, 48, 1))
s = keras.layers.Resizing(96, 96)(scratch_inputs)
s = keras.layers.Concatenate()([s, s, s])  # grayscale -> RGB
# same head as in the ImageNet version (avg pooling + Dropout 0.3 + Dense 7)
scratch_base = MobileNetV3Small(
    input_shape=(96, 96, 3),
    include_top=False,
    weights=None,
    pooling="avg",
)
# MobileNetV3 hard-codes BatchNorm momentum=0.999: moving stats lag behind the fast-changing
# weights when training from scratch and validation collapses to one class. Use the default 0.99.
for layer in scratch_base.layers:
    if isinstance(layer, keras.layers.BatchNormalization):
        layer.momentum = 0.99
s = scratch_base(s)
s = keras.layers.Dropout(0.3)(s)
scratch_outputs = keras.layers.Dense(7, activation="softmax")(s)
mobilenetv3small = keras.Model(scratch_inputs, scratch_outputs, name="mobilenetv3small")
mobilenetv3small.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
callbacks_mobilenet = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    EpochTimer(),
    keras.callbacks.CSVLogger("models/mobilenetv3small_history.csv"),
    keras.callbacks.ModelCheckpoint("models/mobilenetv3small.keras", monitor="val_loss", save_best_only=True),
]
mobilenetv3small.fit(
    train_ds_aug,
    epochs=epochs,
    callbacks=callbacks_mobilenet,
    validation_data=val_ds,
)

# MobileNetV3Small - transfer learning with ImageNet weights, augmentation, ReduceLROnPlateau
# preprocessing inside the model: 48x48 grayscale -> 96x96 -> 3 channels (RGB).
# rescaling 0-255 -> [-1, 1] is done by MobileNetV3 itself (include_preprocessing=True by default)
# stage 1: frozen base, only the new head is trained
# stage 2: fine-tuning of the whole net with small learning rate
# both stages log to one history csv and save to one .keras file

from keras.applications import MobileNetV3Small

inputs = keras.Input(shape=(48, 48, 1))
x = keras.layers.Resizing(96, 96)(inputs)
x = keras.layers.Concatenate()([x, x, x])  # grayscale -> RGB
mobilenet_base = MobileNetV3Small(
    input_shape=(96, 96, 3),
    include_top=False,
    weights="imagenet",
    pooling="avg",
)
mobilenet_base.trainable = False
# note: in Keras 3 training=False here is overridden by fit() (training=True), so it does NOT
# keep BatchNorm in inference mode - that is done in stage 2 by freezing the BN layers
x = mobilenet_base(x, training=False)
x = keras.layers.Dropout(0.3)(x)
outputs = keras.layers.Dense(7, activation="softmax")(x)
mobilenet_tl = keras.Model(inputs, outputs, name="mobilenet_tl")

# stage 1 - head only
mobilenet_tl.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
callbacks_mobilenet_stage1 = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    # also here so both stages log the same columns (learning_rate) to one csv
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    EpochTimer(),
    keras.callbacks.CSVLogger("models/mobilenet_tl_history.csv"),
    keras.callbacks.ModelCheckpoint("models/mobilenet_tl.keras", monitor="val_loss", save_best_only=True),
]
hist_stage1 = mobilenet_tl.fit(
    train_ds_aug,
    epochs=15,
    callbacks=callbacks_mobilenet_stage1,
    validation_data=val_ds,
)

# stage 2 - fine-tuning of the whole net
mobilenet_base.trainable = True
# keep BatchNorm frozen: a non-trainable BN runs in inference mode and keeps the ImageNet statistics
for layer in mobilenet_base.layers:
    if isinstance(layer, keras.layers.BatchNormalization):
        layer.trainable = False
mobilenet_tl.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
callbacks_mobilenet_stage2 = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7),
    EpochTimer(),
    keras.callbacks.CSVLogger("models/mobilenet_tl_history.csv", append=True),  # continue the same csv
    # saves only if better than the best model from stage 1
    keras.callbacks.ModelCheckpoint("models/mobilenet_tl.keras", monitor="val_loss", save_best_only=True,
                                    initial_value_threshold=min(hist_stage1.history["val_loss"])),
]
mobilenet_tl.fit(
    train_ds_aug,
    epochs=epochs,
    initial_epoch=len(hist_stage1.epoch),  # epoch numbers continue after stage 1
    callbacks=callbacks_mobilenet_stage2,
    validation_data=val_ds,
)
