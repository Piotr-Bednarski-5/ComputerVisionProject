#this file loads data

import keras

batch_size = 128
def load_data():
    train_ds, val_ds = keras.utils.image_dataset_from_directory(
        "data/train",
        validation_split=0.2,
        subset="both",
        color_mode="grayscale",
        seed=1337,
        image_size=(48, 48),
        batch_size=batch_size,
    )
    return train_ds, val_ds
def load_test():
       test_ds = keras.utils.image_dataset_from_directory(
        "data/test",
        image_size=(48, 48),
        color_mode="grayscale",
        batch_size=batch_size,
        shuffle=False,
       )
       return test_ds
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

#class weights i'll be using in this project, im using power=0.5 so weights dont get too big
#weights are computed from the labels of train_ds only (validation split is excluded)

def get_class_weights(train_ds, class_names=None, power=0.5):
    y = np.concatenate([labels.numpy() for _, labels in train_ds])
    classes = np.unique(y)
    counts = np.bincount(y)[classes]

    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    weights = weights ** power

    for c, n, w in zip(classes, counts, weights):
        name = class_names[c] if class_names is not None else str(c)
        print(f"{name:10s} {n:5d} images  weight: {w:.2f}")

    return dict(zip(classes.tolist(), weights))
