"""The six CNN architectures compared in this project.

The architectures are unchanged from the original implementation; they are
only expressed through a shared builder so the differences between cases are
explicit and easy to audit.
"""

import keras
from keras import layers
from keras.models import Model

INPUT_SHAPE = (28, 28, 1)
NUM_CLASSES = 10

# name -> (pooling after each conv block?, dropout rates, dense units or None)
# Dropout rates are (after conv blocks, after dense layer); None means absent.
ARCHITECTURES = {
    "case_1": {
        "description": "2 conv blocks, 1 pool, dropout 0.25/0.5, dense 128",
        "pool_each_block": False,
        "dropout_conv": 0.25,
        "dense_units": 128,
        "dropout_dense": 0.5,
    },
    "case_2": {
        "description": "2 conv blocks, pool each block, dropout 0.25/0.5, dense 128",
        "pool_each_block": True,
        "dropout_conv": 0.25,
        "dense_units": 128,
        "dropout_dense": 0.5,
    },
    "case_3": {
        "description": "2 conv blocks, 1 pool, no dropout, dense 128",
        "pool_each_block": False,
        "dropout_conv": None,
        "dense_units": 128,
        "dropout_dense": None,
    },
    "case_4": {
        "description": "2 conv blocks, pool each block, no dropout, dense 128",
        "pool_each_block": True,
        "dropout_conv": None,
        "dense_units": 128,
        "dropout_dense": None,
    },
    "case_5": {
        "description": "2 conv blocks, 1 pool, no dropout, no dense hidden layer",
        "pool_each_block": False,
        "dropout_conv": None,
        "dense_units": None,
        "dropout_dense": None,
    },
    "case_6": {
        "description": "2 conv blocks, pool each block, dense 128, dropout 0.25",
        "pool_each_block": True,
        "dropout_conv": None,
        "dense_units": 128,
        "dropout_dense": 0.25,
    },
}


def build_model(name, config):
    """Build and compile one architecture case."""
    inputs = layers.Input(shape=INPUT_SHAPE)
    x = layers.Conv2D(filters=32, kernel_size=3, activation="relu")(inputs)
    if config["pool_each_block"]:
        x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Conv2D(filters=64, kernel_size=3, activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    if config["dropout_conv"] is not None:
        x = layers.Dropout(rate=config["dropout_conv"])(x)
    x = layers.Flatten()(x)
    if config["dense_units"] is not None:
        x = layers.Dense(units=config["dense_units"], activation="relu")(x)
    if config["dropout_dense"] is not None:
        x = layers.Dropout(rate=config["dropout_dense"])(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs, outputs, name=name)
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss=keras.losses.categorical_crossentropy,
        metrics=["accuracy"],
    )
    return model


def Create_Models(verbose=False):
    """Return the six compiled models, in case order (original API)."""
    models = [build_model(name, cfg) for name, cfg in ARCHITECTURES.items()]
    if verbose:
        for model in models:
            model.summary()
    return models


# Snake-case alias for new code.
create_models = Create_Models
