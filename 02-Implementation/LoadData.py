"""Loading and preprocessing for the MNIST dataset."""

import numpy as np

NUM_CLASSES = 10
IMAGE_SHAPE = (28, 28, 1)


def preprocess_images(images):
    """Reshape grayscale images to (N, 28, 28, 1) and scale pixels to [0, 1].

    The original version only cast to float32, leaving pixel values in
    [0, 255]. Neural networks train far more reliably on normalized inputs.
    """
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != IMAGE_SHAPE[:2]:
        raise ValueError(
            f"Expected images with shape (N, 28, 28), got {images.shape}."
        )
    return images.reshape(-1, *IMAGE_SHAPE).astype("float32") / 255.0


def Load_Data():
    """Load MNIST and return normalized images and one-hot labels.

    Returns:
        (X_train, X_test, Y_train, Y_test), matching the original API.
        The test set is kept separate from training/validation.
    """
    # Imported lazily so preprocessing can be unit-tested without Keras.
    from keras.datasets import mnist
    from keras.utils import to_categorical

    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()

    X_train = preprocess_images(train_images)
    X_test = preprocess_images(test_images)
    Y_train = to_categorical(train_labels, num_classes=NUM_CLASSES)
    Y_test = to_categorical(test_labels, num_classes=NUM_CLASSES)

    return X_train, X_test, Y_train, Y_test


# Snake-case alias for new code.
load_data = Load_Data
