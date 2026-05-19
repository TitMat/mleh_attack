import numpy as np
import tensorflow as tf

from mleh_fgsm.config import DATA_DIR


LOCAL_MNIST_PATH = DATA_DIR / "mnist.npz"


def _normalize_images(x_train, x_test):
    x_train = (x_train / 255.0)[..., tf.newaxis].astype("float32")
    x_test = (x_test / 255.0)[..., tf.newaxis].astype("float32")
    return x_train, x_test


def load_mnist():
    """Load MNIST and normalize images in the [0, 1] range."""
    if LOCAL_MNIST_PATH.exists():
        with np.load(LOCAL_MNIST_PATH) as data:
            x_train = data["x_train"]
            y_train = data["y_train"]
            x_test = data["x_test"]
            y_test = data["y_test"]
    else:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train, x_test = _normalize_images(x_train, x_test)

    return (x_train, y_train), (x_test, y_test)
