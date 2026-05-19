import argparse
from pathlib import Path

from mleh_fgsm.config import DEFAULT_MODEL_PATH
from mleh_fgsm.data import load_mnist
from mleh_fgsm.model import build_cnn_model


def train_model(model_path: Path = DEFAULT_MODEL_PATH, epochs: int = 3):
    """Train the CNN on MNIST and save it to disk."""
    (x_train, y_train), (x_test, y_test) = load_mnist()
    model = build_cnn_model()

    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        validation_data=(x_test, y_test),
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print(f"Model saved to {model_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the MNIST CNN model.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    train_model(model_path=args.model_path, epochs=args.epochs)


if __name__ == "__main__":
    main()

