import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from mleh_fgsm.config import DEFAULT_EPSILONS, DEFAULT_MODEL_PATH, RESULTS_DIR
from mleh_fgsm.data import load_mnist


def create_adversarial_pattern(model, input_image, input_label):
    """Compute sign(gradient) for the FGSM attack."""
    loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    with tf.GradientTape() as tape:
        tape.watch(input_image)
        prediction = model(input_image)
        loss = loss_object(input_label, prediction)

    gradient = tape.gradient(loss, input_image)
    return tf.sign(gradient)


def generate_adversarial_image(image_tensor, signed_gradient, epsilon):
    """Apply x_adv = x + epsilon * sign(gradient)."""
    adversarial = image_tensor + epsilon * signed_gradient
    return tf.clip_by_value(adversarial, 0, 1)


def save_example_grid(model, image, label, epsilons, output_path):
    """Save one MNIST image attacked with several epsilon values."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_tensor = tf.convert_to_tensor(image[tf.newaxis, ...])
    label_tensor = tf.convert_to_tensor([label])
    signed_gradient = create_adversarial_pattern(model, image_tensor, label_tensor)

    plt.figure(figsize=(2.2 * len(epsilons), 3.2))

    for index, epsilon in enumerate(epsilons):
        adversarial = generate_adversarial_image(image_tensor, signed_gradient, epsilon)
        prediction = model.predict(adversarial, verbose=0)
        predicted_label = int(np.argmax(prediction))
        confidence = float(tf.nn.softmax(prediction)[0][predicted_label])

        plt.subplot(1, len(epsilons), index + 1)
        plt.imshow(adversarial[0, :, :, 0], cmap="gray")
        plt.title(f"eps={epsilon}\npred={predicted_label}\nconf={confidence:.2f}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved examples to {output_path}")


def evaluate_epsilons(model, x_test, y_test, epsilons, num_samples=100, seed=42):
    """Evaluate accuracy after FGSM attack for each epsilon."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(x_test), num_samples, replace=False)

    x_subset = x_test[indices]
    y_subset = y_test[indices]
    accuracies = []

    for epsilon in epsilons:
        correct = 0

        for index in range(num_samples):
            image = tf.convert_to_tensor(x_subset[index : index + 1])
            label = tf.convert_to_tensor(y_subset[index : index + 1])
            signed_gradient = create_adversarial_pattern(model, image, label)
            adversarial = generate_adversarial_image(image, signed_gradient, epsilon)
            prediction = model.predict(adversarial, verbose=0)

            if int(np.argmax(prediction)) == int(y_subset[index]):
                correct += 1

        accuracy = correct / num_samples
        accuracies.append(accuracy)
        print(f"epsilon={epsilon:.2f} accuracy={accuracy:.4f}")

    return accuracies


def save_accuracy_curve(epsilons, accuracies, output_path):
    """Save the accuracy-vs-epsilon plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(epsilons, accuracies, "o-")
    plt.title("Accuracy vs Epsilon")
    plt.xlabel("Epsilon")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved accuracy curve to {output_path}")


def run_attack(
    model_path: Path = DEFAULT_MODEL_PATH,
    results_dir: Path = RESULTS_DIR,
    epsilons=None,
    num_samples: int = 100,
    sample_index: int = 0,
):
    """Load a trained model and run the FGSM demonstration."""
    epsilons = DEFAULT_EPSILONS if epsilons is None else epsilons
    model = tf.keras.models.load_model(model_path)
    (_, _), (x_test, y_test) = load_mnist()

    save_example_grid(
        model,
        x_test[sample_index],
        y_test[sample_index],
        epsilons,
        results_dir / "fgsm_results.png",
    )

    accuracies = evaluate_epsilons(
        model,
        x_test,
        y_test,
        epsilons,
        num_samples=num_samples,
    )
    save_accuracy_curve(epsilons, accuracies, results_dir / "accuracy_curve.png")


def parse_args():
    parser = argparse.ArgumentParser(description="Run FGSM on the MNIST CNN model.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=DEFAULT_EPSILONS,
        help="Epsilon values to evaluate.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_attack(
        model_path=args.model_path,
        results_dir=args.results_dir,
        epsilons=args.epsilons,
        num_samples=args.num_samples,
        sample_index=args.sample_index,
    )


if __name__ == "__main__":
    main()

