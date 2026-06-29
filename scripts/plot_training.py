"""Train MNIST models on the GPU and plot accuracy & loss vs epoch.

Example:
    python scripts/plot_training.py                 # both models, 15 epochs
    python scripts/plot_training.py --model cnn --epochs 20
    python scripts/plot_training.py --output out.png

The figure is written to ``artifacts/training_curve.png`` by default. Training
runs on CUDA; if no GPU is available the script exits with an error rather than
falling back to the CPU.
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow running as a plain script (``python scripts/plot_training.py``) without
# installing the package, by adding the repo root to the path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")  # headless / no display required
import matplotlib.pyplot as plt  # noqa: E402

from cuda_mnist import PRECISIONS, train_model  # noqa: E402
from cuda_mnist.device import describe_cuda  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["mlp", "cnn", "both"],
        default="both",
        help="Which model(s) to train (default: both).",
    )
    parser.add_argument(
        "--precision",
        choices=[*PRECISIONS, "all"],
        default="fp32",
        help=(
            "GPU math path: fp32 (plain CUDA cores), tf32 or amp-bf16 (tensor "
            "cores), or 'all' to overlay every precision (default: fp32)."
        ),
    )
    parser.add_argument("--epochs", type=int, default=15, help="Epochs (default: 15).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--output",
        default=os.path.join("artifacts", "training_curve.png"),
        help="Output image path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Device:", describe_cuda())

    model_names = ["mlp", "cnn"] if args.model == "both" else [args.model]
    precisions = list(PRECISIONS) if args.precision == "all" else [args.precision]

    histories = {}
    first_device = ""
    for name in model_names:
        for prec in precisions:
            print(f"\nTraining {name} ({prec}) for {args.epochs} epochs...")
            h = train_model(
                model_name=name,
                epochs=args.epochs,
                lr=args.lr,
                seed=args.seed,
                precision=prec,
                log=True,
            )
            histories[(name, prec)] = h
            first_device = first_device or h.device_name

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 5))

    # Only show the precision in the label when more than one is plotted.
    def label(name: str, prec: str) -> str:
        return f"{name}/{prec}" if len(precisions) > 1 else f"{name} (test)"

    for (name, prec), h in histories.items():
        # Prepend epoch 0 (the untrained network) so the curve starts at chance.
        epochs = [0] + h.epochs
        acc = [h.initial_acc] + h.test_acc
        test_loss = [h.initial_loss] + h.test_loss
        ax_acc.plot(epochs, acc, marker="o", label=label(name, prec))
        ax_loss.plot(epochs, test_loss, marker="o", label=label(name, prec))

    ax_acc.set_title("Test accuracy vs epoch")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_ylim(0, 1.02)
    ax_acc.axhline(0.10, ls="--", lw=1, color="gray", label="chance (0.10)")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    ax_loss.set_title("Test loss vs epoch")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("cross-entropy loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    fig.suptitle(f"MNIST on {first_device} (CUDA)")
    fig.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=120)
    print(f"\nSaved figure to {args.output}")


if __name__ == "__main__":
    main()
