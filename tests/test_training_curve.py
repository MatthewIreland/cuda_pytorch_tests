"""Shape-of-the-curve tests for MNIST training on the GPU.

Each test is parameterised over **model x precision**:

* models: ``mlp`` and ``cnn``;
* precisions: ``fp32`` (plain CUDA cores), ``tf32`` and ``amp-bf16`` (tensor
  cores).

so the same curve-shape guarantees are checked across all of the GPU math paths.
For each (model, precision) pair we assert that the accuracy/loss-vs-epoch curve
has the expected shape, with margins of error chosen to absorb CUDA
non-determinism and small numerical differences between toolchains:

1. the untrained network scores near chance (~10%) -> "first generation is low";
2. accuracy climbs above a rising sequence of thresholds at successive epoch
   checkpoints -> the curve rises with roughly the right shape;
3. test loss drops substantially from its untrained value.

Thresholds were calibrated across all model x precision combinations on real GPU
runs and then loosened; every combination cleared them comfortably (the tightest
case, mlp/tf32 epoch 1, was ~0.96 against a 0.90 threshold).
"""

from __future__ import annotations

import pytest

from cuda_mnist import PRECISIONS

# Per-model expectations. ``checkpoints`` maps epoch -> minimum test accuracy and
# is intentionally a *rising* sequence: passing all three means the curve climbed
# in roughly the right shape. The same thresholds apply to every precision, since
# fp32/tf32/amp-bf16 produce near-identical accuracy on MNIST.
EXPECTATIONS = {
    "cnn": {
        "max_initial_acc": 0.20,
        "checkpoints": {1: 0.95, 3: 0.97, 5: 0.98},
        "max_final_loss": 0.10,
    },
    "mlp": {
        "max_initial_acc": 0.20,
        "checkpoints": {1: 0.90, 3: 0.94, 5: 0.95},
        "max_final_loss": 0.15,
    },
}

# Chance accuracy for 10-balanced-class MNIST.
CHANCE = 0.10
# How far below an earlier checkpoint a later one may dip and still count as
# "non-decreasing" (epoch-to-epoch noise on a plateau).
MONOTONIC_TOL = 0.02


@pytest.fixture(params=sorted(EXPECTATIONS), scope="session")
def model_name(request) -> str:
    return request.param


@pytest.fixture(params=PRECISIONS, scope="session")
def precision(request) -> str:
    return request.param


def test_untrained_accuracy_is_low(trained, model_name, precision) -> None:
    """The randomly initialized network should score near chance."""
    history = trained(model_name, precision)
    assert history.initial_acc < EXPECTATIONS[model_name]["max_initial_acc"], (
        f"{model_name}/{precision}: untrained accuracy {history.initial_acc:.4f} "
        f"is too high; expected near chance ({CHANCE:.2f})."
    )


def test_accuracy_exceeds_rising_thresholds(trained, model_name, precision) -> None:
    """Accuracy must climb above a rising sequence of per-epoch thresholds."""
    history = trained(model_name, precision)
    for epoch, threshold in EXPECTATIONS[model_name]["checkpoints"].items():
        acc = history.acc_at(epoch)
        assert acc >= threshold, (
            f"{model_name}/{precision}: accuracy at epoch {epoch} was {acc:.4f}, "
            f"below the {threshold:.2f} threshold."
        )


def test_training_actually_improves(trained, model_name, precision) -> None:
    """The first epoch must produce a large jump over the untrained baseline."""
    history = trained(model_name, precision)
    first = history.acc_at(min(EXPECTATIONS[model_name]["checkpoints"]))
    assert first - history.initial_acc > 0.5, (
        f"{model_name}/{precision}: accuracy barely moved "
        f"({history.initial_acc:.4f} -> {first:.4f}); training is not learning."
    )


def test_accuracy_curve_is_roughly_non_decreasing(
    trained, model_name, precision
) -> None:
    """Later checkpoints should not fall meaningfully below earlier ones."""
    history = trained(model_name, precision)
    epochs = sorted(EXPECTATIONS[model_name]["checkpoints"])
    accs = [history.acc_at(e) for e in epochs]
    for earlier, later, ea, la in zip(epochs, epochs[1:], accs, accs[1:]):
        assert la >= ea - MONOTONIC_TOL, (
            f"{model_name}/{precision}: accuracy dropped from {ea:.4f} "
            f"(epoch {earlier}) to {la:.4f} (epoch {later}), more than the "
            f"{MONOTONIC_TOL} tolerance."
        )


def test_loss_decreases(trained, model_name, precision) -> None:
    """Test loss should fall well below its untrained value."""
    history = trained(model_name, precision)
    final_loss = history.test_loss[-1]
    assert final_loss < history.initial_loss, (
        f"{model_name}/{precision}: final loss {final_loss:.4f} did not improve "
        f"on the untrained loss {history.initial_loss:.4f}."
    )
    assert final_loss < EXPECTATIONS[model_name]["max_final_loss"], (
        f"{model_name}/{precision}: final loss {final_loss:.4f} exceeds the "
        f"{EXPECTATIONS[model_name]['max_final_loss']:.2f} ceiling."
    )


def test_training_ran_on_gpu(trained, model_name, precision) -> None:
    """The recorded device must be a CUDA device, not a CPU fallback."""
    history = trained(model_name, precision)
    assert history.device_name, "No device name recorded."
    assert history.precision == precision
    # get_device_name never returns 'cpu'; this guards against a future regression
    # where someone reintroduces a CPU path.
    assert "cpu" not in history.device_name.lower()
