"""Shared pytest fixtures.

Training a model is the expensive part, so we train each model exactly once per
test session and let the various shape assertions read from the cached
:class:`~cuda_mnist.train.History`.
"""

from __future__ import annotations

import pytest

from cuda_mnist import train_model
from cuda_mnist.train import History

# Epochs trained in the test suite. MNIST converges within ~1 epoch on these
# models, so checkpoints are placed at 1/3/5 rather than the 10/20/50 that would
# suit a slower-converging task. See README for the rationale.
TEST_EPOCHS = 5
TEST_SEED = 0


@pytest.fixture(scope="session")
def trained() -> "callable":
    """Return ``get(model_name, precision) -> History``, training once per combo.

    Results are cached for the session, so each (model, precision) pair is only
    trained a single time however many assertions read from it.
    """
    cache: dict[tuple[str, str], History] = {}

    def get(model_name: str, precision: str = "fp32") -> History:
        key = (model_name, precision)
        if key not in cache:
            cache[key] = train_model(
                model_name=model_name,
                epochs=TEST_EPOCHS,
                seed=TEST_SEED,
                precision=precision,
            )
        return cache[key]

    return get
