# CUDA PyTorch MNIST tests

Small, MIT-licensed PyTorch examples that train simple networks on MNIST **on the
GPU**, plus unit tests that check the accuracy/loss-vs-epoch curve has roughly
the right shape.

## Requirements

- An NVIDIA GPU with a working driver (`nvidia-smi` must succeed), or an AMD
  GPU supported by SCALE.
- Python 3.9+. A CUDA build of PyTorch is installed by `setup.sh` (CUDA 12.8
  wheels by default, which support Blackwell / `sm_120` RTX 50-series cards).
- Building for SCALE additionally requires a SCALE installation.

## Running

```bash
./setup.sh          # build a clean .venv and install everything
./run_example.sh    # train + plot accuracy/loss to artifacts/training_curve.png
./run_tests.sh      # run the unit tests
```

Both runner scripts forward arguments:

```bash
./run_example.sh --model cnn --precision all --epochs 20
./run_tests.sh -k cnn
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 ./setup.sh   # other CUDA
```

Two models (`mlp`, `cnn`) are each trained at three precisions: `fp32` (plain
CUDA cores), `tf32` and `amp-bf16` (tensor cores). Tests are parameterised over
every model × precision combination.

### Running with SCALE

`setup_scale.sh` uses the patches and build configuration maintained by
`scale-validation`. It builds only the PyTorch and torchvision phases, then
links this checkout's `.venv` to the resulting environment:

```bash
./setup_scale.sh ~/cuda_tests /opt/scale gfx1100
./run_tests.sh tests/test_cuda.py
./run_tests.sh -k "mlp and fp32"
./run_tests.sh
```

The setup script clones the current `scale-validation` `master` branch into the
work directory so that it uses the current patches and pinned PyTorch version.
It additionally patches PyTorch to avoid redeclaring SCALE's device-only
`__assert_fail` builtin during CUDA compilation.

Do not run `setup.sh` after `setup_scale.sh`: it creates a new environment and
installs NVIDIA PyTorch wheels in place of the SCALE build.

## Design philosophy

- **CUDA or nothing.** There is no CPU fallback by design — `require_cuda()`
  raises if no GPU is present, and runs assert that parameters and data live on
  CUDA. A green test always means the GPU path really ran.
- **Exercise the whole GPU.** FP32 hits the standard CUDA cores; TF32 and
  bfloat16-AMP hit the tensor cores, broadening kernel coverage.
- **Test the curve's shape, not exact numbers.** We check that the untrained
  network scores near chance, that accuracy clears a *rising* sequence of
  thresholds, and that loss drops — all with generous margins to absorb
  non-determinism and toolchain differences.
- **Calibrated, not guessed.** Thresholds come from real GPU runs, then loosened.
  Checkpoints sit at epochs 1/3/5, where MNIST actually converges.

## License

MIT — see [LICENSE](LICENSE).
