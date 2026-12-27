# Contributing to torch-webgpu

Thank you for your interest in contributing to `torch-webgpu`!

## Contributor policy

Because the maintainer develops this project part-time, please make sure every contribution is:

- well thought out and narrowly scoped
- covered with differential unit tests against PyTorch CPU
- thoroughly understood by the contributor (if you use an AI assistant, explain what you built and why in your own words)
- concise and easy to review

## Reporting issues and bugs

If you encounter a crash, numerical mismatch against CPU, build problem, or missing operator, please [open a GitHub issue](https://github.com/jmaczan/torch-webgpu/issues) and include:

- your OS, GPU model, Dawn backend (`vulkan`, `metal`, `d3d12`, or `opengles`), Python version, and PyTorch version
- the output of `python -c "import torch, torch_webgpu; print(torch.webgpu.get_device_properties())"`
- a minimal reproducible script (and, for runtime errors, output with `TORCH_WEBGPU_DEBUG=1`)

## Seeking support

For usage questions, library integration help, or design discussions, please open a [GitHub issue](https://github.com/jmaczan/torch-webgpu/issues) or consult the documentation at <https://torch-webgpu.maczan.pl>.

## Development setup

1. Clone the repository: `git clone https://github.com/jmaczan/torch-webgpu.git`
2. Build Dawn: `./scripts/build-dawn.sh` (or set `DAWN_PREFIX` to an existing Dawn installation)
3. Build and install in editable mode: `./build.sh` (`python -m pip install -e . --no-build-isolation`)

## Running tests

- **All suites (Python + C++):** `./test.sh` (`SKIP_CTESTS=1 ./test.sh` for Python only)
- **Fast Python subset:** `pytest tests -m "not slow"`
- **Single test file:** `pytest tests/ops/test_cos.py`
- **C++ unit tests:** `./build-ctests.sh && ./run-ctests.sh`
- **Benchmarks:** `python benchmarks/suite.py`

See [docs/development/contributing.md](docs/development/contributing.md) and [docs/development/testing.md](docs/development/testing.md) for detailed instructions on adding native kernels, compiler passes, and tests.
