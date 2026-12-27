# Contributing

Thank you for your interest in contributing to `torch-webgpu`!

## Before You Start

Please read the contributor policy:

- Contributions should be **well thought out**
- Code must be **covered with differential unit tests against PyTorch CPU**
- You should **understand everything you wrote** (explain your implementation choices in your own words)
- Keep pull requests **as concise as possible**

## Reporting Issues and Seeking Support

- **Bug reports & feature requests:** [Open a GitHub issue](https://github.com/jmaczan/torch-webgpu/issues) with your OS, GPU/backend (`torch.webgpu.get_device_properties()`), Python and PyTorch versions, and a minimal reproducer. For asynchronous GPU errors, include a run with `TORCH_WEBGPU_DEBUG=1`.
- **Support & questions:** Use [GitHub Issues](https://github.com/jmaczan/torch-webgpu/issues) for usage questions, model compatibility reports, or architectural discussion.

## Setting Up the Development Environment

```bash
# Clone the repo
git clone https://github.com/jmaczan/torch-webgpu.git
cd torch-webgpu

# Build Dawn
./scripts/build-dawn.sh

# Build and install in editable mode
./build.sh   # runs: python -m pip install -e . --no-build-isolation

# Run the fast test subset to verify setup
pytest tests -m "not slow"
```

## Making Changes

1. Create a branch: `git checkout -b feature/my-feature`.
2. Make your changes following existing style (`ruff` for Python; existing conventions in `csrc/` for C++).
3. Add or extend unit tests.
4. Run the test suite:

```bash
# Python tests (fast subset)
pytest tests -m "not slow"

# Full suite (Python + C++ gtests)
./test.sh
```

5. Open a pull request describing what you changed, why, and how it was tested.

## Adding a Native Operator

To check which ATen operators currently fall back to the CPU:

```bash
python scripts/op_coverage.py --missing
```

To add a native WebGPU kernel:

1. **Implement the C++ kernel** in the matching module under `csrc/ops/` (reusing helpers in `csrc/kernels/wgsl.h`, `csrc/kernels/elementwise.h`, and `csrc/core/binding_set.h`).
2. **Register it under `PrivateUse1`** using `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)`.
3. **Rebuild the extension:** `./build.sh`.
4. **Verify differentially against CPU:**
   - Run the PyTorch OpInfo runner (eager, gradients, and `torch.compile`):
     ```bash
     python tests/opinfo/opinfo_runner.py --filter '^my_op$'
     python tests/opinfo/opinfo_runner.py --filter '^my_op$' --grad
     python tests/opinfo/opinfo_runner.py --filter '^my_op$' --compiled
     ```
   - Add targeted edge-case tests (NaN/Inf semantics, empty tensors, non-contiguous strides, buffer aliasing) in `tests/ops/`.

For `torch.compile` lowering or post-grad FX passes, see `python/torch_webgpu/_inductor/` (`wgsl.py`, `fx_passes.py`, `runtime.py`) and `tests/compile/test_inductor.py`.
