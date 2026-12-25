"""Every torch.nn module in PyTorch's module database (common_modules):
outputs and gradients on webgpu against the CPU."""

import copy

import pytest
import torch
import torch_webgpu  # noqa: F401
from torch.testing._internal.common_modules import module_db

D = "webgpu"

# Random by design (training mode draws different numbers per device).
RANDOM = {"nn.RReLU", "nn.Dropout", "nn.Dropout1d", "nn.Dropout2d", "nn.Dropout3d", "nn.AlphaDropout", "nn.FeatureAlphaDropout",
          "nn.FractionalMaxPool2d", "nn.FractionalMaxPool3d"}


class NormalizedCTC(torch.nn.Module):
    """The CPU's CTC gradient is only right behind a log_softmax."""

    def __init__(self, loss):
        super().__init__()
        self.loss = loss

    def forward(self, x, *args):
        return self.loss(x.log_softmax(-1), *args)


def tensors(x):
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, torch.nn.utils.rnn.PackedSequence):
        return [x.data]
    if isinstance(x, dict):
        x = list(x.values())
    return [t for y in x for t in tensors(y)] if isinstance(x, (list, tuple)) else []


def move(x, device):
    if isinstance(x, torch.Tensor):
        y = x.detach().clone().to(device)
        return y.requires_grad_(x.requires_grad)
    if isinstance(x, (torch.nn.Module, torch.nn.utils.rnn.PackedSequence)):
        return copy.deepcopy(x).to(device) if isinstance(x, torch.nn.Module) else x.to(device)
    if isinstance(x, dict):
        return {k: move(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(move(v, device) for v in x)
    return x


def run(module, args, kwargs):
    # Outputs that need gradients are reduced with fixed weights.
    out = tensors(module(*args, **kwargs))
    diff = [o for o in out if o.requires_grad and o.is_floating_point()]
    if diff:
        sum((o * torch.linspace(0.5, 1.5, o.numel(), device=o.device).view(o.shape)).sum() for o in diff).backward()
    leaves = [t for t in tensors(list(args)) + tensors(kwargs) if t.is_leaf]
    return [o.detach().cpu() for o in out], [t.grad.cpu() for t in list(module.parameters()) + leaves if t.grad is not None]


@pytest.mark.parametrize("info", module_db, ids=lambda m: m.name)
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_module(info, training):
    if training and info.name in RANDOM:
        pytest.skip("random in training mode")
    if torch.float32 not in info.dtypes:
        pytest.skip("no float32")
    inputs = info.module_inputs_func(info, device="cpu", dtype=torch.float32, requires_grad=True, training=training)
    checked = 0
    for k, mi in enumerate(inputs):
        if mi.forward_input is None:
            continue
        torch.manual_seed(k)
        m = info.module_cls(*mi.constructor_input.args, **mi.constructor_input.kwargs)
        m = m.float().train(training)
        if info.name == "nn.CTCLoss":
            m = NormalizedCTC(m)
        d = move(m, D).train(training)
        args, kwargs = mi.forward_input.args, mi.forward_input.kwargs
        if "Lazy" in info.name:
            # Weights are drawn at the first call: use the same ones.
            with torch.no_grad():
                m(*move(args, "cpu"), **move(kwargs, "cpu"))
                d(*move(args, D), **move(kwargs, D))
            d.load_state_dict(m.state_dict())
        try:
            ref, gref = run(m, move(args, "cpu"), move(kwargs, "cpu"))
        except Exception:  # noqa: BLE001, S112 - unsupported on the CPU
            continue
        out, grads = run(d, move(args, D), move(kwargs, D))
        assert len(out) == len(ref) and len(grads) == len(gref), f"input {k}: {mi.desc}"
        for a, b in zip(out + grads, ref + gref):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4, equal_nan=True, msg=lambda s: f"input {k} ({mi.desc}): {s}")
        checked += 1
    if not checked:
        pytest.skip("nothing runs on the CPU")
