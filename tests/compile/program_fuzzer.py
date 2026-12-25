"""Random programs as Python source, for differential fuzzing of the compiler.

Program(seed, dynamic, grad) draws statements from TEMPLATES and keeps those
that run on the CPU for every one of its size assignments, so shapes and
dtypes need no model. Inputs come in several dtypes and as views (transposed,
strided, offset); programs mix tensors with sizes, Python numbers and
zero-dim CPU tensors, mutate inputs, and index with computed indices.

check(program) compiles and compares outputs, gradients and mutated inputs
with the CPU, with tolerances widened where the CPU result itself moves
under tiny perturbations of the inputs. Command line, for long runs:

    python tests/compile/program_fuzzer.py START END [STEP]

prints a minimized program per failure. "UPSTREAM" lines fail the same way
with Inductor on the CPU (mostly half-precision intermediates kept in
float32, then rounded to integers).
"""

import copy
import math
import random
import sys
import time

import torch
import torch.nn.functional as F

SIZES = [1, 2, 3, 5, 8, 16, 17, 31, 64, 65]
FLOATS = [torch.float32, torch.float32, torch.float32, torch.float16, torch.bfloat16]
INTS = [torch.int64, torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8]
HALF = (torch.float16, torch.bfloat16)
GLOBALS = {"torch": torch, "F": F, "math": math}

# Placeholders: {x} {y} float tensors, {i} {j} integer ones, {b} {c} boolean,
# {z} {w} any; {dx} {di} {db} {dz} a dimension of x / i / b / z; {s} {t}
# scalars; {ix} {iz} indices valid for dimension dx / dz of x / z, {i0} for
# dimension 0 of z. "V" is the statement's own variable (in-place templates).
TEMPLATES = {
    "unary": (5, """
        torch.tanh({x}) | torch.exp({x}.clamp(-5, 5)) | torch.sigmoid({x}) | {x}.abs().sqrt() | F.gelu({x}) | torch.floor({x})
        torch.round({x}) | torch.sign({x}) | torch.sin({x}) | torch.log1p({x}.abs()) | torch.rsqrt({x}.abs() + 1) | {x} * {x}
        torch.trunc({x} * 3) | torch.frac({x}) | torch.erf({x}) | F.silu({x}) | F.hardswish({x}) | F.softplus({x})
        F.leaky_relu({x}, 0.1) | torch.expm1({x}.clamp(-3, 3)) | -{x} | torch.atan({x}) | F.elu({x}) | {x}.nan_to_num(0.25)
        torch.round({x}, decimals=1) | {x}.pow(3).clamp(-9, 9) | torch.sinc({x}) | torch.logit(torch.sigmoid({x}), eps=1e-3)"""),
    "binary": (6, """
        {x} + {y} | {x} - {y} | {x} * {y} | {x} / ({y}.abs() + 0.5) | {x} + {i} | {x} * {b} | {i} * {x}
        torch.maximum({x}, {y}.to({x}.dtype)) | torch.minimum({x}, {y}.to({x}.dtype)) | torch.atan2({x}, {y}.to({x}.dtype))
        torch.remainder({x}, {y}.abs() + 0.5) | torch.fmod({x}, {y}.abs() + 0.5) | torch.hypot({x}, {y}.to({x}.dtype))
        torch.lerp({x}, {y}.to({x}.dtype), 0.3) | torch.addcmul({x}, {y}.to({x}.dtype), {x}, value=0.5)
        ({x}.abs() + 0.1).pow({y}.clamp(-2, 2)) | torch.div({x}, {y}.abs() + 0.5, rounding_mode='floor')
        torch.div({x}, {y}.abs() + 0.5, rounding_mode='trunc') | torch.copysign({x}, {y}.to({x}.dtype))
        torch.logaddexp({x}, {y}.to({x}.dtype)) | torch.add({x}, {y}, alpha=2) | torch.xlogy({x}, {y}.abs() + 0.1)"""),
    "scalar": (5, """
        {z} * {s} | {z} + {s} | {s} - {z} | {z} / ({s} + 1.5) | {s} * {z} + {t} | {z} + ({s} * {t}) | {z} > {s} | {z} == {s}
        torch.where({b}, {z}, {s}) | {x}.clamp(max={n}) | torch.full_like({x}, {n}) | {z}.to({x}.dtype) * ({s} / ({t} + 2))
        torch.where({b}, {s}, {z})"""),
    "int": (5, """
        {i}.abs() | -{i} | ~{i} | {i} * {i} | {i} << 2 | {i} >> 1 | {i} & 5 | {i} ^ 3 | {i}.sign() | {i} * 1103515245 | {i} + 1
        {i} % 7 | {i} // 3 | {i} * (2 ** 33) | {i} // -4 | {i} % -5 | {i} + {j} | {i} - {j} | {i} * {j} | {i} & {j} | {i} ^ {j}
        torch.maximum({i}, {j}) | torch.minimum({i}, {j}) | {i} // ({j}.abs().clamp(max=9) + 1) | {i} % ({j}.abs().clamp(max=9) + 1)
        torch.div({i}, {j}.abs().clamp(max=9) + 1, rounding_mode='trunc') | torch.fmod({i}, {j}.abs().clamp(max=9) + 1)
        {i} << ({j} & 3) | {i} >> ({j} & 3) | {i} / ({j}.abs().clamp(max=9) + 1) | {i} + {b} | ({i}.to(torch.uint8) + 200) > 100
        ({i}.to(torch.int8) * 50) // 3 | ({i}.to(torch.int8) + 100).long()"""),
    "compare": (3, "{x} < {y} | {x} >= {y} | {i} <= {j} | {i} == {j} | {z} > {w} | {z} != {w} | {b} < {c}"),
    "bool": (2, """
        {b} & {c} | {b} ^ {c} | ~{b} | torch.logical_and({b}, {i}) | {b}.any({db}, keepdim=True) | {b}.all({db}) | {b}.sum({db}, keepdim=True)
        {b}.cumsum({db}) | torch.isnan({x} / {y}) | {b}.float().mean({db}) | torch.isfinite({x} / {y})"""),
    "where": (3, """
        torch.where({b}, {x}, {y}) | torch.where({b}, {i}, {j}) | torch.where({b}, {z}, {w}) | {z}.masked_fill({b}, -2)
        torch.where({x} > {y}, {x}, 0)"""),
    "cast": (5, " | ".join("{z}.to(torch.%s)" % t for t in (
        "float32 float32 float16 bfloat16 int64 int32 bool int8 uint8 int16").split())),
    "reduce": (7, """
        {x}.sum({dx}, keepdim=True) | {x} - {x}.mean({dx}, keepdim=True) | {x} * {x}.amax({dx}, keepdim=True) | {x}.amin({dx})
        {x} / ({x}.var({dx}, keepdim=True, unbiased=False) + 1) | torch.logsumexp({x}, {dx}, keepdim=True) | {x}.std({dx}, unbiased=False)
        {x} - {x}.argmax({dx}, keepdim=True) | {x}.argmin({dx}) | {x}.max({dx}).values | {x}.min({dx}, keepdim=True)[1]
        ({x} * 0.3 + 1).prod({dx}, keepdim=True) | {x} + {x}.sum() | {x}.mean() | {x}.max() | {x} * {x}.norm(dim={dx}, keepdim=True)
        {x}.aminmax(dim={dx})[0] | {x}.sum((0, -1), keepdim=True) | torch.count_nonzero({x} > 0, {dx}) | {i}.sum({di}, keepdim=True)
        {i}.amax({di}, keepdim=True) | {i}.amin({di}) | {i}.argmax({di}, keepdim=True) | {i}.sum() * {x} | {i}.prod({di})
        {i}.max({di})[1] | {i}.float().mean({di}, keepdim=True) | {i}.any({di})"""),
    "scan": (2, """
        {x}.cumsum({dx}) | {i}.cumsum({di}) | {x}.cummax({dx})[0] | {x}.cummin({dx})[1] | ({x} * 0.1 + 1).cumprod({dx})
        torch.logcumsumexp({x}, {dx}) | torch.diff({i}, dim={di}) | {x}.flip({dx}).cumsum({dx}).flip({dx})"""),
    "join": (3, """
        torch.cat([{z}, {w}], {dz}) | torch.cat([{x}, {y}, {x}], {dx}) | torch.stack([{z}, {w}], {dz}) | torch.stack([{x}, {y}]).sum(0)
        torch.cat([{z}.narrow({dz}, 0, 1), {w}], {dz}) | torch.cat([{x} * 2, {y} + 1], {dx}) | torch.cat([{z}, {z}.new_zeros({z}.shape)], {dz})"""),
    "split": (2, """
        {z}.chunk(2, {dz})[0] | {z}.chunk(3, {dz})[-1] | torch.tensor_split({z}, 2, {dz})[1] | {z}.unbind({dz})[-1]
        {z}.split(({z}.shape[{dz}] + 1) // 2, {dz})[0] | sum({z}.chunk(2, {dz})[::-1])"""),
    "pad": (2, """
        F.pad({z}, (1, 2)) | F.pad({x}, (0, 1), value=3) | F.pad({i}, (-1, 2)) | F.pad({x}, (1, 0, 0, 1), value=1) | F.pad({b}, (1, 1))
        F.pad({x}, (1, 1), mode='replicate') | F.pad({x}, (1, 1), mode='reflect') | F.pad({x}, (1, 0), mode='circular')"""),
    "index": (5, """
        {z}[{i0}] | {z}.index_select({dz}, {iz}.flatten()[:7]) | torch.gather({z}, {dz}, {iz}) | torch.gather({x}, {dx}, {ix}.expand_as({x}))
        torch.take_along_dim({z}, {iz}, {dz}) | {z}[{i0} - {z}.shape[0]] | torch.take({z}, {i}.long().abs() % {z}.numel()) | {z}[{i0}, 0]
        {z}[torch.arange({z}.shape[0], device={z}.device), {z}.shape[1] - 1] | {z}[:, {i}.long().flatten()[:3].abs() % {z}.shape[1]]"""),
    "scatter": (4, """
        {z}.scatter_add({dz}, {iz}.expand_as({z}), {w}.to({z}.dtype).expand_as({z})) | {z}.scatter({dz}, {iz}.narrow({dz}, 0, 1), 1)
        {z}.index_add({dz}, {iz}.flatten()[:1], {z}.narrow({dz}, 0, 1) * 2) | {z}.index_put(({i0}.flatten(),), {z}[0] * 2, accumulate=True)
        {z}.index_put((torch.arange({z}.shape[0], device={z}.device).flip(0),), {z} + 1) | {z}.index_fill({dz}, {iz}.flatten()[:2], 2)
        {x}.scatter_reduce({dx}, {ix}.expand_as({x}), {x}, 'amax') | {x}.scatter_reduce({dx}, {ix}.expand_as({x}), {x}, 'mean')
        {x}.scatter_reduce({dx}, {ix}.expand_as({x}), {x}, 'prod') | {z}.slice_scatter({z}.narrow({dz}, 0, 1) * 2, {dz}, 0, 1)
        {z}.select_scatter({z}.select({dz}, 0) * 3, {dz}, -1) | {z}.masked_scatter({b}.expand_as({z}), {w}.to({z}.dtype).expand_as({z}))
        {z}.index_put(({i0},), {w}.to({z}.dtype).sum(), accumulate=True)"""),
    "view": (4, """
        {z}.mT | {z}.flatten() | {z}.unsqueeze({dz}) | {z}.flip({dz}) | {z}.roll(-2, {dz}) | {z}.reshape({z}.shape[0], -1) | {z}.squeeze({dz})
        {z}.permute(*reversed(range({z}.dim()))) | {z}.unsqueeze(0).expand(3, *{z}.shape) | {z}.repeat(2, *([1] * ({z}.dim() - 1)))
        {z}.repeat_interleave(2, {dz}) | {z}.unfold({dz}, 2, 1) | {z}.movedim(0, -1) | {z}.mT.reshape({z}.shape[0], -1) | {z}.diagonal()"""),
    "slice": (4, """
        {z}[::2] | {z}[..., ::3] | {z}[1:] | {z}[..., :-1] | {z}[..., -1:] | {z}[-1] | {z}[..., 0] | {z}[:{z}.shape[0] // 2 + 1] | {z}[None]
        {z}.narrow({dz}, {z}.shape[{dz}] // 2, 1) | {z}[..., 1::2] | {z}[..., {z}.shape[-1] // 3:] | {z}.select({dz}, -1) | {z}[:, -2:]"""),
    "create": (3, """
        torch.arange({nz}, device={z}.device) | torch.arange({nz}, device={z}.device, dtype=torch.float16) * 0.5 | {x}.triu(1) | {x}.tril()
        torch.linspace(-1, 1, {nz}, device={z}.device) | torch.arange(0, {nz} * 2, 2, device={z}.device) | torch.eye({nz}, device={z}.device)
        torch.full(({nz},), {nz} * 0.3, device={z}.device) | torch.arange({nz} * 3, 0, -3, device={z}.device) | torch.tensor({nz}, device={z}.device)
        torch.full((2,), {z}.numel() * 100000007, device={z}.device) | torch.zeros({z}.shape, device={z}.device, dtype=torch.int32)
        torch.arange({nz}, device={z}.device)[None] < torch.arange({nz}, device={z}.device)[:, None]"""),
    "nn": (3, """
        torch.softmax({x}, {dx}) | F.log_softmax({x}, {dx}) | F.layer_norm({x}, {x}.shape[-1:]) | F.normalize({x}, dim={dx}) | F.rms_norm({x}, {x}.shape[-1:])
        F.mse_loss({x}, {y}.to({x}.dtype).expand_as({x})) | F.smooth_l1_loss({x}, torch.zeros_like({x})) | F.one_hot({i}.long().abs() % 5, 5)
        F.interpolate({x}.reshape(1, 1, -1).float(), scale_factor=2) | F.interpolate({x}.reshape(1, 1, -1).float(), size={x}.numel() + 3, mode='linear')
        F.avg_pool1d({x}.reshape(1, 1, -1), 2, 1, padding=1) | F.max_pool1d({x}.reshape(1, 1, -1), 3, 2, padding=1)
        F.conv1d({x}.float().reshape(1, 1, -1), torch.ones(1, 1, 3, device={x}.device), padding=1)"""),
    "sort": (1, """
        {x}.sort({dx})[0] | {x}.topk(1, {dx})[0] | {x}.sort(dim={dx}, descending=True, stable=True)[1] | {x}.median({dx})[0] | {i}.sort(0)[0]
        torch.searchsorted({x}.float().flatten().sort()[0], {y}.float())"""),
    "matmul": (1, """
        {x} @ {y}.to({x}.dtype).mT | {x}.mT @ {x} | {x} @ {x}[..., 0, :] | torch.einsum('...i,...i->...', {x}, {y}.to({x}.dtype))
        torch.outer({x}.flatten()[:9], {y}.flatten()[:8].to({x}.dtype))"""),
    "misc": (2, """
        ({x} * 100).to(torch.int64) % 11 | torch.clamp({x}, {y}.amin().to({x}.dtype), {y}.amax().to({x}.dtype)) | torch.trapezoid({x}, dim={dx})
        {x}.view(torch.int32 if {x}.dtype == torch.float32 else torch.int16) | torch.polar({x}.float().abs(), {x}.float()).real
        torch.isin({i}, torch.tensor([1, 2, -3], device={i}.device)) | {x} * (1.0 if {x}.shape[0] > 4 else 2.0)"""),
    # Mutations of a clone, or ({z} itself) of an input or an earlier value.
    "inplace": (4, " | ".join("{src}; " + m for m in """
        V.add_({w}) | V[..., 0] = 2.5 | V[0] = V[-1] | V[-1:].mul_(2) | V[..., 1:] += 1 | V.copy_({w}) | V[{b}] = 1 | V.masked_fill_({b}, 0)
        V[::2] = V[::2] * 2 | V.transpose(0, -1)[0].fill_(3) | V[{i}.long().flatten()[:2].abs() % V.shape[0]] = 2 | V.view(-1)[-1] = 5
        V.scatter_add_({dz}, ({i}.long().abs() % V.shape[{dz}]).expand_as(V), V.clone()) | V.clamp_(0, 2) | V.cumsum_({dz}) | V.squeeze_(); V.mul_(2)
        V.index_put_(({i}.long().flatten().abs() % V.shape[0],), V[0].clone(), accumulate=True) | V.triu_()""".replace("\n", " | ").split(" | ")
        if m.strip())),
}
TEMPLATES = {k: (n, [t.strip() for line in text.split("\n") for t in line.split(" | ") if t.strip()]) for k, (n, text) in TEMPLATES.items()}


class _Slots(dict):
    """Fills placeholders at first use, consistently within a statement."""

    def __init__(self, rng, values, grad):
        super().__init__()
        self.rng, self.grad = rng, grad
        tensors = {n: v for n, v in values.items() if isinstance(v, torch.Tensor) and n[0] in "xv"}
        self.dims = {n: v.dim() for n, v in tensors.items()}
        self.any = list(tensors)
        self.floats = [n for n, v in tensors.items() if v.is_floating_point() and v.dim()] or self.any
        self.bools = [n for n, v in tensors.items() if v.dtype == torch.bool and v.dim()]
        self.ints = [n for n, v in tensors.items() if not v.is_floating_point() and v.dtype != torch.bool and v.dim()]

    def pick(self, names):
        return self.rng.choice(names[-4:] if self.rng.random() < 0.6 else names)

    def scalar(self, tensors=True):
        v = self.pick(self.any)
        n = f"{v}.shape[{self.axis(v)}]"
        r = ["0.5", "2", "-1.25", "0", n, f"(1.0 / {n})", f"math.sqrt({n})", f"({n} // 2)", f"({n} * 0.37)", f"({n} ** -0.5)", f"({n} % 3)",
             f"{v}.numel()", "n", "s", "n * 3", "(n // 2)", "(n % 3)", f"({v}.numel() * n)", "(n * n)", "(s / 3)", "max(n, 2)", f"min(n, {n})"]
        return self.rng.choice(r + ["c0", "c1", "c0 * 2"] * tensors)

    def axis(self, name):
        k = self.dims.get(name, 1)
        return self.rng.choice([-1, 0, self.rng.randrange(k)]) if k else 0

    def __missing__(self, key):
        r = self.rng
        if key in "xy":
            v = self.pick(self.floats)
        elif key in "zw":
            v = self.pick(self.any)
        elif key in "ij":
            v = self.pick(self.ints) if self.ints else f"({self['x']} * 3).long()"
        elif key in "bc":
            v = self.pick(self.bools) if self.bools else f"({self['x']} > 0.1)"
        elif key in ("s", "t", "n"):
            v = self.scalar(tensors=key != "n")
        elif key in ("dx", "di", "db", "dz"):
            v = self.axis(self[key[1]])
        elif key == "nz":
            v = f"{self['z']}.shape[{self['dz']}]"
        elif key in ("ix", "iz"):
            v = f"({self['i']}.long().abs() % {self[key[1]]}.shape[{self['d' + key[1]]}])"
        elif key == "i0":
            v = f"({self['i']}.long().abs() % {self['z']}.shape[0])"
        else:  # src
            mutate = self["z"][0] == "x" and not self.grad and r.random() < 0.5
            v = self["z"] + ("" if mutate else ".clone()")
        self[key] = v
        return v


class Program:
    def __init__(self, seed, dynamic=False, grad=False):
        r = random.Random(seed)
        self.seed, self.dynamic, self.grad = seed, dynamic, grad
        # (Dimensions of size 1 are specialized in the first trace.)
        self.sizes = [{d: r.choice(SIZES[1:] if dynamic and k == 0 else SIZES) for d in "ABC"} | {"1": 1} for k in range(3 if dynamic else 1)]
        self.inputs = []
        for k in range(r.randint(1, 3)):
            shape = r.choice(["B", "AB", "AB", "AB", "BA", "AA", "A1", "1B", "CAB", "BAB", "1BA"])
            dtype = r.choice(FLOATS) if k == 0 or r.random() < 0.5 else r.choice([*INTS, torch.bool])
            self.inputs.append((shape, dtype, r.choice(["plain", "plain", "plain", "transposed", "strided", "offset"])))
        self.scalars = round(r.uniform(-3, 3), 2), r.randint(-3, 5)
        self.mode = r.choice([None, None, "reduce-overhead", "max-autotune"])
        self.lines = []
        kinds, weights = list(TEMPLATES), [n for n, _ in TEMPLATES.values()]
        envs = self._replay()
        target = r.randint(2, 9)
        for _ in range(400):
            if len(self.lines) == target:
                break
            template = r.choice(TEMPLATES[r.choices(kinds, weights)[0]][1])
            name = f"v{len(self.lines)}"
            line = f"{name} = " + template.replace("V", name).format_map(_Slots(r, envs[0], grad))
            values = [self._try(line, name, env) for env in envs]
            if all(v is not None for v in values) and len({(v.dtype, v.dim()) for v in values}) == 1:
                self.lines.append(line)
            elif ";" in line:
                envs = self._replay()  # may have mutated earlier values
            else:
                for env in envs:
                    env.pop(name, None)
        names = [f"v{i}" for i in range(len(self.lines))]
        self.outputs = sorted({names[-1], *r.sample(names, r.randint(0, min(2, len(names))))})

    @staticmethod
    def _try(line, name, env):
        try:
            exec(line, GLOBALS, env)
        except Exception:
            return None
        v = env[name]
        if not isinstance(v, torch.Tensor) or not 0 < v.numel() <= 70000 or v.dim() > 4 or v.is_complex() or v.dtype == torch.float64:
            return None
        return v if not v.is_floating_point() or v.abs().max() <= 1e4 else None  # (NaN: also no)

    def _replay(self):
        envs = []
        for k in range(len(self.sizes)):
            names = [f"x{i}" for i in range(len(self.inputs))] + ["c0", "c1", "n", "s"]
            env = dict(zip(names, (*self.views(self.bases(k)), *self.extra(k))))
            for line in self.lines:
                exec(line, GLOBALS, env)
            envs.append(env)
        return envs

    def bases(self, k, noise=0):
        g = torch.Generator().manual_seed(self.seed * 7 + k)
        out = []
        for dims, dtype, layout in self.inputs:
            shape = [self.sizes[k][d] for d in dims]
            if layout == "transposed":
                shape.reverse()
            elif layout == "strided":
                shape[-1] *= 2
            elif layout == "offset":
                shape[0] += 1
            if dtype.is_floating_point:
                t = torch.randn(shape, generator=g).to(dtype)
            else:
                t = torch.randint(0 if dtype in (torch.uint8, torch.bool) else -9, 2 if dtype == torch.bool else 10, shape, generator=g).to(dtype)
            out.append(t)
        if noise:
            g.manual_seed(noise)
            out = [t * (1 + 3e-7 * torch.randn(t.shape, generator=g)) if t.dtype == torch.float32 else t for t in out]
        return out

    def views(self, bases):
        layouts = {"plain": lambda t: t, "transposed": lambda t: t.permute(*reversed(range(t.dim()))),
                   "strided": lambda t: t[..., ::2], "offset": lambda t: t[1:]}
        return [layouts[layout](t) for (_, _, layout), t in zip(self.inputs, bases)]

    def extra(self, k):
        """Zero-dim CPU tensors and Python numbers."""
        r = random.Random(self.seed * 31 + 7 * self.sizes[k]["A"] + self.sizes[k]["B"])
        return [*map(torch.tensor, self.scalars), r.choice([2, 3, 5, 7, -4, 11, 1000003, 0, 1, 70001, 3 * 10**9]),
                r.choice([0.5, 1.5, -2.25, 0.1, 3.0, 0.0, 1.0])]

    def source(self):
        args = ", ".join(f"x{i}" for i in range(len(self.inputs)))
        body = "\n    ".join(line for line in self.lines if line)
        return f"def f({args}, c0, c1, n, s):\n    {body}\n    return ({', '.join(self.outputs)},)"

    def function(self):
        env = dict(GLOBALS)
        exec(self.source(), env)
        return env["f"]

    def __repr__(self):
        inputs = [(dims, str(dtype)[6:], layout) for dims, dtype, layout in self.inputs]
        return (f"# seed={self.seed} dynamic={self.dynamic} grad={self.grad} mode={self.mode} sizes={self.sizes}\n# inputs={inputs} "
                f"c0, c1={self.scalars} n, s={[self.extra(k)[2:] for k in range(len(self.sizes))]}\n{self.source()}")


def run(fn, p, k, device, noise=0):
    """(outputs, gradients, inputs after the call), on the CPU."""
    bases = [t.to(device) for t in p.bases(k, noise)]
    xs = p.views(bases)
    if p.grad:
        xs = [x.detach().requires_grad_() if x.is_floating_point() else x for x in xs]
    outs = fn(*xs, *p.extra(k))
    grads = []
    losses = [(o.float() * torch.arange(1.0, o.numel() + 1, device=o.device).remainder(7).view(o.shape)).sum() for o in outs if o.requires_grad]
    if losses:
        grads = torch.autograd.grad(sum(losses), [x for x in xs if x.is_floating_point()], allow_unused=True, materialize_grads=True)
    return [[t.detach().cpu() for t in ts] for ts in (outs, grads, bases)]


def _mismatch(p, actual, expected, perturbed):
    half = any(dtype in HALF for _, dtype, _ in p.inputs) or "float16" in p.source()
    for kind, (what, got, want) in enumerate(zip(("output", "gradient", "input"), actual, expected)):
        assert len(got) == len(want)
        for i, (a, e) in enumerate(zip(got, want)):
            if a.dtype != e.dtype or a.shape != e.shape:
                return f"{what} {i}: {a.dtype} {tuple(a.shape)}, expected {e.dtype} {tuple(e.shape)}"
            others = [q[kind][i] for q in perturbed] if kind < 2 else []
            ad, ed = a.double(), e.double()
            if e.is_floating_point():
                size = 1 + ed.abs().nan_to_num(0, 0, 0)
                noise = torch.zeros_like(ed)
                for o in others:
                    noise = torch.maximum(noise, (o.double() - ed).abs().nan_to_num(1e9))
                tol = (6e-2 if half else 3e-3) * (size + 0.05 * size.max()) + 50 * noise
                bad = ~(((ad - ed).abs() <= tol) | (a == e) | (a.isnan() & e.isnan()) | (noise > 1e-2 * size))
            else:
                bad = a != e
                if any((o != e).any() for o in others):
                    continue
                if half and e.dtype != torch.bool and bad.double().mean() < 0.2:
                    bad &= (ad - ed).abs() > 1 + 0.06 * ed.abs()
                elif half and bad.double().mean() < 0.05:
                    continue
            if bad.any():
                at = tuple(bad.nonzero()[0].tolist())
                return f"{what} {i}: {int(bad.sum())} of {bad.numel()} differ, at {at}: {a[at].item()}, expected {e[at].item()}"
    return None


def check(p, device="webgpu", compiled=True):
    """None if p matches the CPU for all of its sizes, else what went wrong."""
    fn = p.function()
    torch._dynamo.reset()
    cf = torch.compile(fn, dynamic=p.dynamic, mode=p.mode) if compiled else fn
    for k in range(len(p.sizes)):
        try:
            expected = run(fn, p, k, "cpu")
            perturbed = [run(fn, p, k, "cpu", noise) for noise in (1, 2, 3)]
        except Exception:
            return None  # e.g. a gradient PyTorch doesn't have
        try:
            message = _mismatch(p, run(cf, p, k, device), expected, perturbed)
        except Exception as e:
            message = f"raised {type(e).__name__}: {str(e)[:900]}"
        if message:
            return f"sizes[{k}]: {message}"
    return None


def minimize(p, failure, seconds=60):
    """The smallest variant of p found for which failure(p) still reports."""

    def variants(p):
        last = [i for i, line in enumerate(p.lines) if line]
        for i in last[:-1]:
            yield {"lines": p.lines[: i + 1], "outputs": [f"v{i}"]}
        if len(p.outputs) > 1:
            yield from ({"outputs": [o]} for o in p.outputs)
        for i in reversed(last):
            if p.outputs != [f"v{i}"]:
                yield {"lines": [*p.lines[:i], "", *p.lines[i + 1 :]], "outputs": [o for o in p.outputs if o != f"v{i}"]}
        if len(p.sizes) > 1:
            yield from ({"sizes": p.sizes[:k] + p.sizes[k + 1 :]} for k in range(len(p.sizes)))
        elif p.dynamic:
            yield {"dynamic": False}
        if p.mode:
            yield {"mode": None}
        if p.grad:
            yield {"grad": False}
        for i, (dims, dtype, layout) in enumerate(p.inputs):
            if layout != "plain":
                yield {"inputs": [*p.inputs[:i], (dims, dtype, "plain"), *p.inputs[i + 1 :]]}

    stop = time.time() + seconds
    message, smaller = failure(p), True
    while smaller:
        smaller = False
        for change in variants(p):
            if time.time() > stop:
                break
            q = copy.copy(p)
            q.__dict__.update(change)
            try:
                run(q.function(), q, 0, "cpu")
            except Exception:
                continue
            m = failure(q)
            if m and ("raised" in m) == ("raised" in message):
                p, message, smaller = q, m, True
                break
    return p, message


def main():
    import torch_webgpu  # noqa: F401

    def ours(p):
        message = check(p)
        return message if message and check(p, device="cpu") is None else None

    start, count = time.time(), 0
    for seed in range(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1):
        p = from_seed(seed)
        count += 1
        message = check(p)
        if message is None:
            continue
        if ours(p) is None:
            print("UPSTREAM", seed, message[:150].replace("\n", " "), flush=True)
            continue
        p, message = minimize(p, ours)
        kind = "EAGER" if check(p, compiled=False) else "COMPILED"
        print(f"=== {kind} {seed}\n{p}\n--> {message}", flush=True)
    print(f"DONE {count} programs in {time.time() - start:.0f} s", flush=True)


def from_seed(seed):
    """Seeds cycle through static, dynamic, static + grad, dynamic + grad."""
    return Program(seed, dynamic=seed % 2 == 1, grad=seed % 4 >= 2)


if __name__ == "__main__":
    main()
