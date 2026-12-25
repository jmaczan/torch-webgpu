"""Runtime support for Inductor-generated WGSL kernels."""

from __future__ import annotations

import re
import struct
from typing import Any

import torch

from .. import _C

_MAX_GRID = 65535


def _word_atomic_fns(name: str, var: str, dtype: torch.dtype, off: str, add: bool, v: str = "v") -> str:
    """st_<name> (and atomic_add_<name>) for a 32-bit dtype in an atomic binding."""
    ty = "f32" if dtype == torch.float32 else "i32"
    out = f"fn st_{name}(i: u32, v: {ty}) {{ atomicStore(&{var}[{off} + i], bitcast<u32>({v})); }}\n"
    if add:
        if ty == "f32":
            out += (
                f"fn atomic_add_{name}(i: u32, v: f32) {{\n"
                f"    let p = &{var}[{off} + i];\n"
                f"    var old = atomicLoad(p);\n"
                f"    loop {{\n"
                f"        let r = atomicCompareExchangeWeak(p, old, bitcast<u32>(bitcast<f32>(old) + v));\n"
                f"        if (r.exchanged) {{ break; }}\n"
                f"        old = r.old_value;\n"
                f"    }}\n"
                f"}}\n"
            )
        else:
            out += f"fn atomic_add_{name}(i: u32, v: i32) {{ atomicAdd(&{var}[{off} + i], bitcast<u32>(v)); }}\n"
    return out


_HALF_CODEC = {
    torch.float16: ("unpack2x16float({}).x", "f32_to_f16_bits({})"),
    torch.bfloat16: ("bitcast<f32>(({}) << 16u)", "f32_to_bf16_bits({})"),
}


def _narrow_atomic_add_fn(name: str, var: str, dtype: torch.dtype, off: str) -> str:
    """atomic_add_<name> for an 8- or 16-bit integer: a compare-and-swap loop
    on the 32-bit word holding the element."""
    per = 4 // dtype.itemsize
    bits, shift = 32 // per, per.bit_length() - 1
    mask = f"{(1 << bits) - 1}u"
    return (
        f"fn atomic_add_{name}(i: u32, v: i32) {{\n"
        f"    let e = {off} + i;\n"
        f"    let p = &{var}[e >> {shift}u];\n"
        f"    let sh = (e & {per - 1}u) * {bits}u;\n"
        f"    var old = atomicLoad(p);\n"
        f"    loop {{\n"
        f"        let x = ((old >> sh) + bitcast<u32>(v)) & {mask};\n"
        f"        let r = atomicCompareExchangeWeak(p, old, (old & ~({mask} << sh)) | (x << sh));\n"
        f"        if (r.exchanged) {{ break; }}\n"
        f"        old = r.old_value;\n"
        f"    }}\n"
        f"}}\n"
    )


def _half_atomic_add_fn(name: str, var: str, dtype: torch.dtype, off: str) -> str:
    """atomic_add_<name> for a 16-bit float: a compare-and-swap loop on the
    32-bit word holding the element."""
    dec, enc = _HALF_CODEC[dtype]
    return (
        f"fn atomic_add_{name}(i: u32, v: f32) {{\n"
        f"    let e = {off} + i;\n"
        f"    let p = &{var}[e >> 1u];\n"
        f"    let sh = (e & 1u) * 16u;\n"
        f"    var old = atomicLoad(p);\n"
        f"    loop {{\n"
        f"        let h = {enc.format(dec.format('(old >> sh) & 0xffffu') + ' + v')} & 0xffffu;\n"
        f"        let r = atomicCompareExchangeWeak(p, old, (old & ~(0xffffu << sh)) | (h << sh));\n"
        f"        if (r.exchanged) {{ break; }}\n"
        f"        old = r.old_value;\n"
        f"    }}\n"
        f"}}\n"
    )


def _i64_atomic_fns(name: str, var: str, off: str, add: bool) -> str:
    """st_ / atomic_add_ for int64 (two words) in an atomic binding. The add
    carries from the low word: each low-word add that wraps contributes its
    carry to the high word, so concurrent adds sum exactly."""
    out = (
        f"fn st_{name}(i: u32, v: i64) {{\n"
        f"    atomicStore(&{var}[({off} + i) * 2u], v.x);\n"
        f"    atomicStore(&{var}[({off} + i) * 2u + 1u], v.y);\n"
        f"}}\n"
    )
    if add:
        out += (
            f"fn atomic_add_{name}(i: u32, v: i64) {{\n"
            f"    let e = ({off} + i) * 2u;\n"
            f"    let old = atomicAdd(&{var}[e], v.x);\n"
            f"    let carry = select(0u, 1u, old + v.x < old);\n"
            f"    atomicAdd(&{var}[e + 1u], v.y + carry);\n"
            f"}}\n"
        )
    return out


def _bool_atomic_fns(name: str, var: str, off: str) -> str:
    """atomic_add_ for bool (accumulating booleans is a logical or)."""
    return (
        f"fn atomic_add_{name}(i: u32, v: bool) {{\n"
        f"    let e = {off} + i;\n"
        f"    if (v) {{ atomicOr(&{var}[e >> 2u], 1u << ((e & 3u) * 8u)); }}\n"
        f"}}\n"
    )


_CT = {torch.float32: "f32", torch.float16: "f32", torch.bfloat16: "f32", torch.bool: "bool", torch.int64: "i64"}


# Uniform constants every kernel gets (P.k): NaN bits, +Inf bits, 0, 0.
KERNEL_CONSTANTS = [0x7FC00000, 0x7F800000, 0, 0]


def buffer_declarations(buffers, mapping, error_flag: bool, nparams: int) -> str:
    """WGSL bindings, uniform block and ld_/st_ helpers for tensors
    `buffers` = [(name, dtype, written, atomic_add)] bound per `mapping`
    (tensor index -> binding index)."""
    nb = max(mapping, default=-1) + 1
    written = [False] * nb
    atomic = [False] * nb
    for (name, dtype, w, add), b in zip(buffers, mapping):
        if w:
            written[b] = True
            if dtype.itemsize < 4 or add:
                atomic[b] = True
    s = []
    n = max(1, len(buffers))
    s.append("struct Params {")
    s.append(f"    offs: array<vec4<u32>, {(n + 3) // 4}>,")
    if nparams:
        s.append(f"    v: array<vec4<u32>, {(nparams + 3) // 4}>,")
    s.append("    k: vec4<u32>,  // KERNEL_CONSTANTS")
    s.append("};")
    for b in range(nb):
        mode = "read_write" if written[b] else "read"
        elem = "atomic<u32>" if atomic[b] else "u32"
        s.append(f"@group(0) @binding({b}) var<storage, {mode}> bind{b}: array<{elem}>;")
    nbind = nb
    if error_flag:
        s.append(f"@group(0) @binding({nbind}) var<storage, read_write> err_flag: array<atomic<u32>>;")
        nbind += 1
    s.append(f"@group(0) @binding({nbind}) var<uniform> P: Params;")
    # NVIDIA's compiler (615.78) can give two float stores the same register:
    # after `t = select(a, b * c, m)`, storing a and t wrote t to both. Values
    # it can't trace (opq) are safe.
    several = sum(w and dtype == torch.float32 for _, dtype, w, _ in buffers) > 1
    for i, ((name, dtype, w, add), b) in enumerate(zip(buffers, mapping)):
        v = "opq(v)" if several and dtype == torch.float32 else "v"
        var = f"bind{b}"
        off = f"P.offs[{i // 4}][{i % 4}]"
        ty = _CT.get(dtype, "i32")
        s.append(_C._wgsl_load_fn(f"raw_ld_{name}", var, dtype, atomic[b]))
        s.append(f"fn ld_{name}(i: u32) -> {ty} {{ return raw_ld_{name}({off} + i); }}")
        if w:
            if atomic[b] and dtype == torch.int64:
                s.append(_i64_atomic_fns(name, var, off, add))
            elif atomic[b] and dtype.itemsize == 4:
                s.append(_word_atomic_fns(name, var, dtype, off, add, v))
            else:
                s.append(_C._wgsl_store_fn(f"raw_st_{name}", var, dtype))
                s.append(f"fn st_{name}(i: u32, v: {ty}) {{ raw_st_{name}({off} + i, {v}); }}")
                if add and dtype == torch.bool:
                    s.append(_bool_atomic_fns(name, var, off))
                elif add and not dtype.is_floating_point:
                    s.append(_narrow_atomic_add_fn(name, var, dtype, off))
                elif add:
                    s.append(_half_atomic_add_fn(name, var, dtype, off))
    return "\n".join(s) + "\n"


def i64_param(v: Any) -> tuple[int, int]:
    """Uniform words of an int64 computed from sizes."""
    v = int(v)
    return v & 0xFFFFFFFF, (v >> 32) & 0xFFFFFFFF


def f32_param(v: Any) -> tuple[int]:
    """Uniform word of a float computed from sizes."""
    try:
        return struct.unpack("I", struct.pack("f", v))
    except OverflowError:
        return (0x7F800000 if v > 0 else 0xFF800000,)


# A function on one line, or up to the first closing brace in column 0.
_FN = re.compile(r"^fn (\w+)\((?:[^\n]*\}$|.*?^\}$)", re.M | re.S)
_WORD = re.compile(r"\w+")


def strip_unused_functions(source: str) -> str:
    """Kernels embed the whole math library; the shader compiler would parse
    and check all of it."""
    head, entry, body = source.partition("@compute")
    fns = {m[1]: m for m in _FN.finditer(head)}
    live: set[str] = set()
    words = set(_WORD.findall(body))
    while new := (words & fns.keys()) - live:
        live |= new
        words = {w for n in new for w in _WORD.findall(fns[n][0])}
    out, pos = [], 0
    for name, m in fns.items():
        if name not in live:
            out.append(head[pos:m.start()])
            pos = m.end()
    out.append(head[pos:])
    return "".join(out) + entry + body


class WGSLKernelRunner:
    """A compiled WGSL kernel. Called with (tensors, params, xnumel): tensors
    are bound in order, params are 32-bit integer uniforms, and xnumel
    elements of the x range are covered `block` per workgroup.

    `source` contains the marker //@BUFFERS@ where buffer declarations go;
    they depend on which tensors share a device buffer, so a variant is
    compiled per aliasing pattern (the common one: none)."""

    __slots__ = ("name", "source", "buffers", "nparams", "block", "error_flag", "kid", "variants")

    def __init__(self, name: str, source: str, buffers, nparams: int, block: int, error_flag: bool = False) -> None:
        self.name = name
        self.source = source
        # float64 CPU scalars are staged as float32 (see _launch_slow).
        self.buffers = [(n, torch.float32 if d == "float64" else getattr(torch, d), w, a) for n, d, w, a in buffers]
        self.nparams = nparams
        self.block = block
        self.error_flag = error_flag
        self.variants: dict[tuple[int, ...], int] = {}
        self.kid = self._compile(tuple(range(len(self.buffers))))

    def _compile(self, mapping: tuple[int, ...]) -> int:
        kid = self.variants.get(mapping)
        if kid is None:
            decls = buffer_declarations(self.buffers, mapping, self.error_flag, self.nparams)
            kid = _C._wgsl_compile(strip_unused_functions(self.source.replace("//@BUFFERS@", decls)), self.name)
            self.variants[mapping] = kid
        return kid

    def __call__(self, tensors, params, xnumel: int) -> None:
        # Common case in one C++ call; aliasing and CPU scalars go the slow way.
        rc = _C._wgsl_run(self.kid, tensors, params, xnumel, self.block, self.error_flag)
        if rc:
            self._launch_slow(tensors, params, xnumel)

    def _launch_slow(self, tensors, params, xnumel: int) -> None:
        nwg = -(-int(xnumel) // self.block)
        if nwg <= 0:
            return
        gx = min(nwg, _MAX_GRID)
        grid = (gx, -(-nwg // gx), 1)
        params = [int(p) for p in params]
        params += [0] * (-len(params) % 4) + KERNEL_CONSTANTS
        # Inductor feeds zero-dim CPU tensors (e.g. optimizer step counts)
        # to device kernels. Stage them on the device; written ones are
        # copied back after the launch.
        staged = None
        for i, t in enumerate(tensors):
            if t.device.type != "webgpu":
                if staged is None:
                    tensors = list(tensors)
                    staged = []
                tensors[i] = t.to("webgpu", torch.float32 if t.dtype == torch.float64 else t.dtype)
                if self.buffers[i][2]:
                    staged.append((t, tensors[i]))
        if not _C._wgsl_launch(self.kid, tensors, params, grid, self.error_flag, False):
            kid = self._compile(tuple(_C._wgsl_binding_map(tensors)))
            _C._wgsl_launch(kid, tensors, params, grid, self.error_flag, True)
        if staged:
            for cpu, dev in staged:
                cpu.copy_(dev)
