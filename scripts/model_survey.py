"""Runs tiny, randomly initialized versions of every Hugging Face transformers
architecture on webgpu and compares with the CPU: forward, gradients and
(with --compile) torch.compile. Needs no downloads.

    python scripts/model_survey.py [--shard 0/4] [--compile] [--json out.json] [names...]

Architectures that don't run on the CPU with the shrunken configuration are
reported as "skip".
"""

import argparse
import copy
import json
import os
import signal
import sys
import time
import warnings

os.environ.setdefault("TORCH_WEBGPU_FALLBACK_WARN", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

import torch  # noqa: E402
import torch_webgpu  # noqa: E402
import transformers  # noqa: E402
from transformers.models.auto.configuration_auto import CONFIG_MAPPING  # noqa: E402
from transformers.models.auto.modeling_auto import MODEL_MAPPING  # noqa: E402

transformers.logging.set_verbosity_error()

# Applied where the configuration has the attribute with a value of the same
# kind; sub-configurations are shrunk recursively.
SMALL = {
    "vocab_size": 128, "hidden_size": 32, "d_model": 32, "n_embd": 32, "embed_dim": 32, "dim": 32, "embedding_size": 32,
    "word_embed_proj_dim": 32, "hidden_dim": 32, "intermediate_size": 48, "ffn_dim": 48, "d_ff": 48, "d_inner": 48, "n_inner": 48,
    "encoder_ffn_dim": 48, "decoder_ffn_dim": 48, "num_hidden_layers": 2, "n_layer": 2, "n_layers": 2, "num_layers": 2,
    "encoder_layers": 2, "decoder_layers": 2, "num_decoder_layers": 2, "num_encoder_layers": 2, "num_attention_heads": 4, "n_head": 4,
    "n_heads": 4, "num_heads": 4, "encoder_attention_heads": 4, "decoder_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
    "d_kv": 8, "max_position_embeddings": 128, "n_positions": 128, "image_size": 32, "patch_size": 8, "num_experts": 4,
    "num_local_experts": 4, "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 24, "projection_dim": 32,
    "first_k_dense_replace": 1, "q_lora_rank": 8, "kv_lora_rank": 8, "state_size": 8, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
    "decoder_start_token_id": 1,
}


# Gentler settings for architectures the full set breaks: fewer layers and a
# small vocabulary only.
LAYERS = {k: v for k, v in SMALL.items() if "layer" in k or k.endswith("_id") or k == "vocab_size"}


def shrink(cfg, small, depth=0):
    for k, v in small.items():
        old = getattr(cfg, k, None)
        if isinstance(old, int) and not isinstance(old, bool) and (old > v or k.endswith("_id")):
            try:
                setattr(cfg, k, v)
            except Exception:  # noqa: BLE001 - read-only aliases
                pass
    lt = getattr(cfg, "layer_types", None)
    if isinstance(lt, (list, tuple)):
        n = getattr(cfg, "num_hidden_layers", 2)
        kinds = list(dict.fromkeys(lt))
        cfg.layer_types = (kinds * n)[:n]
    for v in list(vars(cfg).values()):
        if isinstance(v, transformers.PretrainedConfig) and depth < 3:
            shrink(v, small, depth + 1)
    return cfg


def make_inputs(model, cfg):
    """Inputs for the model's main input name(s)."""
    ids = torch.randint(3, 100, (2, 12))
    text = getattr(cfg, "text_config", cfg)
    vision = getattr(cfg, "vision_config", cfg)
    size = getattr(vision, "image_size", 32)
    size = size if isinstance(size, int) else size[0]
    ch = getattr(vision, "num_channels", 3)
    ch = ch if isinstance(ch, int) else 3
    main = model.main_input_name
    import inspect
    params = inspect.signature(model.forward).parameters
    out = {}
    if main == "pixel_values" or ("pixel_values" in params and "input_ids" in params and type(cfg).__name__.startswith(("CLIP", "Siglip", "Align", "Alt", "Chinese"))):
        out["pixel_values"] = torch.randn(2, ch, size, size)
    if main == "input_values":
        out["input_values"] = torch.randn(2, 4000)
    if main == "input_features":
        bins = getattr(cfg, "num_mel_bins", getattr(cfg, "input_feat_per_channel", 80))
        frames = 2 * getattr(cfg, "max_source_positions", 64) if type(cfg).__name__.startswith("Whisper") else 64
        out["input_features"] = torch.randn(2, bins, frames) if type(cfg).__name__.startswith("Whisper") else torch.randn(2, frames, bins)
    if main == "input_ids" or (not out) or ("pixel_values" in out and "input_ids" in params):
        out["input_ids"] = ids % max(4, getattr(text, "vocab_size", 100))
        if "attention_mask" in params:
            m = torch.ones(2, 12, dtype=torch.long)
            m[1, 8:] = 0
            out["attention_mask"] = m
    if "decoder_input_ids" in params:
        out["decoder_input_ids"] = ids[:, :6]
    return out


def tensors(x, out=None):
    out = [] if out is None else out
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif isinstance(x, dict):
        for v in x.values():
            tensors(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            tensors(v, out)
    return out


def worst(a, b):
    """Largest error relative to each tensor's magnitude. Tensors far smaller
    than the largest one (gradients that cancel out) are mostly rounding."""
    if len(a) != len(b):
        return float("inf")
    w = 0.0
    fl = [y.abs().max().item() for y in b if y.numel() and y.is_floating_point() and y.isfinite().all()]
    floor = 1e-3 * max(fl, default=0.0) + 1e-3
    for x, y in zip(a, b):
        if x.shape != y.shape:
            return float("inf")
        if x.numel() == 0:
            continue
        if not (x.is_floating_point() or x.is_complex()):
            w = max(w, 0.0 if torch.equal(x, y) else float("inf"))
            continue
        x, y = x.double().nan_to_num(7.0, 9.0, -9.0), y.double().nan_to_num(7.0, 9.0, -9.0)
        w = max(w, ((x - y).abs().max() / (y.abs().max() + floor)).item())
    return w


def run(model, inputs, backward, seed=0):
    torch.manual_seed(seed)
    model.zero_grad(set_to_none=True)
    out = tensors(dict(model(**inputs)))
    fl = [t for t in out if t.is_floating_point() and t.requires_grad]
    grads = []
    if backward and fl:
        sum(t.float().square().mean() for t in fl).backward()
        grads = [p.grad.detach().cpu() for p in model.parameters() if p.grad is not None]
    return [t.detach().cpu() for t in out], grads


class Timeout(Exception):
    pass


def build(name, small):
    """(model, inputs, cpu outputs, cpu gradients); raises if the CPU can't."""
    cfg = shrink(CONFIG_MAPPING[name](), small)
    for attr in ("use_cache", "output_router_logits"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, False)
    cls = MODEL_MAPPING[type(cfg)]
    cls = cls[0] if isinstance(cls, (list, tuple)) else cls
    with torch.device("meta"):
        n = sum(p.numel() for p in cls(copy.deepcopy(cfg)).parameters())
    if n > 40e6:
        raise ValueError(f"{n / 1e6:.0f}M parameters")
    torch.manual_seed(0)
    model = cls(cfg).eval()
    with torch.no_grad():  # break ties from constant initial values (e.g. routers)
        for p in model.parameters():
            if p.is_floating_point():
                p.add_(torch.randn_like(p) * 0.01)
    inputs = make_inputs(model, cfg)
    pristine = copy.deepcopy(model)  # some models keep (non-leaf) state
    ref, gref = run(model, inputs, True)
    for seed in (0, 1):
        if worst(run(model, inputs, True, seed)[0], ref) > 0:
            raise ValueError("random outputs")
    return pristine, inputs, ref, gref


def survey(name, do_compile):
    r = {"name": name}
    why = []
    for small in (SMALL, LAYERS, {}):
        try:
            model, inputs, ref, gref = build(name, small)
            break
        except Timeout:
            return {**r, "status": "skip", "why": "timeout on the CPU"}
        except Exception as e:  # noqa: BLE001
            why.append(f"{type(e).__name__}: {str(e)[:150]}")
    else:
        return {**r, "status": "skip", "why": " | ".join(why)}
    before = set(torch_webgpu._C._fallback_ops())
    stage = "to"
    try:
        dev = model.to("webgpu")
        din = {k: v.to("webgpu") for k, v in inputs.items()}
        stage = "forward/backward"
        out, grads = run(dev, din, True)
        r["err"], r["grad_err"] = worst(out, ref), worst(grads, gref)
        r["fallback"] = sorted(set(torch_webgpu._C._fallback_ops()) - before)
        if do_compile:
            stage = "compile"
            dev.forward = torch.compile(dev.forward)
            out, grads = run(dev, din, True)
            r["c_err"], r["c_grad_err"] = worst(out, ref), worst(grads, gref)
        bad = max(r["err"], r["grad_err"] / 10, r.get("c_err", 0), r.get("c_grad_err", 0) / 10) > 1e-3
        r["status"] = "mismatch" if bad else "ok"
    except Timeout:
        r.update(status="timeout", why=stage)
    except Exception as e:  # noqa: BLE001
        r.update(status="error", why=f"{stage}: {type(e).__name__}: {str(e)[:400]}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--timeout", type=int, default=60, help="seconds per architecture")
    ap.add_argument("--json")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    names = a.names or sorted(CONFIG_MAPPING.keys())[i::n]

    def on_alarm(*_):
        raise Timeout

    signal.signal(signal.SIGALRM, on_alarm)
    results = []
    for name in names:
        # The fallback list only grows: a fresh set per model needs the ops
        # seen before to be reported again.
        t = time.time()
        signal.alarm(a.timeout)
        try:
            r = survey(name, a.compile)
        except Timeout:
            r = {"name": name, "status": "timeout"}
        signal.alarm(0)
        r["s"] = round(time.time() - t, 1)
        results.append(r)
        print(json.dumps(r), flush=True)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(results, f)
    failed = [r for r in results if r["status"] in ("mismatch", "error", "timeout")]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
