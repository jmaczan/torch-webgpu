"""Libraries around PyTorch on webgpu vs CPU, with tiny random models. Each
test is skipped when its library isn't installed. The settings used here are
those of docs/guide/libraries.md."""

import copy
import warnings

import pytest
import torch
import torch_webgpu  # noqa: F401

D = "webgpu"


@pytest.fixture
def accelerate(monkeypatch):
    lib = pytest.importorskip("accelerate")
    from accelerate.state import AcceleratorState

    monkeypatch.setenv("ACCELERATE_TORCH_DEVICE", D)
    AcceleratorState._reset_state(reset_partial_state=True)
    yield lib
    AcceleratorState._reset_state(reset_partial_state=True)


def llama():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0)).eval()


def compare(model, *inputs, grad=True, atol=1e-3, rtol=1e-3):
    """Output and parameter gradients of a model against the CPU."""
    results = []
    for dev in ("cpu", D):
        m = copy.deepcopy(model).to(dev)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = m(*[x.to(dev) for x in inputs])
        out = getattr(out, "sample", getattr(out, "logits", out))
        if grad:
            out.square().mean().backward()
        results.append([out.detach().cpu()] + [p.grad.cpu() for p in m.parameters() if p.grad is not None])
    assert len(results[0]) == len(results[1])
    for a, b in zip(*results):
        torch.testing.assert_close(b, a, atol=atol, rtol=rtol)


@pytest.mark.parametrize("precision", ["no", "bf16"])
def test_accelerator(accelerate, precision):
    acc = accelerate.Accelerator(mixed_precision=precision, gradient_accumulation_steps=2)
    assert acc.device.type == D
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    data = torch.randn(32, 8)
    ref = copy.deepcopy(model)
    opt, ref_opt = torch.optim.SGD(model.parameters(), 0.1), torch.optim.SGD(ref.parameters(), 0.1)
    model, opt, loader = acc.prepare(model, opt, torch.utils.data.DataLoader(data, 4))
    for batch in loader:
        with acc.accumulate(model):
            acc.backward(model(batch).square().mean())
            opt.step()
            opt.zero_grad()
    for batch in data.split(8):
        ref(batch).square().mean().backward()
        ref_opt.step()
        ref_opt.zero_grad()
    tol = 1e-5 if precision == "no" else 2e-2
    for p, q in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(p.detach().cpu(), q.detach(), atol=tol, rtol=tol)


def test_find_executable_batch_size(accelerate):
    """The utility recognizes the text of our out-of-memory error."""
    from accelerate.utils import find_executable_batch_size

    tried = []

    @find_executable_batch_size(starting_batch_size=4)
    def train(batch_size):
        tried.append(batch_size)
        if batch_size > 2:
            torch.empty(1 << 45, device=D)
        return batch_size

    assert train() == tried[-1] <= 2


def test_trainer(accelerate, monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    data = [{"input_ids": x, "labels": x} for x in torch.randint(1, 64, (16, 12), generator=torch.Generator().manual_seed(0))]
    results = []
    for cpu in (True, False):
        from accelerate.state import AcceleratorState

        AcceleratorState._reset_state(reset_partial_state=True)
        monkeypatch.setenv("ACCELERATE_TORCH_DEVICE", "cpu" if cpu else D)
        args = transformers.TrainingArguments(str(tmp_path), per_device_train_batch_size=4, max_steps=4, use_cpu=cpu, seed=0,
                                              report_to=[], save_strategy="no", disable_tqdm=True, learning_rate=1e-3)
        assert args.device.type == ("cpu" if cpu else D)
        trainer = transformers.Trainer(model=llama(), args=args, train_dataset=data)
        results.append(trainer.train().training_loss)
    assert abs(results[0] - results[1]) < 1e-3


def test_offload_and_device_map(accelerate, tmp_path):
    model = llama()
    ids = torch.randint(1, 64, (2, 9))
    ref = model(ids).logits.detach()
    model.save_pretrained(tmp_path)
    split = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.layers.0": 0, "model.layers.1": "cpu", "model.norm": 0, "lm_head": 0}
    for device_map in (D, {"": 0}, split):
        m = type(model).from_pretrained(tmp_path, device_map=device_map)
        torch.testing.assert_close(m(ids.to(D)).logits.detach().cpu(), ref, atol=1e-4, rtol=1e-4)
    accelerate.cpu_offload(model, execution_device=torch.device(D))
    torch.testing.assert_close(model(ids).logits.detach().cpu(), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("options", [{}, {"num_beams": 3}, {"cache_implementation": "static"}, {"prompt_lookup_num_tokens": 2}], ids=str)
def test_generate(options):
    model = llama()
    ids = torch.randint(1, 64, (1, 6), generator=torch.Generator().manual_seed(1))
    args = {"max_new_tokens": 8, "do_sample": False, "attention_mask": torch.ones_like(ids), **options}
    ref = model.generate(ids, **args)
    args["attention_mask"] = args["attention_mask"].to(D)
    assert torch.equal(model.to(D).generate(ids.to(D), **args).cpu(), ref)


def test_safetensors(tmp_path):
    st = pytest.importorskip("safetensors.torch")
    x = torch.randn(3, 4)
    st.save_file({"x": x.to(D)}, tmp_path / "x.safetensors")
    y = st.load_file(tmp_path / "x.safetensors", device=0)["x"]
    assert y.is_webgpu and torch.equal(y.cpu(), x)


def test_peft_lora(tmp_path):
    peft = pytest.importorskip("peft")
    model = peft.get_peft_model(llama(), peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights="gaussian"))
    ids = torch.randint(1, 64, (2, 9))
    compare(model, ids)
    model.save_pretrained(tmp_path)
    loaded = peft.PeftModel.from_pretrained(llama().to(D), tmp_path, torch_device=0)
    torch.testing.assert_close(loaded(ids.to(D)).logits.detach().cpu(), model(ids).logits.detach(), atol=1e-4, rtol=1e-4)


def test_diffusers_unet():
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    unet = diffusers.UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, block_out_channels=(8, 16), norm_num_groups=4,
                                          layers_per_block=1, cross_attention_dim=8, attention_head_dim=2,
                                          down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                          up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"))
    compare(unet, torch.randn(2, 4, 8, 8), torch.tensor([3, 10]), torch.randn(2, 5, 8))


@pytest.mark.parametrize("name", ["resnet18", "mobilenet_v3_small", "vit_b_32"])
def test_torchvision_models(name):
    tv = pytest.importorskip("torchvision")
    torch.manual_seed(0)
    kwargs = {"image_size": 64} if name == "vit_b_32" else {}
    compare(getattr(tv.models, name)(num_classes=10, **kwargs).eval(), torch.randn(2, 3, 64, 64))


def test_torchvision_ops():
    ops = pytest.importorskip("torchvision").ops
    boxes = torch.rand(40, 4) * 20
    boxes[:, 2:] += boxes[:, :2] + 1
    scores, feat = torch.rand(40), torch.randn(1, 3, 32, 32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert torch.equal(ops.nms(boxes.to(D), scores.to(D), 0.3).cpu(), ops.nms(boxes, scores, 0.3))
        torch.testing.assert_close(ops.roi_align(feat.to(D), [boxes.to(D)], 4).cpu(), ops.roi_align(feat, [boxes], 4))


def test_timm_vit():
    timm = pytest.importorskip("timm")
    torch.manual_seed(0)
    compare(timm.create_model("vit_tiny_patch16_224", img_size=64, num_classes=5, depth=2), torch.randn(2, 3, 64, 64))
