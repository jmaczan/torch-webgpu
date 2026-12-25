# Using it with accelerate, Trainer, PEFT, diffusers...

Most libraries work once `torch_webgpu` is imported and the device is `"webgpu"`. Some choose a device by
themselves from a fixed list; this page has the setting that makes each of them use webgpu. Everything here
was run with accelerate 1.15, transformers 5.22, PEFT 0.22, diffusers 0.43, timm 1.0, torchvision 0.29,
torchmetrics 1.9 and Lightning 2.6.

## accelerate and transformers.Trainer

Set `ACCELERATE_TORCH_DEVICE` before the first `Accelerator` or `TrainingArguments` is created. Without it both
train on the CPU.

```python
import os

os.environ["ACCELERATE_TORCH_DEVICE"] = "webgpu"

import torch
import torch_webgpu
from accelerate import Accelerator

accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=2)
model = torch.nn.Linear(8, 2)
optimizer = torch.optim.AdamW(model.parameters())
data = torch.utils.data.DataLoader(torch.randn(32, 8), batch_size=4)
model, optimizer, data = accelerator.prepare(model, optimizer, data)
for batch in data:
    with accelerator.accumulate(model):
        accelerator.backward(model(batch).square().mean())
        optimizer.step()
        optimizer.zero_grad()
```

`Trainer` works the same way, including resuming from checkpoints, gradient accumulation and checkpointing,
`torch_compile=True` and `auto_find_batch_size=True`.

- **bf16 in Trainer**: `TrainingArguments(bf16=True)` checks for the devices it knows and refuses. Set the
  environment variable `ACCELERATE_MIXED_PRECISION=bf16` instead.
- **fp16**: accelerate refuses `mixed_precision="fp16"` for devices that aren't on its list. Use bf16, or
  `torch.autocast` with `torch.amp.GradScaler("webgpu")` in your own loop.

## transformers

```python
import torch
import torch_webgpu
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

name = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="webgpu")
tokenizer = AutoTokenizer.from_pretrained(name)
generate = pipeline("text-generation", model=model, tokenizer=tokenizer)
print(generate("The capital of France is", max_new_tokens=5, do_sample=False)[0]["generated_text"])
```

`pipeline(..., device="webgpu")` works too, as do beam search, sampling, assisted generation, streaming and
`cache_implementation="static"`. The `"offloaded"` caches don't: they call `torch.cuda`.

`device_map="auto"` puts the model on the CPU unless it is told about the device's memory:
`max_memory={0: "8GB", "cpu": "32GB"}`, where 0 is the webgpu device. Explicit maps, CPU offload and disk
offload work.

## PEFT and safetensors

Adapters (LoRA, DoRA and the other tuners) train as usual. safetensors doesn't recognize the name `"webgpu"`,
but takes the device number: `load_file(path, device=0)`. For the same reason, load adapters with
`torch_device=0`:

```python
from peft import LoraConfig, PeftModel, get_peft_model

lora = get_peft_model(model, LoraConfig(r=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
lora.save_pretrained("adapter")
model = PeftModel.from_pretrained(lora.unload(), "adapter", torch_device=0)
```

## diffusers

Pipelines run with `pipe.to("webgpu")`, in float32, float16 or bfloat16. Name the device when offloading, for
example `pipe.enable_model_cpu_offload(device="webgpu")`.

## timm, torchvision, torchmetrics

Nothing to set. The custom operators of `torchvision.ops` (`nms`, `roi_align`, `deform_conv2d`, ...) run on
the CPU, with a warning, so detection models spend time copying.

## Lightning

Lightning only knows the names of its built-in accelerators, but takes others as objects. The strategy must
name the device too: with `accelerator=WebGPUAccelerator()` alone, Lightning trains on the CPU.

```python
import lightning
import torch
import torch_webgpu
from lightning.pytorch.accelerators import Accelerator
from lightning.pytorch.strategies import SingleDeviceStrategy


class WebGPUAccelerator(Accelerator):
    def setup_device(self, device):
        pass

    def teardown(self):
        torch.webgpu.empty_cache()

    @staticmethod
    def parse_devices(devices):
        return [0]

    @staticmethod
    def get_parallel_devices(devices):
        return [torch.device("webgpu", 0)]

    @staticmethod
    def auto_device_count():
        return 1

    @staticmethod
    def is_available():
        return torch.webgpu.is_available()

    @staticmethod
    def name():
        return "webgpu"


strategy = SingleDeviceStrategy("webgpu:0", accelerator=WebGPUAccelerator())
trainer = lightning.Trainer(strategy=strategy, devices=1, max_epochs=1)
```

Then call `trainer.fit(model, data)` as usual.

## Your own code

Code that asks `torch.cuda.is_available()` won't find the device. `torch.accelerator` will:

```python
device = torch.accelerator.current_accelerator()    # device(type='webgpu')
print(torch.accelerator.memory_allocated())
torch.accelerator.synchronize()
```
