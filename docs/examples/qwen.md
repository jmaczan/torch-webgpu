# Running Qwen LLM on WebGPU

This example runs Qwen/Qwen2.5-0.5B-Instruct on WebGPU. It needs about 1 GB of GPU memory in bfloat16,
2 GB in float32.

```bash
pip install torch-webgpu transformers
```

## Generate

```python
import torch
import torch_webgpu
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to("webgpu")

messages = [{"role": "user", "content": "What is WebGPU?"}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to("webgpu")
out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Compile

With a static KV cache the shapes stay the same from token to token, so the compiled model is reused. The
first call waits for the compiler:

```python
model.forward = torch.compile(model.forward)
out = model.generate(**inputs, max_new_tokens=40, do_sample=False, cache_implementation="static")
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

`examples/llama-3.2-3b.py` in the repository is an interactive chat built the same way.
