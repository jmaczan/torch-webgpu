"""Chat with Llama 3.2 3B on WebGPU.

    python examples/llama-3.2-3b.py [--model NAME] [--compile]

The model is gated: accept its license at
https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct and run `hf auth login`
first, or pass any other chat model of the Hub (--model Qwen/Qwen2.5-0.5B-Instruct).
It takes about 6.5 GB of GPU memory in bfloat16. --compile runs the forward
through torch.compile with a static KV cache: each token is faster, but the
first replies wait for the compiler.
"""

import argparse

import torch
import torch_webgpu  # noqa: F401 - registers the "webgpu" device
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

SYSTEM = {"role": "system", "content": "You are a helpful, harmless, and honest AI assistant."}


def main():
    parser = argparse.ArgumentParser(description="Chat with a language model on WebGPU")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7, help="0: greedy")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    print(f"Loading {args.model} on {torch.webgpu.get_device_name()}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="webgpu")
    options = {"max_new_tokens": args.max_new_tokens, "do_sample": args.temperature > 0}
    if args.temperature > 0:
        options["temperature"] = args.temperature
    if args.compile:
        model.forward = torch.compile(model.forward)
        options["cache_implementation"] = "static"

    print("Type a message. /clear forgets the conversation, /quit exits.")
    messages = [SYSTEM]
    while True:
        try:
            text = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if text in ("/quit", "/exit"):
            break
        if text == "/clear":
            messages = [SYSTEM]
            continue
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to("webgpu")
        print("\nAssistant: ", end="", flush=True)
        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        out = model.generate(**inputs, **options, streamer=streamer)
        reply = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
