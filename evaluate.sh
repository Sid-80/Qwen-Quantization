"""
Compress one model with a chosen scheme using llm-compressor.

Usage:
    python quantize.py --scheme fp8_dynamic
    python quantize.py --scheme w4a16_gptq
    python quantize.py --scheme w4a16_rtn
    python quantize.py --scheme w8a8_int8
    python quantize.py --scheme w4a16_gptq --model Qwen/Qwen3-1.7B

Install (in its OWN venv, separate from vLLM):
    pip install llmcompressor
"""
import argparse
import time

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
try:  # newer llm-compressor
    from llmcompressor.modifiers.transform import SmoothQuantModifier
except ImportError:  # older releases
    from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3-0.6B")
p.add_argument("--scheme", required=True,
               choices=["fp8_dynamic", "fp8_block", "w4a16_rtn", "w4a16_gptq", "w8a8_int8"])
p.add_argument("--samples", type=int, default=256, help="calibration samples")
p.add_argument("--seq-len", type=int, default=2048)
args = p.parse_args()

IGNORE = ["lm_head"]  # keep the output head in high precision (very sensitive)

# ---- Recipes --------------------------------------------------------------
# Each entry: (recipe, needs_calibration_data)
RECIPES = {
    # Weights FP8 per-channel, activations FP8 per-token computed at runtime.
    # No calibration needed -> fastest to produce. Needs Hopper/Ada (or newer) for FP8 compute.
    "fp8_dynamic": (QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=IGNORE), False),

    # FP8 with 128x128 weight blocks (the scheme from the page you linked; DeepSeek-style).
    "fp8_block": (QuantizationModifier(targets="Linear", scheme="FP8_BLOCK", ignore=IGNORE), False),

    # INT4 weights, round-to-nearest. The naive baseline -> compare against GPTQ.
    "w4a16_rtn": (QuantizationModifier(targets="Linear", scheme="W4A16", ignore=IGNORE), False),

    # INT4 weights (group size 128) with GPTQ: uses calibration activations (Hessian)
    # to choose roundings that minimise each layer's output error.
    "w4a16_gptq": (GPTQModifier(targets="Linear", scheme="W4A16", ignore=IGNORE), True),

    # INT8 weights + INT8 activations. SmoothQuant first migrates activation
    # outliers into the weights, then GPTQ quantizes. Good on Ampere (A100/A10/3090).
    "w8a8_int8": ([SmoothQuantModifier(smoothing_strength=0.8),
                   GPTQModifier(targets="Linear", scheme="W8A8", ignore=IGNORE)], True),
}
recipe, needs_data = RECIPES[args.scheme]

# ---- Load model -----------------------------------------------------------
model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(args.model)

# ---- Calibration data (only for algorithms that need it) ------------------
ds = None
if needs_data:
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    ds = ds.shuffle(seed=42).select(range(args.samples))
    ds = ds.map(lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)})
    ds = ds.map(
        lambda s: tokenizer(s["text"], padding=False, max_length=args.seq_len,
                            truncation=True, add_special_tokens=False),
        remove_columns=ds.column_names,
    )

# ---- Compress -------------------------------------------------------------
t0 = time.time()
kwargs = dict(model=model, recipe=recipe)
if needs_data:
    kwargs.update(dataset=ds, max_seq_length=args.seq_len, num_calibration_samples=args.samples)
oneshot(**kwargs)
print(f"\n[{args.scheme}] compression took {time.time() - t0:.1f}s")

# ---- Sanity check: does it still talk? ------------------------------------
msgs = [{"role": "user", "content": "Explain the KV cache in two sentences."}]
inp = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                    return_dict=True, enable_thinking=False).to(model.device)
out = model.generate(**inp, max_new_tokens=60)
print(tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))

# ---- Save (compressed-tensors format, loadable by vLLM) --------------------
save_dir = f"{args.model.split('/')[-1]}-{args.scheme.upper()}"
model.save_pretrained(save_dir, save_compressed=True)
tokenizer.save_pretrained(save_dir)
print(f"Saved to {save_dir}")