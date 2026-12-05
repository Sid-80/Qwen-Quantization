# Quantizing Qwen3-0.6B: accuracy vs. speed

This project compresses [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) with four post-training quantization schemes using [llm-compressor](https://github.com/vllm-project/llm-compressor). It then serves each model with vLLM and compares accuracy, perplexity, throughput and latency against the unquantized baseline.

## Results

| Model | Size on disk | GSM8K ↑ | WikiText PPL ↓ | Throughput (output tok/s) ↑ | Latency, batch 1 (s) ↓ |
|---|---|---|---|---|---|
| Qwen3-0.6B (baseline, BF16) | — (HF cache) | **0.4600** | **29.38** | 823.17 | 0.744 |
| FP8_DYNAMIC | 729 MB | 0.4080 | 29.74 | **851.35** | 0.606 |
| W8A8_INT8 (SmoothQuant + GPTQ) | 729 MB | 0.4360 | 29.88 | 809.26 | 0.661 |
| W4A16_GPTQ | 525 MB | 0.2480 | 38.29 | 675.90 | 0.543 |
| W4A16_RTN | 525 MB | 0.1760 | 42.03 | 701.68 | **0.515** |

Change compared with the baseline:

| Scheme | GSM8K | PPL | Throughput | Latency |
|---|---|---|---|---|
| FP8_DYNAMIC | −5.2 pts | +1.2% | +3.4% | −18.6% |
| W8A8_INT8 | −2.4 pts | +1.7% | −1.7% | −11.2% |
| W4A16_GPTQ | −21.2 pts | +30.3% | −17.9% | −27.0% |
| W4A16_RTN | −28.4 pts | +43.1% | −14.8% | −30.8% |

Raw output from the run:

![Benchmark output](assets/results.png)

## Findings

1. **The 8-bit schemes are nearly lossless.** FP8 and INT8 keep perplexity within 2% of the baseline. W8A8_INT8 has the best GSM8K score of any quantized model (0.436 against 0.460).
2. **FP8_DYNAMIC is the best overall choice when the GPU supports FP8.** It is the only scheme that beats the baseline on both throughput (+3%) and latency (−19%), and its accuracy cost is small.
3. **4-bit weights cause large accuracy losses on a 0.6B model.** A model this small has little redundancy to give up. GSM8K drops to roughly half the baseline with GPTQ and to about a third with RTN.
4. **GPTQ beats RTN at the same bit-width.** It scores +7.2 GSM8K points higher and has about 4 points lower perplexity, with the same 525 MB file size. The calibration data does help.
5. **4-bit lowers latency but also lowers throughput.**
   - At batch size 1, decoding is memory-bound, so loading fewer weight bytes makes each token faster.
   - At high batch sizes, the work becomes compute-bound, and the cost of converting INT4 weights back to 16-bit outweighs the bandwidth saved.
6. **The vocabulary embedding limits how small the files can get.** Qwen3 has a vocabulary of about 152K tokens, so the embedding matrix holds about 156M parameters. That is roughly 311 MB in BF16, and none of these schemes quantize it (`lm_head` is excluded on purpose). This is why the 4-bit files are only about 28% smaller than the 8-bit files.

**Recommendation:** use FP8_DYNAMIC on Ada/Hopper GPUs and W8A8_INT8 on Ampere. Avoid 4-bit for models this small unless memory is the main constraint.

## Quantization schemes

All schemes quantize the `Linear` layers and keep `lm_head` in full precision.

| Scheme flag | Weights | Activations | Algorithm | Needs calibration data |
|---|---|---|---|---|
| `fp8_dynamic` | FP8, per-channel | FP8, per-token (computed at runtime) | Simple scale | No |
| `fp8_block` | FP8, 128×128 blocks | FP8, dynamic | Simple scale | No |
| `w4a16_rtn` | INT4, group size 128 | BF16 | Round-to-nearest | No |
| `w4a16_gptq` | INT4, group size 128 | BF16 | GPTQ (Hessian-based rounding) | Yes |
| `w8a8_int8` | INT8 | INT8 | SmoothQuant (strength 0.8), then GPTQ | Yes |

`fp8_block` is implemented but was not included in this benchmark run.

Calibration uses 256 samples from `HuggingFaceH4/ultrachat_200k`, formatted with the chat template and truncated to 2048 tokens.

## Usage

### 1. Quantize

Install llm-compressor in its own virtual environment, separate from vLLM, to avoid dependency conflicts:

```bash
pip install llmcompressor
```

```bash
python quantize.py --scheme fp8_dynamic
python quantize.py --scheme w4a16_gptq
python quantize.py --scheme w4a16_rtn
python quantize.py --scheme w8a8_int8

# Other options
python quantize.py --scheme w4a16_gptq --model Qwen/Qwen3-1.7B --samples 512 --seq-len 2048
```

Each run:
- compresses the model
- generates a short response as a sanity check
- saves the result in compressed-tensors format to `<model-name>-<SCHEME>/` (for example, `Qwen3-0.6B-FP8_DYNAMIC/`), which vLLM can load directly.

### 2. Evaluate

`evaluate.sh` runs four measurements on the baseline and on each quantized model:

| Metric | What it measures |
|---|---|
| `gsm8k` | Exact-match accuracy on GSM8K math word problems |
| `wiki_ppl` | Perplexity on WikiText (lower is better) |
| `throughput` | Output tokens per second when processing many requests at once in vLLM |
| `latency_bs1` | End-to-end time for one request at batch size 1 |

## Hardware notes

- **FP8** compute needs an NVIDIA Ada (RTX 40xx, L4, L40S) or Hopper (H100) GPU or newer. On older GPUs, vLLM falls back to weight-only FP8.
- **W8A8 INT8** runs efficiently on Ampere GPUs (A100, A10, RTX 30xx) and newer.
- **W4A16** runs on most CUDA GPUs through vLLM's Marlin kernels.

## Project structure

```
.
├── quantize.py        # compress a model with one scheme (llm-compressor)
├── evaluate.sh        # benchmark accuracy, perplexity, throughput and latency (vLLM)
├── assets/
│   └── results.png    # raw benchmark output
└── README.md
```
