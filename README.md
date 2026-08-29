# CV Chatbot — On-device Fine-tuned LLM

A complete, reproducible pipeline for making a small language model answer **only**
questions about Roberto Arce's CV, running 100% in the browser with no backend and no
paid APIs.

The result: `Llama-3.2-3B-Instruct` and `Llama-3.2-1B-Instruct` are LoRA-fine-tuned on a
synthetic CV dataset, quantized to `q4f16_1` for WebLLM, and served on the portfolio site
at `/chatbot`. The CV knowledge lives **in the weights** — off-topic questions get a
trained refusal.

- **Weights:** [HuggingFace `roberto-cv-models`](https://huggingface.co/Titorium/roberto-cv-models)
- **Live site:** https://robertoarce.github.io/roberto-arce-webpage/chatbot

## Pipeline

![Pipeline](diagrams/pipeline.png)

Interactive diagram: [`diagrams/pipeline.html`](diagrams/pipeline.html) (source:
[`diagrams/pipeline.dataflow.json`](diagrams/pipeline.dataflow.json)).

```
CV corpus (cv.js + roberto.txt)
        │
        ▼  generate-dataset.mjs
~250 grounded Q&A pairs + refusals  ──►  train.py (LoRA, RTX 5080)
        │                                   │
        │                                   ▼  merge_and_unload
        │                            bf16 safetensors
        │                                   │
        │                                   ▼  mlc_llm convert_weight (q4f16_1)
        │                            WebLLM params shards
        │                                   │
        │                                   ▼  HuggingFace
        │                            Browser (WebLLM + WebGPU)
```

## Steps

### 1. Dataset — `finetuning/generate-dataset.mjs`

```bash
node finetuning/generate-dataset.mjs
```

Builds `train.jsonl` / `eval.jsonl` (~250 samples) from the single sources of truth
(`cv.js` + `roberto.txt`): grounded Q&A for every role, education and project, plus
exact-refusal pairs for off-topic questions. Loss is computed **only on the assistant
turn** (completion-only masking).

### 2. Fine-tune — `finetuning/train.py`

```bash
# RTX 5080 (sm_120) → CUDA 12.8 torch
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=4.49" "peft>=0.15" "trl>=0.18" "datasets>=3.2" accelerate

python finetuning/train.py --model unsloth/Llama-3.2-3B-Instruct --name llama-3-2-3b-ft
python finetuning/train.py --model unsloth/Llama-3.2-1B-Instruct --name llama-3-2-1b-ft
```

- LoRA `r=16`, bf16, no bitsandbytes (works natively on Blackwell), ~2 min/model on a 5080.
- Loss (3B): 2.89 → 0.17 over 4 epochs. Sanity answers are printed at the end.
- `unsloth/*` mirrors are ungated copies of the identical `meta-llama/*` weights.

### 3. Quantize — `finetuning/convert-src.sh`

```bash
# One-time toolchain (WSL Ubuntu): LLVM 18 via micromamba, TVM compiler, tvm-ffi
wsl -d Ubuntu -e bash finetuning/wsl-build-mamba.sh
wsl -d Ubuntu -e bash finetuning/wsl-build-tvm.sh
# pip install -e of the tvm-ffi submodule

wsl -d Ubuntu -e bash finetuning/convert-src.sh
```

Runs `mlc_llm convert_weight` (q4f16_1, CPU) + `gen_config` (llama-3_1, context 4096).
No wasm compilation is needed: WebLLM reuses MLC's prebuilt model library for the same
architecture + quantization.

> The pip MLC wheels are mutually ABI-inconsistent (undefined symbols, segfaults) —
> the source build is the reliable path.

### 4. Host & serve

- `finetuning/upload-hf.py` uploads the `*-q4` folders to a public HuggingFace repo.
- The site loads them through WebLLM (`MODEL_BASE_URL` in `src/utils/localLLM.js`).

## Why fine-tuning beats RAG here

| | RAG (retrieval) | Fine-tuned (this repo) |
|---|---|---|
| CV knowledge | injected per request | baked into weights |
| Off-topic questions | gated in JS | trained refusal, weight-level |
| Prompt length | grows with context | constant |
| Hallucination surface | model still general | confined to the CV distribution |

## Results (verified)

- *"Where does Roberto work now?"* → "He currently works as a Data Scientist at Sanofi, based in Paris, France."
- *"What is the capital of France?"* → "That's not on my CV — I can only answer about Roberto's work experience, education and skills."

## License

MIT
