# SmolLM2 shared-block spinor adapter

Item 80 fits one adapter to the locally provisioned HuggingFaceTB/SmolLM2-135M-Instruct checkpoint. The 30 decoder layers, tokenizer, native chat template and tied embedding/output matrix retain their pretrained values. The FP32 runtime represents the original BF16 weights exactly. Only the 130,369 FP32 adapter parameters train.

The first visit to the last pretrained block produces `first`. The learned SpinorMemory adds its readout to give `read1`. The same pretrained block processes `read1`, producing `second`. The same SpinorMemory processes `second`, giving `read2`. The final hidden state is `read1 + revisit * (second - read1) + (read2 - second)`. Both zero-initialized spinor output weights and the zero-initialized scalar revisit weight preserve the pretrained logits at installation. Each scan starts at the left edge of the current prefix. Passing the end-of-sequence state from visit one into the beginning of visit two would disclose future tokens. Generation recomputes the full causal prefix.

The original learned spinor modules are byte-identical copies from spinor-ttl-src revision `65d7053445db9080931b8c2927355deecd470cfe`. They use four heads of eight complex channels here, with `forward_only=False`. Angle, decay, complex value and query, output projection, layer norm, their existing biases and the revisit scalar train. SmolLM2 supplies all pretrained weights. The archived spinor run supplied source and scores, with no attributable saved mixer weights. Its published AdamW result was 4.0380 bits/byte against 4.2259 for its attention control. [Spinor scan claim 5](https://github.com/webfold-ai/webfold-research/blob/457e979e9ce0b7f70346216248cc4dc550dfa9eb/research/drafts/spinor-scan-vs-mamba-ssd/claims.md)

The fit calls the same next-token training loop as `scripts/train.py`. It uses AdamW, seed 41, one 64-token example per update, eight updates, initial learning rate 0.0003, cosine decay, no warmup, betas (0.9, 0.999), epsilon 1e-8, zero weight decay and gradient norm cap 1.0. The first eight qualifying training documents each supply 63 targets, for 504 total targets. The corpus is the C4 scale-confirmation train split (16,028,057 bytes), upstream source SHA-256 `8ef8d75b0e045dec4aa5123a671b4564466b0707086a7ed1ba8721626dfffbc9`. The driver verifies the split, document manifest and each consumed document. It saves the token IDs and document identities.

The separate grafted K-FAC evidence used a Rust optimizer with native Gram/Cholesky operations, activation taps and an update over the Rust model's flat parameter buffers. This provisioned Python runtime has no binding to that interface. This delivery uses Webtrainer AdamW and makes no K-FAC claim. [Pinned optimizer](https://github.com/webfold-ai/webfold-research/blob/6244364da3bbddd037634a1ca784877ae49f616b/research/precond/src/optim.rs)

## Frozen local commands

Run from the Webtrainer source root, using the Home placement on `ctwn-lpt.corp.tas.twn.network`. The fit command replaces its process with the clean reload/verification command after saving the checkpoint. The standalone generation example loads the same checkpoint. The base and Python environment are read-only inputs.

```sh
PY=/home/ctown/projects/.agent-work/scratch/jev/laya-browser/code/.venv/bin/python
BASE=/home/ctown/projects/.agent-work/scratch/vocal/vocalize-rs/models/smollm2-135m-instruct
OUT=/home/ctown/orca/experiments/item80-spinor-delivery
"$PY" -B scripts/deliver_spinor.py fit --base "$BASE" --out "$OUT"
# Already invoked inside fit via execv, shown for reproducibility.
"$PY" -B scripts/deliver_spinor.py verify --base "$BASE" --checkpoint "$OUT/spinor.safetensors"
# Standalone use.
"$PY" -B scripts/deliver_spinor.py generate --base "$BASE" --checkpoint "$OUT/spinor.safetensors" --prompt 'Why does bread dough rise?'
```

Use the existing Python 3.12.12 environment with torch 2.14.1+cu130 (CPU mode), transformers 5.18.0, tokenizers 0.23.2, safetensors 0.8.0, numpy 2.5.3 and huggingface_hub 1.33.0. All weights and tokenizer files are checked against the hashes in the driver. The declared job uses one CPU, 3 GiB RAM, zero swap, 15 minutes and a 768 MiB private output/temp limit. No installs, downloads or compilation are part of the job. Expected checkpoint tensor storage is 521,476 bytes plus safetensors metadata. The original FP32-converted base needs about 514 MiB of tensor storage. Inputs, runtime and base remain on their existing volumes. Home controls cancellation and the assigned placement. The worker retains the first trained checkpoint and run receipt.

The fit records eight losses, per-tensor maximum updates, counts on the actual shared modules, install parity and pre-save logits. A fresh process independently verifies model, checkpoint and logits, then records IDs and text from greedy generation on two fixed prompts. A checkpoint and smoke outputs establish delivery. Demonstrating a gain in answer quality would require other evidence.
