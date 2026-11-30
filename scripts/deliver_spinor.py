"""Fit and reload the shared final-block SpinorMemory adapter on local SmolLM2."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_DISABLE_TELEMETRY="1", TORCH_COMPILE_DISABLE="1")

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, LlamaForCausalLM

from causal_fit import fit_steps
from spinor_ttl.memory import SpinorMemory

BASE_HASHES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
}
DATA = Path("/home/ctown/orca/experiments/apeiron-3060-20261130/scale-confirmation/data")
DATA_HASHES = {
    "train.bin": "58cd26e7153513c6f0ac159d4ce04eeb68762c7607dca4808db129aff596f22d",
    "train.docs.json": "bf706870113c1811476a20758057f43d8416a05de0b6b3b9cfa0862bd76ccc52",
}
SPEC = {"format": "smollm2-spinor-depth-v1", "base": BASE_HASHES, "layer": 29,
        "heads": 4, "channels": 8, "forward_only": False,
        "spinor_revision": "65d7053445db9080931b8c2927355deecd470cfe"}
PROMPTS = ("Why does bread dough rise?", "How can I keep leafy greens fresh?")
STEPS, LENGTH, SEED = 8, 64, 41


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, hashes):
    for name, expected in hashes.items():
        if digest(root / name) != expected:
            raise ValueError(f"SHA256 mismatch for {root / name}")


class SharedDepth(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.mixer = SpinorMemory(core.hidden_size, SPEC["heads"], SPEC["channels"],
                                  forward_only=SPEC["forward_only"])
        self.revisit = torch.nn.Parameter(torch.zeros(()))

    def forward(self, hidden_states, **kwargs):
        if kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
            raise ValueError("This adapter requires full-prefix evaluation.")
        first = self.core(hidden_states, **kwargs)
        read1, _ = self.mixer(first)
        second = self.core(read1, **kwargs)
        read2, _ = self.mixer(second)
        return read1 + self.revisit * (second - read1) + (read2 - second)


def load_base(base):
    verify(base, BASE_HASHES)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    model = LlamaForCausalLM.from_pretrained(base, local_files_only=True, use_safetensors=True,
                                             dtype=torch.float32, attn_implementation="eager")
    model.config.use_cache = False
    model.generation_config.use_cache = False
    model.requires_grad_(False).eval()
    if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
        raise ValueError("The token embeddings and LM head must share weights.")
    return tok, model


def install(model):
    if len(model.model.layers) != SPEC["layer"] + 1:
        raise ValueError("Unexpected base layer count")
    layer = SharedDepth(model.model.layers[-1])
    model.model.layers[-1] = layer
    return layer


def samples(tok):
    verify(DATA, DATA_HASHES)
    selected, batches = [], []
    with (DATA / "train.bin").open("rb") as stream:
        for doc in json.loads((DATA / "train.docs.json").read_bytes()):
            raw = stream.read(doc["bytes"])
            if hashlib.sha256(raw).hexdigest() != doc["sha256"] or stream.read(1) != b"\n":
                raise ValueError("Training document boundary mismatch")
            ids = tok.encode(raw.decode(), add_special_tokens=False)[:LENGTH]
            if len(ids) == LENGTH:
                selected.append({"sha256": doc["sha256"], "source_line": doc["source_line"], "ids": ids})
                batches.append({"labels": torch.tensor([ids])})
            if len(batches) == STEPS:
                return selected, batches
    raise ValueError("Insufficient training documents")


def prompt_ids(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                   add_generation_prompt=True, return_dict=True,
                                   return_tensors="pt")["input_ids"]


@torch.inference_mode()
def logits(model, ids):
    return model(input_ids=ids, logits_to_keep=1).logits[0, -1].contiguous()


def logit_digest(values):
    return hashlib.sha256(values.numpy().tobytes()).hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def adapter_params(layer):
    return {k: p for k, p in layer.named_parameters() if p.requires_grad}


def fit(args):
    # Exclusive directory preserves the first checkpoint if a job is submitted twice.
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"start_utc": utc(), "seed": SEED, "spec": SPEC, "data_hashes": DATA_HASHES,
              "optimizer": "AdamW", "steps": []}
    receipt = args.out / "run.json"
    write_json(receipt, report)
    torch.manual_seed(SEED)
    tok, model = load_base(args.base)
    selected, batches = samples(tok)
    report["training_documents"] = selected
    probe = prompt_ids(tok, PROMPTS[0])
    baseline = logits(model, probe)
    layer = install(model)
    if not torch.equal(baseline, logits(model, probe)):
        raise ValueError("Installation changed initial logits")
    params = adapter_params(layer)
    initial = {k: p.detach().clone() for k, p in params.items()}
    report["trainable_parameters"] = sum(p.numel() for p in params.values())
    report["initial_logits_sha256"] = logit_digest(baseline)
    visits = {"core": 0, "mixer": 0}

    def count_core(*unused):
        visits["core"] += 1

    def count_mixer(*unused):
        visits["mixer"] += 1

    hooks = [layer.core.register_forward_hook(count_core), layer.mixer.register_forward_hook(count_mixer)]
    recipe = SimpleNamespace(total_steps=STEPS, warmup_steps=0, total_batch=1, micro_batch=1,
                             learning_rate=0.0003, beta1=0.9, beta2=0.999, eps=1e-8,
                             weight_decay=0.0, max_grad_norm=1.0)

    def report_step(step, loss):
        if not math.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        report["steps"].append({"step": step, "loss": loss})
        write_json(receipt, report)

    fit_steps(model, batches, recipe, on_step=report_step)
    for hook in hooks:
        hook.remove()
    if visits != {"core": 2 * STEPS, "mixer": 2 * STEPS}:
        raise ValueError(f"Unexpected shared module calls {visits}")
    report["training_calls"] = visits
    changes = {k: float((p.detach() - initial[k]).abs().max()) for k, p in params.items()}
    if not all(math.isfinite(x) and x > 0 for x in changes.values()):
        raise ValueError(f"Missing or nonfinite parameter change {changes}")
    report["maximum_change_by_tensor"] = changes
    checkpoint = args.out / "spinor.safetensors"
    temp = args.out / "spinor.partial"
    save_file({k: p.detach().contiguous() for k, p in params.items()}, str(temp),
              metadata={"spec": json.dumps(SPEC, sort_keys=True)})
    temp.replace(checkpoint)
    report["checkpoint_sha256"] = digest(checkpoint)
    model.eval()
    final = logits(model, probe)
    report["trained_logits_sha256"] = logit_digest(final)
    report["max_logit_change"] = float((baseline - final).abs().max())
    if not 0 < report["max_logit_change"] < math.inf:
        raise ValueError("Training did not produce a finite change in outputs")
    report["fit_finished_utc"] = utc()
    write_json(receipt, report)
    sys.stdout.flush()
    # Fresh address space. The sole admitted process continues into reload and generation.
    os.execv(sys.executable, [sys.executable, "-B", __file__, "verify", "--base", str(args.base),
                              "--checkpoint", str(checkpoint)])


@torch.inference_mode()
def inference(args):
    tok, model = load_base(args.base)
    layer = install(model)
    with safe_open(str(args.checkpoint), framework="pt") as handle:
        if json.loads(handle.metadata()["spec"]) != SPEC:
            raise ValueError("Checkpoint architecture or base mismatch")
    saved = load_file(str(args.checkpoint))
    params = adapter_params(layer)
    if saved.keys() != params.keys():
        raise ValueError("Unexpected checkpoint tensor set")
    for name, p in params.items():
        if saved[name].shape != p.shape or saved[name].dtype != p.dtype:
            raise ValueError(f"Invalid checkpoint tensor {name}")
        p.copy_(saved[name])
    model.eval()
    prompts = PROMPTS if args.command == "verify" else [args.prompt]
    outputs = []
    if args.command == "verify":
        receipt = args.checkpoint.parent / "run.json"
        report = json.loads(receipt.read_text())
        actual = logit_digest(logits(model, prompt_ids(tok, PROMPTS[0])))
        if actual != report["trained_logits_sha256"] or digest(args.checkpoint) != report["checkpoint_sha256"]:
            raise ValueError("Reload parity failed")
        report["fresh_process_logits_sha256"] = actual
    for prompt in prompts:
        ids = prompt_ids(tok, prompt)
        full = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                              max_new_tokens=32, use_cache=False)
        new_ids = full[0, ids.size(1):].tolist()
        result = {"prompt": prompt, "ids": new_ids, "text": tok.decode(new_ids, skip_special_tokens=True)}
        outputs.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.command == "verify":
        report.update(outputs=outputs, finished_utc=utc())
        write_json(receipt, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "generate", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--base", type=Path, required=True)
        if name == "fit":
            cmd.add_argument("--out", type=Path, required=True)
        else:
            cmd.add_argument("--checkpoint", type=Path, required=True)
        if name == "generate":
            cmd.add_argument("--prompt", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.command == "fit":
        fit(args)
    else:
        inference(args)


if __name__ == "__main__":
    main()
