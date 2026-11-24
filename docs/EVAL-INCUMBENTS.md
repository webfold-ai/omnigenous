# Incumbent benchmarks and evals

Every performance claim about `peregrine` (serving) and `ai-gateway` (routing) is made **against a
named incumbent, on the same workload, on the same host, with the same client settings**. This page
is the process and the list. A number produced by a hand-rolled timer is not a result; the
measurement tools are the ones below, and we drive them rather than reimplement them.

The gateway already does this for TTFT: `ai-gateway/benches/ttft.rs` delegates to **GuideLLM**
(primary) and **AIPerf** (cross-check) instead of timing a loop, and says why in its own header.
This page generalises that rule to every incumbent and to the serving stack.

## 1. The process

1. **Name the workload.** One of: `ttft` (time to first token), `itl` (inter-token latency),
   `throughput` (requests or tokens per second at a fixed concurrency), `cache-hit` (prefix reuse),
   `fault` (behaviour under a slow, reset or partitioned dependency), `quality` (nDCG/accuracy on a
   labelled set). The workload picks the tool; the tool does not pick the workload.
2. **Fix the target.** A real endpoint with a pinned revision, a pinned model, a pinned
   quantisation and a pinned host. Record all four. An endpoint whose revision is not recorded is
   not a target.
3. **Run the incumbent.** The tool's own CLI, the tool's own scenario settings, its own JSON output
   captured verbatim into `bench/results/incumbents/<tool>/<date>-<rev>/`.
4. **Run ours.** The same scenario, the same request rate or concurrency, the same prompt and output
   lengths, the same host, the same client (the incumbent's own client where it has one, so the
   client is not a variable).
5. **Report three columns**: quality, speed, and the incumbent on the same split. Add the
   *reservoir floor* when a model is involved, and the shuffled control when a representation is
   claimed to carry signal.
6. **Write the evidence row.** Tool, tool revision, model, host, command, raw output path, and the
   three numbers. A row without a raw output path is deleted, not softened.

Interleave the runs (A/B/A/B), warm up before measuring, and repeat at least three times; report the
spread, not a single number. A p95 is a quantile of *that sample*, with `n`, never a claim about the
world.

## 2. The incumbents

Licences and activity were read from the GitHub API on 2026-11-24. The pin column is what a run must
record; nothing here is vendored into this repository.

| Incumbent | Repository | Licence | What it measures | Status |
|---|---|---|---|---|
| **GuideLLM** | [vllm-project/guidellm](https://github.com/vllm-project/guidellm) | Apache-2.0 | Real-world inference needs: TTFT, ITL, throughput at a target rate, under load profiles | **Primary.** The gateway's `benches/ttft.rs` already delegates to it |
| **AIPerf** | [ai-dynamo/aiperf](https://github.com/ai-dynamo/aiperf) | Apache-2.0 | Serving performance: latency and throughput across concurrency and request shapes | **Cross-check** against GuideLLM; a disagreement is investigated, not averaged |
| **inference-perf** | [kubernetes-sigs/inference-perf](https://github.com/kubernetes-sigs/inference-perf) | Apache-2.0 | GenAI inference performance for Kubernetes deployments: load generation, latency, throughput | **Adopted** for the cluster-shaped runs |
| **vLLM benchmarks** | [vllm-project/vllm `benchmarks/`](https://github.com/vllm-project/vllm/tree/main/benchmarks) | Apache-2.0 | The reference server's own suite: `vllm bench serve`, latency, throughput, prefix caching | **Adopted** where the scenario is comparable, since it is the shape most users compare against |
| **LLMPerf** | [ray-project/LLMPerf](https://github.com/ray-project/LLMPerf) | Apache-2.0 | Load-testing harness for LLM APIs: TTFT, output token throughput, per-request latency | **Adopted** for API-shaped runs. The URL given in the brief (`Emerging-AI/LLMPerf`, MIT, 1 star, last push 2024-09-19) is an older fork; the canonical repository is `ray-project/LLMPerf` (1,127 stars, last push 2024-12-09) |
| **sgl-eval** | [sgl-project/sgl-eval](https://github.com/sgl-project/sgl-eval) | Apache-2.0 | Accuracy evaluation for served models | **Adopted** for the quality column; no description upstream, so its scope is read from the source |
| **vLLM CI infrastructure** | [vllm-project/ci-infra](https://github.com/vllm-project/ci-infra) | Apache-2.0 | Not a runner: the infrastructure that runs vLLM's CI and performance benchmarks | **Reference only.** We copy the *shape* of its gates; we do not run it |
| **perf-eval** | [vllm-project/perf-eval](https://github.com/vllm-project/perf-eval) | **none declared** | Performance and accuracy evaluation for vLLM | **Reference only.** No licence means no redistribution and no vendoring; read it, cite it, do not ship it or wire it into CI |
| **Dynamo** | [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo) | **NOASSERTION** (a licence file exists, GitHub cannot classify it) | Datacenter-scale distributed inference serving | **Reference only until the licence is read.** Also: no Dynamo code is in this tree today — see §4 |

## 3. Running them

`bench/incumbents/` holds one script per tool. Each script:

- refuses with a clear message when the tool or the target is absent (it never prints a number it did
  not measure),
- runs the tool's own CLI against `TARGET`, with the scenario named on the command line,
- writes the tool's raw output under `bench/results/incumbents/<tool>/<date>-<rev>/`.

```sh
export TARGET=http://127.0.0.1:8080          # the endpoint under test
export MODEL=peregrine-countlm               # the model id the endpoint serves
export WORKLOAD=ttft                        # ttft | itl | throughput | cache-hit | quality
bench/incumbents/guidellm.sh                # primary
bench/incumbents/aiperf.sh                  # cross-check
bench/incumbents/inference-perf.sh
bench/incumbents/llmperf.sh
bench/incumbents/vllm-bench.sh
bench/incumbents/sgl-eval.sh
```

Tools are installed in a throwaway virtual environment, the way the gateway's bench README does it:

```sh
uv venv .venv && uv pip install --python .venv/bin/python guidellm aiperf
```

`bench/incumbents/perf-eval.sh` and `bench/incumbents/dynamo.sh` exist only to say *why* they do not
run (licence, and no code in this tree). They exit non-zero with that reason.

## 4. What we have taken from Dynamo, and what we have not

The brief says pieces of `ai-dynamo/dynamo` should already be here. **They are not, and this page
should not claim otherwise.** What `serving/peregrine/crates/UPSTREAM.md` records is four hard forks
from **`ai-il/il`** (NVIDIA: `il-tokens`, `il-kv-hashing`, `il-kv-router`, `il-mocker`), renamed to
`pgn-tokens`, `pgn-kv-hashing`, `pgn-kv-score` and `pgn-mocker`. That is a different upstream. If a
Dynamo component was intended, it is not in this tree, and the licence is NOASSERTION anyway, so it
would need a licence read before it could be.

## 5. Where the results live

```
bench/results/incumbents/<tool>/<YYYY-MM-DD>-<target-rev>/
  command.txt          the exact command line
  stdout.log           the tool's own output, unedited
  *.json               the tool's own result files
  row.md               the three columns and the host/model/revision it was measured on
```

A result directory without `command.txt` and the raw output is not evidence, and a claim citing it
is withdrawn rather than defended.
