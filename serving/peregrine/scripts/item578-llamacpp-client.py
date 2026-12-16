#!/usr/bin/env python3
"""item578 — the llama.cpp client for E3a's reference arm: the SAME rendered prompts the peregrine
bench wrote to its --pin file, posted to a llama-server on loopback as raw completions (no chat
template applied twice), greedy, no prompt reuse, streamed, with the time to first content and
the server's own timings recorded per run. Orca item 578.

A measurement client only: it reads a JSON prompt file and writes JSON lines; no inference runs
here.

  item578-llamacpp-client.py --port P --prompts FILE --repeat 3 --n 128 --label L1 --out ROWS.jsonl
"""
import argparse, json, sys, time, urllib.request, os

def post(url, body, timeout=7200):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = f"http://{a.host}:{a.port}"
    spec = json.load(open(a.prompts))
    prompts = spec["prompts"]
    loadavg = lambda: float(open("/proc/loadavg").read().split()[0])
    out = open(a.out, "a")
    # the server's own count of each prompt, once; a server not ready is a recorded error, never a
    # crash
    for p in prompts:
        try:
            r = post(base + "/tokenize", {"content": p["text"]})
            p["server_tokens"] = len(json.loads(r.read())["tokens"])
        except Exception as e:
            p["server_tokens"] = None
            p["tokenize_error"] = repr(e)
            out.write(json.dumps({"kind": "row", "runtime": "llama.cpp", "label": a.label, "name": p["name"], "repeat": None, "error": repr(e), "at_start": int(time.time())}) + "\n")
            out.flush()
    for rep in range(a.repeat):
        for p in prompts:
            body = {
                "prompt": p["text"],
                "n_predict": a.n,
                "temperature": 0.0,
                "top_k": 1,
                "stream": True,
                "cache_prompt": False,
                "stop": ["<|im_end|>"],
                "return_tokens": True,
            }
            l0 = loadavg()
            at_start = int(time.time())
            t0 = time.perf_counter()
            first = None
            chunks = []
            final = None
            try:
                resp = post(base + "/completion", body)
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    ev = json.loads(payload)
                    now = time.perf_counter()
                    if ev.get("content"):
                        if first is None:
                            first = now
                        chunks.append(ev["content"])
                    final = ev
                t_end = time.perf_counter()
            except Exception as e:  # the failed run is kept as a row
                t_end = time.perf_counter()
                row = {"kind": "row", "runtime": "llama.cpp", "label": a.label, "name": p["name"], "repeat": rep,
                       "error": repr(e), "wall_s": round(t_end - t0, 3), "load1_before": l0, "load1_after": loadavg(),
                       "at_start": at_start, "at_end": int(time.time())}
                out.write(json.dumps(row) + "\n"); out.flush()
                continue
            text = "".join(chunks)
            ttft = (first - t0) if first is not None else None
            tim = (final or {}).get("timings", {})
            n_out = (final or {}).get("tokens_predicted", tim.get("predicted_n"))
            row = {
                "kind": "row",
                "runtime": "llama.cpp",
                "label": a.label,
                "name": p["name"],
                "repeat": rep,
                "prompt_tokens_ours": len(p["ids"]),
                "prompt_tokens_server": p["server_tokens"],
                "prompt_n_timings": tim.get("prompt_n"),
                "out_tokens": n_out,
                "ttft_ms": round(ttft * 1e3) if ttft is not None else None,
                "prefill_tok_s": round(p["server_tokens"] / ttft, 1) if ttft else None,
                "decode_tok_s_client": round(((n_out or 1) - 1) / (t_end - first), 1) if (ttft and (n_out or 0) >= 2) else None,
                "prompt_ms_server": tim.get("prompt_ms"),
                "prompt_per_second_server": tim.get("prompt_per_second"),
                "predicted_ms_server": tim.get("predicted_ms"),
                "predicted_per_second_server": tim.get("predicted_per_second"),
                "predicted_n_server": tim.get("predicted_n"),
                "wall_s": round(t_end - t0, 3),
                "at_start": at_start,
                "at_end": int(time.time()),
                "stopped_eos": (final or {}).get("stopped_eos"),
                "stopped_word": (final or {}).get("stopped_word"),
                "stop_type": (final or {}).get("stop_type"),
                "tokens": (final or {}).get("tokens"),
                "answer_visible": text[:160],
                "load1_before": l0,
                "load1_after": loadavg(),
            }
            out.write(json.dumps(row) + "\n"); out.flush()
    out.close()

if __name__ == "__main__":
    main()
