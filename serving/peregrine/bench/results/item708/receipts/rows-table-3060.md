| pass | prompt | arm | prompt tokens | TTFT ms | prefill tok/s | decode tok/s | out tokens | EOS | strict | VRAM used max MiB | first16[:8] | answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B-32 | arithmetic~32 | seq | 32 | 3710 | 8.6265 | 3.896 | 128 | False | False | 7178 | [90, 328, 8944, 763, 220, 16, 333, 271] | { "answer": 1 }

Wait — let me reconsider. The user asked fo |
| B-32 | arithmetic~32 | 64 | 32 | 5292 | 6.0469 | 3.6505 | 128 | False | False | 7178 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | The user is asking a simple arithmetic question: 1 + 1 = 2.  |
| B-32 | arithmetic~32 | auto | 32 | 3733 | 8.5711 | 4.5403 | 128 | False | False | 7178 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | The user is asking a simple arithmetic question: 1 + 1 = 2.  |
| C-32 | arithmetic~32 | seq | 32 | 4997 | 6.4032 | 5.3931 | 128 | False | False | 2281 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | The user is asking a simple arithmetic question: 1 + 1 = 2.
 |
| C-32 | arithmetic~32 | auto | 32 | 4730 | 6.7653 | 5.1335 | 128 | False | False | 2281 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | The user is asking a simple arithmetic question: 1 + 1. The  |
| HOST-32 | arithmetic~32 | seq | 32 | 12048 | 2.6561 | 3.1311 | 16 | True | False | 2275 | [4754, 8944, 763, 220, 19, 17, 92, 248046] | {"answer": 42}<|im_end|>
<|endoftext|>BENNCODE> |
| B-2k-seq | arithmetic~2048 | seq | 2062 | 382526 | 5.3905 | 4.2067 | 128 | False | False | 7169 | [760, 3296, 16561, 364, 279, 2542, 314, 220] | The question asks for the sum of 17 and 34, which is 57.

** |
| C-2k-seq | arithmetic~2048 | seq | 2062 | 377265 | 5.4657 | 5.1302 | 128 | False | False | 2275 | [760, 3296, 16561, 364, 279, 2542, 314, 220] | The question asks for the sum of 17 and 34, which is 43.

Le |
| HOST-2k | arithmetic~2048 | seq | 2062 | 634441 | 3.2501 | 3.0009 | 128 | False | False | 2275 | [4754, 8944, 763, 220, 19, 17, 92, 248046] | {"answer": 42}<|im_end|>
<|endoftext|># 10.1.2.15.1.1.1.1.1. |
| B-2k-format | format~2048 | seq | 2059 | 326489 | 6.3065 | 6.2531 | 128 | False | False | 7169 | [760, 1156, 369, 9859, 364, 264, 1965, 421] | The user is asking for a response that reflects the entire s |
| B-2k-coding | coding~2048 | seq | 2054 | 322644 | 6.3662 | 3.4441 | 128 | False | False | 7169 | [71093, 12305, 198, 727, 884, 2784, 11, 292] | ```python
def add(a, b):
    return a + b
```

The text you' |
| B-8k-seq | arithmetic~8192 | seq | 8210 | 1598872 | 5.1349 | 4.0796 | 72 | True | False | 7341 | [760, 3296, 369, 9859, 364, 279, 2542, 314] | The question is asking for the sum of 17 and 34, which is 43 |

| pass | load s | RSS MiB | vram free after load MiB | pool |
|---|---|---|---|---|
| B-32 | 58.11 | 23704.5 | 5566 | {"bytes": "5000000000", "profile": null, "report": "256", "upload_share": null} |
| C-32 | 56.55 | 23704.3 | 5566 | null |
| HOST-32 | 173.93 | 23702.0 | 5566 | null |
| B-2k-seq | 58.3 | 23704.3 | 5566 | {"bytes": "5000000000", "profile": null, "report": "256", "upload_share": null} |
| C-2k-seq | 55.73 | 23703.9 | 5566 | null |
| HOST-2k | 61.47 | 23703.9 | 5566 | null |
| B-2k-format | 57.94 | 23703.9 | 5566 | {"bytes": "5000000000", "profile": null, "report": "256", "upload_share": null} |
| B-2k-coding | 57.37 | 23704.3 | 5566 | {"bytes": "5000000000", "profile": null, "report": "256", "upload_share": null} |
| B-8k-seq | 57.29 | 23716.8 | 5394 | {"bytes": "5000000000", "profile": null, "report": "256", "upload_share": null} |

| prompt | B first16 | C first16 | host first16 | B=C (of 16) | B=host (of 16) | first differing B/C | first differing B/host |
|---|---|---|---|---|---|---|---|
| arithmetic~32 | [90, 328, 8944, 763, 220, 16, 333, 271] | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | [4754, 8944, 763, 220, 19, 17, 92, 248046] | 0 | 0 | 0 | 0 |
| arithmetic~2048 | [760, 3296, 16561, 364, 279, 2542, 314, 220] | [760, 3296, 16561, 364, 279, 2542, 314, 220] | [4754, 8944, 763, 220, 19, 17, 92, 248046] | 16 | 1 | None | 0 |
| arithmetic~8192 | [760, 3296, 369, 9859, 364, 279, 2542, 314] | not run | not run |  |  |  |  |

| prompt | nll bits/token (B) | perplexity (B) | nll bits/token (C) | perplexity (C) | nll bits/token (host) | perplexity (host) |
|---|---|---|---|---|---|---|
| arithmetic | 9.1304 | 560.417 | 9.161 | 572.458 | 9.161 | 572.458 |

