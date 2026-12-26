| pass | prompt | arm | prompt tokens | TTFT ms | prefill tok/s | decode tok/s | out tokens | EOS | strict | VRAM used max MiB | first16[:8] | answer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B-32 | arithmetic~32 | seq | 32 | 28797 | 1.1112 | 4.1493 | 128 | False | False | 16702 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | The user is asking a simple arithmetic question: 1 + 1. The  |
| C-32 | arithmetic~32 | seq | 32 | 14911 | 2.1461 | 3.757 | 128 | False | False | 2349 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | The user is asking a simple arithmetic question: 1 + 1 = 2.
 |
| HOST-32 | arithmetic~32 | seq | 32 | 10223 | 3.1301 | 3.127 | 16 | True | False | 2349 | [4754, 8944, 763, 220, 19, 17, 92, 248046] | {"answer": 42}<|im_end|>
<|endoftext|>BENNCODE> |
| C-2k-seq | arithmetic~2048 | seq | 2062 | 279056 | 7.3892 | 4.3002 | 128 | False | False | 2349 | [760, 3296, 16561, 364, 279, 2542, 314, 220] | The question asks for the sum of 17 and 34, which is 43.

Le |

| pass | load s | RSS MiB | vram free after load MiB | pool |
|---|---|---|---|---|
| B-32 | 10.32 | 7259.8 | 21893 | {"bytes": "18000000000", "profile": null, "report": "256", "upload_share": null} |
| C-32 | 10.49 | 7258.2 | 21893 | null |
| HOST-32 | 10.33 | 7258.1 | 21893 | null |
| C-2k-seq | 10.16 | 7259.8 | 21893 | null |

| prompt | B first16 | C first16 | host first16 | B=C (of 16) | B=host (of 16) | first differing B/C | first differing B/host |
|---|---|---|---|---|---|---|---|
| arithmetic~32 | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | [760, 1156, 369, 9859, 264, 4145, 33633, 3296] | [4754, 8944, 763, 220, 19, 17, 92, 248046] | 14 | 0 | 14 | 0 |

| prompt | nll bits/token (B) | perplexity (B) | nll bits/token (C) | perplexity (C) | nll bits/token (host) | perplexity (host) |
|---|---|---|---|---|---|---|

