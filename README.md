# psyche

<p align="center" width="100%">
    <img src="./psyche-book/src/psyche.jpg">
</p>

Psyche is a set of systems that enable distributed training of transformer-based AI models over the internet. It seeks to enable collaboration between untrusted parties to train state-of-the-art ML models.

For detailed documentation on the Psyche project, please visit [the Psyche docs](https://docs.psyche.network).

<p align="center" width="100%">
    <a href="https://www.youtube.com/watch?v=XMWI3nDk48c">
        <img src="./psyche-book/src/psyche_youtube.png">
    </a>
</p>

<!-- webfold-release:start -->
## What this is

**Webtrainer** is the distributed, sharded training plane: order-free shard folds, associative merges across heterogeneous hardware, and the durable iotaDB RESP ledger that makes a training state foldable, mergeable, and exactly unlearnable.

## Quick start

```bash
cargo run --release --example webtrainer_core_gram_iotadb  # sharded fold + iotadb ledger
```

## Status

Merged on `main`: `webtrainer-core`, the energy meter, and the energy scheduler.

## Reproducing the published numbers

The MLCommons atlas, the fleet benchmark, and the pre-print's tables are reproduced by the
`webfold-ai/monoid-train-benchmarks` package (private during the release window): one setup script, one test runner,
and a setup guide that names the dataset, the hardware tiers, and the expected values per tier.
Numbers quoted here are measured outputs of merged `main` commits, not projections.

## Authors and attribution

- **Lucas 'Paperboy' Rose-Winters** — creator of `apeiron` and the machine-proof framework underlying the fold algebra; his work inspired and underpins this crate.
- **Clay Townsend** and **Liam Lloyd** — core of the pre-print and of the benchmark narrative.
- **Webfold AI** (Launceston, Tasmania, Australia) — platform integration, production services,
  release engineering, and the business framing.

## License

See `LICENSE` in this repository. Third-party datasets and models keep their own terms; the
reproduction guide names each one and where its licence applies.

## Part of

**Webfold AI** — an Australian AI lab based in Tasmania, Australia. <https://webfold.ai>
<!-- webfold-release:end -->
