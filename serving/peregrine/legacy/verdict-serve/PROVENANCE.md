# verdict-serve, superseded

Moved from `webfold-ai/verdict-serve` (commit `2bab4ad8e0ea599d27cc063b710bb0c6c5170f4e`) before that repository is archived.

It was a 55 KB HTTP service exposing `modelfold::auto`'s autofold engine (spectral embed + closed-form
ridge + guard admit/deopt, `DualEngine` consensus) over HTTP, wired to voice, screen observation and
computer-use. Its own README described it as a WIP capture from a 2026-10-07 worktree cleanup with no
original remote.

**Why it is here and not wired in:** this repository already serves the same engine through
`src/serve/decider.rs` and `src/serve/countlm_serve.rs`, on live dependencies (apeiron / wirefold /
modelfold at pinned revs). The moved service depends on `vendor/` copies plus
`github.com/Ptyktos/hashtrinity` — a retired org — so it cannot resolve today. `Cargo.toml`,
`Cargo.lock` and the cargo config are kept as `.legacy` precisely so they are not picked up by this
workspace's build. Treat the moved source as the reference for the HTTP surface, not as a buildable crate.
