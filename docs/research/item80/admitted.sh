#!/usr/bin/env bash
# Two bounded commands for the allocation owner, inside the approved house environment.
set -euo pipefail
: "${ITEM80_SLOT:?set to the empty quota-backed allocation directory assigned by Home}"
: "${CARGO_HOME:?set to the dependency cache assigned by Home}"
[[ "$ITEM80_SLOT" = /* && -d "$ITEM80_SLOT" && "$CARGO_HOME" = /* ]]
source_root=$(pwd -P)
case "$ITEM80_SLOT/" in "$source_root/"*) echo 'allocation must be outside checkout' >&2; exit 2 ;; esac
export CARGO_TARGET_DIR="$ITEM80_SLOT/target" TMPDIR="$ITEM80_SLOT/tmp"
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_OPT_LEVEL=1
export RUSTC_WRAPPER= RUSTC_WORKSPACE_WRAPPER= OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
case "${1:-}" in
  build)
    # mkdir refuses an existing attempt and leaves preceding evidence intact.
    mkdir "$CARGO_TARGET_DIR" "$TMPDIR"
    # The distributed workspace's unused [patch] entries do not belong to this package.
    cd "$ITEM80_SLOT"
    timeout --kill-after=5s 20m /usr/bin/time -v cargo build --frozen -j1 \
      --manifest-path "$source_root/webtrainer-wasm/Cargo.toml" -p webtrainer-wasm \
      --features recurrent-depth --example bench </dev/null 2>&1 |
      head -c 1048576 > "$ITEM80_SLOT/build.log"
    [[ -x "$CARGO_TARGET_DIR/debug/examples/bench" ]]
    sha256sum "$CARGO_TARGET_DIR/debug/examples/bench" > "$ITEM80_SLOT/binary.sha256"
    ;;
  fixture)
    sha256sum --check "$ITEM80_SLOT/binary.sha256"
    [[ ! -e "$ITEM80_SLOT/fixture" ]]
    timeout --kill-after=2s 60s /usr/bin/time -v \
      "$CARGO_TARGET_DIR/debug/examples/bench" depth fixture "$ITEM80_SLOT/fixture" \
      </dev/null 2>&1 | head -c 65536 > "$ITEM80_SLOT/fixture.log"
    ;;
  *) echo 'expected build or fixture' >&2; exit 2 ;;
esac
