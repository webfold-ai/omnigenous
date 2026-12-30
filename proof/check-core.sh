#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} != --local ]]; then
    exec "${APEIRON_HOME:?point to Apeiron}/tools/cloud-proof/core" "$@" bash ./check-core.sh --local
fi
[[ $(lean --version) == 'Lean (version 4.30.0-rc2,'* ]]
tokens=../serving/peregrine/crates/pgn-tokens/proof
cmp lean-toolchain "$tokens/lean-toolchain"
for file in Quorum.lean ../serving/peregrine/crates/pgn-kv-score/proof/Scoring.lean \
    "$tokens"/{IndexerCutoff,KvIdentity}.lean ../vendor/modelfold/proof/{FoldExact,GramExact,WorkModel}.lean; do
    echo "Checking $file"
    lean -j1 -DwarningAsError=true "$file"
done
