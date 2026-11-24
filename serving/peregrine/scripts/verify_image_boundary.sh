#!/usr/bin/env bash
# Task: rust-image-conditioned-GRBFWQNkQoq2l3gpzk6M3n.
# Head-vs-base gate for the decision surface's image boundary and its image-conditioned read.
#
#   1. MUTATION CONTROL - the image guard is disabled in a throwaway copy of the real source. The
#      image-boundary tests MUST fail. A test that cannot fail carries no weight.
#   2. HEAD - the same tests, guard restored, MUST pass; then the repository's own gates.
#   3. BASE - with a git clone present (or the .base/ files this script falls back to), the base
#      implementation is measured on the same commands.
set -u
export CARGO_INCREMENTAL=0
WORK="${BOXRUN_WORK:-.box}"
mkdir -p "$WORK"
cp src/serve/decider.rs "$WORK/head-decider.rs"
cp src/serve/mod.rs "$WORK/head-mod.rs"
cp Cargo.lock "$WORK/head-Cargo.lock"
cp Cargo.toml "$WORK/head-Cargo.toml"
restore_head() {
    cp "$WORK/head-decider.rs" src/serve/decider.rs
    cp "$WORK/head-mod.rs" src/serve/mod.rs
    cp "$WORK/head-Cargo.lock" Cargo.lock
    cp "$WORK/head-Cargo.toml" Cargo.toml
}
trap restore_head EXIT

echo "== 1. mutation control: the image guard is removed from the real source"
python3 - "$WORK/head-decider.rs" src/serve/decider.rs <<'PY'
import re, sys
head, live = sys.argv[1], sys.argv[2]
text = open(head).read()
mutated, n = re.subn(
    r"(fn has_image_input\(req: &SyntaxTerm\) -> bool \{)",
    r"\1\n    let _ = req;\n    return false; // MUTATION: the image guard is disabled",
    text,
    count=1,
)
if n != 1:
    raise SystemExit("MUTATION CONTROL: the guard was not found; the control is vacuous")
open(live, "w").write(mutated)
print("guard disabled")
PY
cargo test --lib --locked serve::decider_image_tests > "$WORK/mutation.log" 2>&1
echo "mutation_exit=$? (must be non-zero: the tests must fail without the guard)"

echo "== 2. head"
restore_head
cargo test --lib --locked serve::decider_image_tests > "$WORK/head-boundary.log" 2>&1
echo "head_boundary_exit=$? (must be 0)"
cargo test --lib --locked > "$WORK/head-test.log" 2>&1
echo "head_test_exit=$?"
cargo clippy --lib --locked --no-deps -- -D warnings > "$WORK/head-clippy.log" 2>&1
echo "head_clippy_exit=$?"
cargo fmt --all -- --check > "$WORK/head-fmt.log" 2>&1
echo "head_fmt_exit=$?"

echo "== 3. base"
BASE=""
if test -d .git; then
    git show "${BASE_REF:-origin/main}:src/serve/decider.rs" > src/serve/decider.rs
    git show "${BASE_REF:-origin/main}:src/serve/mod.rs" > src/serve/mod.rs
    git show "${BASE_REF:-origin/main}:Cargo.lock" > Cargo.lock
    git show "${BASE_REF:-origin/main}:Cargo.toml" > Cargo.toml
    rm -f src/serve/decider_image_tests.rs
    BASE=1
elif test -f .base/decider.rs; then
    cp .base/decider.rs src/serve/decider.rs
    cp .base/mod.rs src/serve/mod.rs
    cp .base/Cargo.lock Cargo.lock
    cp .base/Cargo.toml Cargo.toml
    rm -f src/serve/decider_image_tests.rs
    BASE=1
fi
if test "$BASE" = 1; then
    cargo test --lib --locked > "$WORK/base-test.log" 2>&1
    echo "base_test_exit=$?"
    cargo clippy --lib --locked --no-deps -- -D warnings > "$WORK/base-clippy.log" 2>&1
    echo "base_clippy_exit=$?"
    cargo fmt --all -- --check > "$WORK/base-fmt.log" 2>&1
    echo "base_fmt_exit=$?"
else
    echo "base skipped (no git clone and no .base/ files)"
fi
