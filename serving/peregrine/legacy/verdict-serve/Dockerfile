# tim-serve, minimized: Alpine/musl builder -> a fully static binary -> Alpine runtime. No
# OpenSSL anywhere in this dependency tree (confirmed: `grep openssl Cargo.lock` — empty; TLS
# is rustls+ring, pure Rust + a small asm/C shim `ring` builds itself, no system OpenSSL to
# link against, which is what makes musl painless here). Build requires ./vendor to already
# exist (run tools/vendor against a fold-monorepo checkout first — this image does NOT vendor
# on its own, see README.md).
#
#   cargo run --release --manifest-path tools/vendor/Cargo.toml
#   docker build -t tim-serve .

FROM rust:1-alpine AS builder
WORKDIR /build

# musl-dev + build-base: the C toolchain `ring` (rustls' crypto backend) needs at build time
# for its small asm/C core -- not a library link, just a compiler. git: hashtrinity is a real
# `git`+`rev` Cargo dependency (see .cargo/config.toml's net.git-fetch-with-cli -- cargo's
# bundled libgit2 can't fetch an exact SHA from GitHub reliably, shells out to this instead).
# No openssl-dev: nothing in this tree links against it (see header comment).
RUN apk add --no-cache musl-dev build-base git

COPY .cargo ./.cargo
COPY Cargo.toml Cargo.lock* ./
COPY src ./src
COPY vendor ./vendor

# rust:1.82-alpine's default target IS x86_64-unknown-linux-musl already (that's the whole
# point of the alpine variant) -- no separate `rustup target add` / cross step needed.
RUN cargo build --release --offline || cargo build --release
RUN strip target/release/tim-serve

FROM alpine:3.20 AS runtime
WORKDIR /app

# sqlite3: /screen/state's screenpipe reader shells out to it, at runtime. wget: alpine's
# BusyBox already ships it, so the healthcheck costs nothing extra (skip installing curl --
# it alone is bigger than the rest of this runtime image combined).
RUN apk add --no-cache ca-certificates sqlite

COPY --from=builder /build/target/release/tim-serve /usr/local/bin/tim-serve

# Computer-use (`POST /act`) shells out to the `orca` CLI, which talks to a running Orca desktop
# app over a local socket -- that only exists on a host actually running Orca. It is NOT
# available inside this container and `/act` will fail closed (orca_spawn_failed) unless `orca`
# is bind-mounted in AND the host socket is reachable. Screen observation (`/screen/state`)
# similarly needs a real screenpipe data dir mounted at SCREENPIPE_DATA_DIR to return anything
# but "not running" -- both fail honestly rather than fabricate output; see main.rs's own doc.
ENV TIM_ADDR=0.0.0.0:4190
ENV SCREENPIPE_DATA_DIR=/data/screenpipe
ENV SCRATCH_DIR=/data/scratch

EXPOSE 4190
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD wget -q -O- http://127.0.0.1:4190/health || exit 1

ENTRYPOINT ["/usr/local/bin/tim-serve"]
CMD ["serve", "--addr", "0.0.0.0:4190", "--screenpipe-dir", "/data/screenpipe", "--scratch-dir", "/data/scratch"]
