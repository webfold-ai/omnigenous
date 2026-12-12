# Docker Peregrine

This folder contains the docker related files and scripts, mostly entrypoint scripts for the docker containers.
All the used docker images are created via nix docker-tools and can be found in `nix/docker.nix`.

The docker images support the Solana-side development and testing of the programs and the run-manager tooling.

## Docker images

## Peregrine Gateway Node

The `docker-peregrine-gateway-node` package builds the image for the gateway node that handles network
coordination between inference nodes and clients. It contains only the `gateway-node` binary and the
CA certificate bundle - no Python or GPU dependencies are required.

The binary (`bin-peregrine-inference-node-gateway-node`) is set as the direct entrypoint; no wrapper
shell script is used since the container does not include a shell. The gateway listens on port 8000
by default and requires no arguments.

## Peregrine Solana test validator

The `docker-peregrine-solana-test-validator` is meant to build a Solana validator image which is used for
testing the Solana programs. Its main task is to spawn the `solana-test-validator` and deploy the
coordinator and authorizer Solana programs.

The validator service is defined in `docker/test/docker-compose.yml`; the `run-manager` integration
tests drive runs against it.

## Creating a run

`docker/peregrine_client_create_run.sh` reads `config/client/.env` and creates a training run with
`run-manager` (`create-run`, `update-config`, then `set-paused --resume`).
