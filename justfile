mod nix
mod dev 'architectures/decentralized/justfile'

default:
    just --list

# test inference network discovery (2 nodes in tmux)
test-inference-network:
    ./scripts/test-inference-network.sh

# format & lint-fix code
fmt:
    echo "deprecated, use 'nix fmt' instead..."
    sleep 5
    cargo clippy --fix --allow-staged --all-targets
    cargo fmt
    nixfmt .

build_book output-dir="../book":
    mdbook build peregrine-book -d {{ output-dir }}

# run an interactive development server for peregrine-book
serve_book:
    mdbook serve peregrine-book --open

clean_stale_images:
    docker rmi $(docker images -f dangling=true -q)

# Setup the infrastructure for testing locally using Docker.
setup_test_infra:
    cd architectures/decentralized/solana-coordinator && anchor build
    cd architectures/decentralized/solana-authorizer && anchor build
    just nix build_docker_solana_test_validator

# Setup the infrastructure for testing locally using Docker.
setup_python_test_infra:
    cd architectures/decentralized/solana-coordinator && anchor build
    cd architectures/decentralized/solana-authorizer && anchor build
    just nix build_docker_solana_test_validator

# Run inference node with a local model (requires Python venv with vLLM)
inference-node model="gpt2":
    RUST_LOG=info,peregrine_network=debug nix run .#peregrine-inference-node -- \
        --model-name {{ model }} \
        --discovery-mode n0 \
        --relay-kind n0

# Run gateway node (HTTP API for inference requests)
gateway-node:
    RUST_LOG=info,peregrine_network=debug nix run .#bin-peregrine-inference-node-gateway-node -- \
        --discovery-mode n0 \
        --relay-kind n0

run-docker-gateway-node *ARGS:
    just nix build_docker_gateway_node
    docker run -d {{ ARGS }} peregrine-gateway-node

# Run full inference stack (gateway + inference node in tmux)
inference-stack model="gpt2":
    #!/usr/bin/env bash
    set -euo pipefail

    if ! command -v tmux &> /dev/null; then
        echo "Error: tmux is required but not installed"
        exit 1
    fi

    SESSION="peregrine-inference"
    GATEWAY_URL="http://localhost:8000"

    tmux kill-session -t $SESSION 2>/dev/null || true

    echo "Building gateway and inference node..."
    nix build .#bin-peregrine-inference-node-gateway-node .#peregrine-inference-node

    echo "Starting gateway node..."
    tmux new-session -d -s $SESSION -n gateway
    tmux send-keys -t $SESSION:gateway "RUST_LOG=info,peregrine_network=debug nix run .#bin-peregrine-inference-node-gateway-node -- --discovery-mode local" C-m

    echo "Waiting for gateway HTTP server to be ready..."
    for i in $(seq 1 30); do
        if curl -sf "$GATEWAY_URL/bootstrap" > /dev/null 2>&1; then
            echo "Gateway ready"
            break
        fi
        sleep 1
    done

    if ! curl -sf "$GATEWAY_URL/bootstrap" > /dev/null 2>&1; then
        echo "Error: Gateway failed to start"
        exit 1
    fi

    echo "Starting inference node (bootstrapping from $GATEWAY_URL)..."
    tmux new-window -t $SESSION -n inference
    tmux send-keys -t $SESSION:inference "RUST_LOG=info,peregrine_network=debug nix run .#peregrine-inference-node -- --model-name {{ model }} --discovery-mode local --bootstrap-url $GATEWAY_URL" C-m

    tmux new-window -t $SESSION -n test
    tmux send-keys -t $SESSION:test "echo 'Test inference with:'; echo 'curl -X POST http://127.0.0.1:8000/v1/chat/completions -H \"Content-Type: application/json\" -d '\"'\"'{\"messages\": [{\"role\": \"user\", \"content\": \"Hello, world!\"}], \"max_tokens\": 50}'\"'\"''" C-m

    echo "Inference stack running in tmux session '$SESSION'"
    echo "Windows: gateway, inference, test"
    echo ""
    echo "To attach: tmux attach -t $SESSION"
    echo "To kill:   tmux kill-session -t $SESSION"
    echo ""
    tmux attach -t $SESSION

# Test inference via HTTP (requires inference stack to be running)
test-inference prompt="Hello, world!" max_tokens="50":
    curl -X POST http://127.0.0.1:8000/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"messages": [{"role": "user", "content": "{{ prompt }}"}], "max_tokens": {{ max_tokens }}}'

# Run end-to-end test: start nodes, send request, verify response
test-inference-e2e model="gpt2" prompt="Hello, world!":
    ./scripts/test-inference-e2e.sh "{{ model }}" "{{ prompt }}"

# Test dynamic model loading with multiple nodes (gateway + 2 inference nodes)
test-model-loading initial_model="gpt2":
    #!/usr/bin/env bash
    set -euo pipefail

    # Check if tmux is available
    if ! command -v tmux &> /dev/null; then
        echo "Error: tmux is required but not installed"
        exit 1
    fi

    SESSION="peregrine-model-loading"
    GATEWAY_PEER_FILE="/tmp/peregrine-gateway-peer.json"

    # Clean up old peer file
    rm -f "$GATEWAY_PEER_FILE"

    # Kill existing session if it exists
    tmux kill-session -t $SESSION 2>/dev/null || true

    echo "Building gateway and inference node..."
    nix build .#bin-peregrine-inference-node-gateway-node .#peregrine-inference-node

    echo "Starting gateway node (bootstrap node)..."

    # Create new session with gateway
    tmux new-session -d -s $SESSION -n gateway
    tmux send-keys -t $SESSION:gateway "PEREGRINE_GATEWAY_ENDPOINT_FILE=$GATEWAY_PEER_FILE RUST_LOG=info,peregrine_network=debug nix run .#bin-peregrine-inference-node-gateway-node -- --discovery-mode local --relay-kind n0" C-m

    # Wait for gateway to start
    echo "Waiting for gateway to initialize..."
    for i in $(seq 1 30); do
        if [ -f "$GATEWAY_PEER_FILE" ]; then
            echo "Gateway peer file created"
            break
        fi
        sleep 1
    done

    if [ ! -f "$GATEWAY_PEER_FILE" ]; then
        echo "Error: Gateway failed to create peer file"
        exit 1
    fi

    sleep 2
    echo "Gateway ready"

    # Start inference node 1 with initial model
    echo "Starting inference node 1 (with model: {{ initial_model }})..."
    tmux new-window -t $SESSION -n node1
    tmux send-keys -t $SESSION:node1 "PEREGRINE_GATEWAY_BOOTSTRAP_FILE=$GATEWAY_PEER_FILE RUST_LOG=info,peregrine_network=debug nix run .#peregrine-inference-node -- --model-name {{ initial_model }} --discovery-mode local --relay-kind n0 --tensor-parallel-size 1 --gpu-memory-utilization 0.35" C-m

    # Start inference node 2 without model (idle mode)
    echo "Starting inference node 2 (idle mode - no initial model)..."
    tmux new-window -t $SESSION -n node2
    tmux send-keys -t $SESSION:node2 "PEREGRINE_GATEWAY_BOOTSTRAP_FILE=$GATEWAY_PEER_FILE RUST_LOG=info,peregrine_network=debug nix run .#peregrine-inference-node -- --discovery-mode local --relay-kind n0 --tensor-parallel-size 1 --gpu-memory-utilization 0.35" C-m

    sleep 5
    echo ""
    echo "All nodes started"
    echo ""

    # Create test window with instructions
    tmux new-window -t $SESSION -n test
    tmux send-keys -t $SESSION:test "cat << 'EOF'" C-m
    tmux send-keys -t $SESSION:test "═══════════════════════════════════════════════════════════════" C-m
    tmux send-keys -t $SESSION:test "  Dynamic Model Loading Test" C-m
    tmux send-keys -t $SESSION:test "═══════════════════════════════════════════════════════════════" C-m
    tmux send-keys -t $SESSION:test "" C-m
    tmux send-keys -t $SESSION:test "Status:" C-m
    tmux send-keys -t $SESSION:test "  • Gateway: running on http://127.0.0.1:8000" C-m
    tmux send-keys -t $SESSION:test "  • Node 1: {{ initial_model }}" C-m
    tmux send-keys -t $SESSION:test "  • Node 2: idle (no model)" C-m
    tmux send-keys -t $SESSION:test "" C-m
    tmux send-keys -t $SESSION:test "Test 1: Send inference request with current model" C-m
    tmux send-keys -t $SESSION:test "────────────────────────────────────────────────────────────────" C-m
    tmux send-keys -t $SESSION:test "curl -X POST http://127.0.0.1:8000/v1/chat/completions \\\\" C-m
    tmux send-keys -t $SESSION:test "  -H 'Content-Type: application/json' \\\\" C-m
    tmux send-keys -t $SESSION:test "  -d '{\"messages\": [{\"role\": \"user\", \"content\": \"Hello!\"}], \"max_tokens\": 50}'" C-m
    tmux send-keys -t $SESSION:test "" C-m
    tmux send-keys -t $SESSION:test "Test 2: Load new model on all nodes" C-m
    tmux send-keys -t $SESSION:test "────────────────────────────────────────────────────────────────" C-m
    tmux send-keys -t $SESSION:test "curl -X POST http://127.0.0.1:8000/admin/load-model \\\\" C-m
    tmux send-keys -t $SESSION:test "  -H 'Content-Type: application/json' \\\\" C-m
    tmux send-keys -t $SESSION:test "  -d '{\"model_name\": \"gpt2\", \"source_type\": \"huggingface\"}'" C-m
    tmux send-keys -t $SESSION:test "" C-m
    tmux send-keys -t $SESSION:test "Expected: Both nodes reload with new model" C-m
    tmux send-keys -t $SESSION:test "" C-m
    tmux send-keys -t $SESSION:test "Test 3: Send inference with new model" C-m
    tmux send-keys -t $SESSION:test "────────────────────────────────────────────────────────────────" C-m
    tmux send-keys -t $SESSION:test "(Use same command as Test 1)" C-m
    tmux send-keys -t $SESSION:test "" C-m
    tmux send-keys -t $SESSION:test "Navigation:" C-m
    tmux send-keys -t $SESSION:test "  • Switch windows: Ctrl-b then 0/1/2/3" C-m
    tmux send-keys -t $SESSION:test "    0=gateway, 1=node1, 2=node2, 3=test" C-m
    tmux send-keys -t $SESSION:test "  • Exit tmux: Ctrl-b then d" C-m
    tmux send-keys -t $SESSION:test "  • Kill session: tmux kill-session -t peregrine-model-loading" C-m
    tmux send-keys -t $SESSION:test "═══════════════════════════════════════════════════════════════" C-m
    tmux send-keys -t $SESSION:test "EOF" C-m

    # Attach to session
    echo "Starting multi-node test in tmux session '$SESSION'"
    echo "Windows: gateway, node1, node2, test"
    echo ""
    echo "To attach: tmux attach -t $SESSION"
    echo "To kill: tmux kill-session -t $SESSION"
    echo ""
    tmux attach -t $SESSION
