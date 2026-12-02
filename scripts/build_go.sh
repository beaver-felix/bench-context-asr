#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT_DIR/bin"

echo "[build_go] Building static linux/amd64 binary -> $ROOT_DIR/bin/bench-asr"
(
    cd "$ROOT_DIR/go"
    CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -o "$ROOT_DIR/bin/bench-asr" ./cmd/bench-asr
)
ls -lh "$ROOT_DIR/bin/bench-asr"
