#!/usr/bin/env bash
# Quiesa Memory 一键启动
set -e
cd "$(dirname "$0")"
[ -f config.json ] || cp config.example.json config.json
exec python3 -m quiesa_memory.server --config config.json --port "${PORT:-8090}"
