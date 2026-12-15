#!/usr/bin/env bash
# Run every step in order. Each training run saves a checkpoint after every epoch,
# so running this script again continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
[ -f results/lr_selection.json ] && grep -q '"tiny"' results/lr_selection.json || "$PY" -m experiments.select_lr tiny
grep -q '"cifar10"' results/lr_selection.json || "$PY" -m experiments.select_lr cifar10
"$PY" -m experiments.depth_cifar10
"$PY" -m experiments.depth_vs_residual_tiny
"$PY" -m experiments.evaluate
"$PY" -m experiments.figures
