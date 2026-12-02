#!/usr/bin/env bash
# Tests, original results, local experiment, local results. Safe to rerun (resumes).
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p original_results local_results
run() { docker compose run --rm -T \
  -v ./original_results:/app/original_results:z -v ./local_results:/app/local_results:z app "$@"; }
step() { echo; echo "=== $(date +%T) $*"; }
step build;            docker compose build app || exit 1
docker compose up -d || exit 1
step download;         run python -m se.cli download || exit 1
step tests;            run python -m pytest -q; tests=$?
step original_results; run python scripts/export_results.py original; original=$?
step "local experiment";    run python -m se.cli run --n 20 --samples 10 --name qwen3-8b_triviaqa_20; local_run=$?
step local_results;    run python scripts/export_results.py local; local_export=$?
step git;              git status --short
step "DONE: tests=$tests original=$original run=$local_run local=$local_export (0 = success)"
