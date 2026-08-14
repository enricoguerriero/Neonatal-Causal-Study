#!/usr/bin/env bash
# Run the full pipeline in dependency order. Each stage caches to outputs/.
set -euo pipefail
export PYTHONPATH=src

for stage in panel identify cohort block3 falsify transport discovery power figures; do
  echo "=== $stage"
  python "src/$stage.py"
done

echo "=== tests"
pytest -q
echo
echo "Done. Tables in outputs/tables, figures in outputs/figures."
