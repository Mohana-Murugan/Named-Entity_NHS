#!/usr/bin/env bash
# Always use the project venv Streamlit (avoids system Python 3.13 segfaults).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Missing venv python at $PY"
  exit 1
fi
export NHS_NER_FORCE_CPU=1
export TOKENIZERS_PARALLELISM=false
exec "$PY" -m streamlit run app.py --server.port "${1:-8501}" --browser.gatherUsageStats false
