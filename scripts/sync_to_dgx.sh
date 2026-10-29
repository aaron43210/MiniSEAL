#!/bin/bash
# Sync repo from Mac to DGX. Run on your Mac. Override host: DGX=user@ip bash scripts/sync_to_dgx.sh
set -euo pipefail
DGX="${DGX:-sods.capstone01@192.168.6.21}"
SRC="$(cd "$(dirname "$0")/.." && pwd)/"
# No --delete: never remove DGX files. Skip training outputs so a thin local
# copy can't overwrite/clobber the DGX weights.
rsync -avz \
  --exclude '.git' --exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' \
  --exclude 'ckpts/' --exclude 'model_weights/' --exclude 'runs/' \
  "$SRC" "$DGX:~/self_owned_llm/"
echo "Synced to $DGX:~/self_owned_llm/"
