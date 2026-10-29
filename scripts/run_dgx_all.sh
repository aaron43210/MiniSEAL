#!/bin/bash
# Run full Qwen chain on the DGX: SFT -> DPO -> SEAL (each on the freest GPU).
# Pretrain is separate (start it in another terminal: bash scripts/run_dgx_pretrain.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/run_dgx_sft.sh
bash scripts/run_dgx_dpo.sh
bash scripts/run_dgx_seal.sh
echo "Qwen chain done: SFT + DPO + SEAL."
