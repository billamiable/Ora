#!/usr/bin/env bash
# One station and one scheduler at a time. Private outputs include RGB and weights.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Select one idle GPU}" "${SGLANG_PYTHON:?Set SGLANG_PYTHON}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* && $# == 3 ]] || { echo "Usage: ablate_online_rl.sh BASE DRAFT OUTPUT";exit 1; }
base=$(realpath "$1")
draft=$(realpath "$2")
q=$(realpath -m "$3")
mkdir "$q"
export ABC_ROOT=${ABC_ROOT:-"$PWD/ora/external/abc-rigor"}
export ABC_PYTHON=${ABC_PYTHON:-"$PWD/envs/abc-sim/.venv/bin/python"}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PLAYGROUND_PRECISION=fp8 OMNI_VISION_PREENCODE=0 OMNI_GDN_PREFILL_GRAPH=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DFLASH_GUARD_V2=0 DFLASH_LIGHT_ACCEPT=1 OMNI_VISION_GRAPH=1 DFLASH_ACTION_SKIP=1
export DFLASH_TAIL_GRAPH=0 DFLASH_APPEND_GRAPH=1 DFLASH_GDN_FOLD=1 DFLASH_SHORT_BLOCK=4
export OMNI_ACTION_HEAD=1 DFLASH_GREEDY_DRAFTS=1
unset ORA_FORCE_TOKENS
sample_pair() {
    local queue="$q/$1"
    mkdir "$queue"
    unset ORA_SCORE_TAP
    if [[ "$1" != online && "${ORA_AUDIT:-0}" == 1 ]]; then
        export ORA_SCORE_TAP="$queue/taps"
    fi
    "$SGLANG_PYTHON" - "$queue" "$q/online/pair" <<'PY'
import json,sys,os
from pathlib import Path
p=Path(sys.argv[1])
data=dict(name="pair",size=2,chunks=24,seed=1200,keep_frames=True)
if os.getenv("ORA_FORCE_TOKENS"):
    data.update(replay=sys.argv[2],keep_frames=False)
(p/"command-0.json").write_text(json.dumps(data))
(p/"command-1.json").write_text(json.dumps(dict(stop=True)))
PY
    "$SGLANG_PYTHON" -m ora.rl.online.service --checkpoint "$base" --draft "$2" \
        --clients 1 --queue "$queue" --port "${ORA_RL_PORT:-19805}"
}
sample_pair online "$draft"
"$SGLANG_PYTHON" -m ora.rl.online.ablation prepare --online "$q/online/pair" --draft "$draft" --output "$q/dense"
export ORA_FORCE_TOKENS="$q/dense/tokens.json"
sample_pair fp8 "$draft"
export PLAYGROUND_PRECISION=bf16
sample_pair bf16 "$q/dense"
unset ORA_FORCE_TOKENS ORA_SCORE_TAP
"$SGLANG_PYTHON" -m ora.rl.online.ablation compare --base "$base" --online "$q/online/pair" \
    --fp8 "$q/fp8/pair" --bf16 "$q/bf16/pair" --output "$q/paired.json"

if [[ "${ORA_AUDIT:-0}" == 1 ]]; then
    for mode in fp8 bf16; do
        opts=()
        if [[ "$mode" == bf16 ]]; then opts+=(--bf16); fi
        "$SGLANG_PYTHON" -m ora.rl.online.score_audit --base "$base" \
            --replay "$q/$mode/pair" --taps "$q/$mode/taps" \
            --output "$q/audit-$mode.json" "${opts[@]}"
    done
fi
