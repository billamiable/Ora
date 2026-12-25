#!/usr/bin/env bash
# Single-stream ABC sampling for one policy version.
set -euo pipefail
# Expandable segments need pidfd_getfd for CUDA IPC. Only the actor uses them.
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
cd "$(dirname "$0")/.."

abc=${ABC_PYTHON:-"$PWD/envs/abc-sim/.venv/bin/python"}
sg=${SGLANG_PYTHON:-"$PWD/envs/sglang/.venv/bin/python"}
abc_root=${ABC_ROOT:-"$PWD/ora/external/abc-rigor"}
port=${ORA_RL_PORT:-19908}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONPATH="$PWD/serving/sglang/overlay:$PWD/serving/sglang:$PWD${MILES_ROOT:+:$MILES_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${1:-} == --help ]]; then
    exec "$sg" -m ora.rl.online.launch --help
fi
[[ -x "$abc" && -x "$sg" && -d "$abc_root/abc_sim" ]] || {
    echo "Prepare the Ora SGLang and ABC environments first." >&2
    exit 1
}

mkdir -p logs
log=$(mktemp logs/ora-rl-abc.XXXXXXXX)
echo "ABC log: $log"
MUJOCO_GL=egl ABC_PREFETCH=0 PYTHONPATH="$PWD:$abc_root" "$abc" -u ora/playground/station_server.py \
    --host 127.0.0.1 --port "$port" --adapter abc_da --variant abc_crank --no-view \
    --task load_plates_into_dish_rack --seed 0 --preset abc-sim --sim-clock lockstep >"$log" 2>&1 &
station=$!
stop_station() {
    kill "$station" 2>/dev/null || true
    wait "$station" 2>/dev/null || true
}
trap stop_station EXIT
for ((i=0; i<300; i++)); do
    grep -q STATION_READY "$log" && break
    kill -0 "$station" 2>/dev/null || break
    sleep 1
done
if ! grep -q STATION_READY "$log"; then
    tail -30 "$log" >&2
    exit 1
fi

export PATH="$(dirname "$sg"):$PATH"
export SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE="file://$PWD/$log.rendezvous"
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo TP_SOCKET_IFNAME=lo
export MASTER_ADDR=127.0.0.1 SGLANG_HOST_IP=127.0.0.1 HOST_IP=127.0.0.1
"$sg" -u -m ora.rl.online.launch --port "$port" "$@"
