"""Isolated local ABC processes and one versioned SGLang scheduler."""

import argparse
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from .train import require_idle

ROOT = Path(__file__).resolve().parents[3]


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def service():
    parser = argparse.ArgumentParser()
    for name in ("checkpoint", "draft", "queue"):
        parser.add_argument("--" + name, required=True, type=Path)
    for k, d in dict(version=0, port=19720, clients=16).items():
        parser.add_argument("--" + k, type=int, default=d)
    args = parser.parse_args()
    env = dict(os.environ)
    require_idle(env["CUDA_VISIBLE_DEVICES"].split(","))
    q = args.queue.resolve()
    for key in ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"]:
        env.pop(key, None)
    with ExitStack() as stack:

        def launch(cmd, environ, name):
            log = stack.enter_context((q / f"{name}.log").open("w"))
            proc = subprocess.Popen(cmd, env=environ, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, proc)
            return proc

        sim = dict(env, MUJOCO_GL="egl", ABC_PREFETCH="0", PYTHONPATH=f"{ROOT}:{env['ABC_ROOT']}")
        env.update(
            ORA_RL_POOL="1",
            PYTHONPATH=f"{ROOT}/serving/sglang/overlay:{ROOT}/serving/sglang:{ROOT}:{env.get('PYTHONPATH', '')}",
            SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE=f"file://{q}/init",
        )
        engine = launch([sys.executable, "-u", "-m", "ora.rl.online.launch", *sys.argv[1:]], env, "engine")
        procs = []
        for i in range(args.clients):
            monitor = env.get("ORA_STATION_MONITOR")
            wrapper = [monitor, "station", str(q / f"sim-{i}")] if monitor else []
            procs.append(
                launch(
                    [
                        env["ABC_PYTHON"],
                        "-u",
                        *wrapper,
                        "ora/playground/station_server.py",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(args.port + i),
                        "--adapter",
                        "abc_da",
                        "--variant",
                        "abc_crank",
                        "--no-view",
                        "--task",
                        "load_plates_into_dish_rack",
                        "--seed",
                        "0",
                        "--preset",
                        "abc-sim",
                        "--sim-clock",
                        "lockstep",
                    ],
                    sim,
                    f"abc-{i}",
                )
            )
            time.sleep(0.2)
        while engine.poll() is None:
            if any(p.poll() is not None for p in procs):
                raise RuntimeError("ABC process failed")
            time.sleep(0.5)
        code = engine.returncode
    (q / "exit").write_text(str(code))
    raise SystemExit(code)


if __name__ == "__main__":
    service()
