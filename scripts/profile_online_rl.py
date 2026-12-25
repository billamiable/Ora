"""Run the committed ABC loop under a local simulator and device monitor."""

import argparse
import functools
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from time import monotonic as now


def directory():
    return Path(os.environ["ORA_TRACE_DIR"])


def station_main():
    # Use the stock station and its physics thread. Only record intervals on the
    # local monotonic clock, including work that overlaps the next model call.
    from ora.playground import station_server

    sys.argv = sys.argv[3:]
    server = station_server.StationServer
    original = server._execute_streamed
    steps = []
    measured = set()
    log = (directory() / "sim.jsonl").open("a", buffering=1)

    def watch_step(cls):
        original_step = cls.step

        @functools.wraps(original_step)
        def instrumented(*args, **kwargs):
            t = now()
            value = original_step(*args, **kwargs)
            steps.append((t, now()))
            return value

        cls.step = instrumented
        measured.add(cls)

    async def execute(self, ws, m, *args):
        cls = type(self.adapter.env)
        if cls not in measured:
            watch_step(cls)
        start = now()
        result = await original(self, ws, m, *args)
        end = now()
        # Cut the list by length, not clear(), as another thread appends ticks.
        n = len(steps)
        finished = steps[:n]
        del steps[:n]
        log.write(json.dumps([m["id"], start, end, finished]) + "\n")
        return result

    def log_ready(*a, **kw):
        if a and str(a[0]).startswith("STATION_READY"):
            with (directory() / "ready.jsonl").open("a") as f:
                print(json.dumps({"ready": now()}), file=f)
        print(*a, **kw)

    station_server.print = log_ready
    server._execute_streamed = execute
    station_server.main()


def monitor(devices, stop):
    with (
        (directory() / "memory.jsonl").open("w") as f,
        subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                devices,
                "--query-gpu=index,memory.used,utilization.gpu,memory.total",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            text=True,
            stdout=subprocess.PIPE,
        ) as smi,
    ):
        try:
            for line in smi.stdout:
                print(json.dumps([now(), *map(int, line.split(","))]), file=f)
                if stop.is_set():
                    break
        finally:
            smi.terminate()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "station":
        path = Path(sys.argv[2])
        path.mkdir()
        os.environ["ORA_TRACE_DIR"] = str(path)
        station_main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "draft", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    p, other = parser.parse_known_args()
    root = Path(__file__).resolve().parents[1]
    output = p.output.resolve()
    output.mkdir(parents=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "ora/rl/online", "serving/sglang", "scripts/online_rl.sh"],
        check=True,
        cwd=root,
    )
    os.environ.update(ORA_TRACE_DIR=str(output), ORA_STATION_MONITOR=str(Path(__file__).resolve()))
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(os.environ["CUDA_VISIBLE_DEVICES"], stop))
    thread.start()
    try:
        start = now()
        subprocess.run(
            [
                "bash",
                "scripts/online_rl.sh",
                "--checkpoint",
                str(p.checkpoint.resolve()),
                "--draft",
                str(p.draft.resolve()),
                "--output",
                str(output / "run"),
                *other,
            ],
            check=True,
            cwd=root,
        )
        end = now()
    finally:
        stop.set()
        thread.join()
    (output / "process.json").write_text(
        json.dumps(
            dict(
                start=start,
                end=end,
                implementation=sha,
                device_order=list(map(int, os.environ["CUDA_VISIBLE_DEVICES"].split(","))),
            )
        )
    )


if __name__ == "__main__":
    main()
