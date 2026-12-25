"""Two-step online experiment with a bounded, one-group lookahead."""

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]


def check_engine(directory):
    records = list(map(json.loads, (directory / "scheduler.jsonl").read_text().splitlines()))
    prefill = [r for r in records if r["extend"]]
    text = [r for r in records if not r["extend"] and not r["action"]]
    action = [r for r in records if r["action"] and not r["extend"]]
    verify_errors = [r["max_verify_error"] for r in records if "max_verify_error" in r]
    if not prefill or not text or not action or len(verify_errors) != len(records):
        raise RuntimeError(f"Missing DFlash evidence {len(verify_errors)}/{len(records)}")
    weights = records[0]["weights"]
    if not (
        records[0]["backend"] == "fa3"
        and weights["tensors"]
        and weights["per_token"]
        and all(r["short"] and r["subhead"] for r in action)
        and all(math.isfinite(e) and e < 1e-4 for e in verify_errors)
        and prefill[-1]["vision"]["replays"] > 0
    ):
        raise RuntimeError("Unverified FP8/FA3, vision, short path or speculative scores")
    graphs = {
        k: dict(calls=len(rows), replays=sum(r["graph"] for r in rows))
        for k, rows in (("prefill", prefill), ("text", text), ("action", action))
    }
    if not all(v["replays"] for v in graphs.values()):
        raise RuntimeError("Missing graph replay")
    return dict(weights=weights, graphs=graphs, vision=prefill[-1]["vision"], max_error=max(verify_errors))


def check_sync(before, after, initial, post):
    for key in ("fp8", "head"):
        if before["weights"][key] == after["weights"][key]:
            raise RuntimeError(f"Stale {key} in the new engine")
    if post["initial"] != initial or post["version"] != 1 or post["chunks"] < 1:
        raise RuntimeError("Missing fresh simulation on the same scene")


def require_idle(devices):
    query = [
        "nvidia-smi",
        "-i",
        ",".join(devices),
        "--query-gpu=memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    rows = subprocess.check_output(query, text=True).splitlines()
    if len(rows) != len(devices) or any(int(s.split(",")[0]) > 100 or int(s.split(",")[1]) != 0 for s in rows):
        raise RuntimeError(f"Requested GPUs are busy: {rows}")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def await_file(path, processes):
    start = perf_counter()
    while not path.is_file():
        for p in processes:
            if p.poll() is not None and not path.is_file():
                raise RuntimeError(f"Worker exited with {p.returncode} before {path.name}")
        if perf_counter() - start > 3600:
            raise TimeoutError(path.name)
        time.sleep(0.15)
    return read(path)


def reap(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def run(args):
    start = perf_counter()
    out = args.output.resolve()
    out.mkdir(parents=True)
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if args.score_centering and not args.hot:
        raise ValueError("Centered bypass is tested only in resident 4+4 mode")
    os.environ["ORA_CENTERED"] = "1" if args.score_centering else "0"
    rollout = 4 if args.hot else 1
    world = len(devices) - rollout
    if args.hot and (len(devices) != 8 or args.clients != 16):
        raise ValueError("Hot run requires exactly four rollout and four actor devices, 16 clients")
    if world < 1 or len(set(devices)) != len(devices) or 16 % world:
        raise ValueError("Use a dedicated rollout GPU and actor GPUs evenly dividing 16")
    if os.getenv("ORA_FORCE_TOKENS") or os.getenv("PLAYGROUND_PRECISION") != "fp8":
        raise ValueError("Expected online FP8, no teacher forcing")
    require_idle(devices)
    for port in range(args.port, args.port + args.clients):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    record = dict(start=start, groups=[], engines=[], attempts=[], devices=len(devices), clients=args.clients)

    record["score_centering"] = args.score_centering

    def note():
        write(out / "run.json", record)

    def launch(name, cmd, env):
        log = stack.enter_context((out / f"{name}.log").open("w"))
        proc = subprocess.Popen(
            [sys.executable, "-u", *map(str, cmd)],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        stack.callback(reap, proc)
        return proc

    base = args.checkpoint.resolve()
    seed = args.seed
    weights = []
    initial = None
    actor_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(devices[rollout:]),
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        PYTHONPATH=os.pathsep.join([str(ROOT), os.environ["MILES_ROOT"], os.getenv("PYTHONPATH", "")]),
    )

    if args.hot:
        actor_env["ORA_PUBLISH_LANGUAGE_ONLY"] = "1"
    else:
        actor_env.pop("ORA_PUBLISH_LANGUAGE_ONLY", None)

    def start_pool(version, clients):
        nonlocal engine, queue, idx, current
        queue = out / f"sample-{version}"
        queue.mkdir()
        idx = 0
        current = dict(version=version, clients=clients, start=perf_counter())
        record["engines"].append(current)
        engine = launch(
            queue.name,
            [
                "-m",
                "ora.rl.online.service",
                "--checkpoint",
                base if not version else out / f"v{version}",
                "--draft",
                args.draft.resolve(),
                "--clients",
                clients,
                "--queue",
                queue,
                "--version",
                version,
                "--port",
                args.port,
            ],
            dict(os.environ, CUDA_VISIBLE_DEVICES=devices[0]),
        )
        note()

    def finish_pool():
        current["stop"] = perf_counter()
        write(queue / f"command-{idx}.json", dict(stop=True))
        if engine.wait(timeout=180) != 0:
            raise RuntimeError("Engine failed on exit")
        current["end"] = perf_counter()
        note()

    def collect(label, probe=False):
        nonlocal idx, seed, initial
        ready = await_file(queue / "ready.json", [engine, actor] if not probe else [engine])
        current["ready"] = ready
        for i in range(args.max_groups):
            name = label if not i else label + str(i)
            n = 1 if probe else 16
            path = queue / name
            print("request", name, seed, flush=True)
            write(
                queue / f"command-{idx}.json",
                dict(name=name, size=n, chunks=args.probe_chunks if probe else args.chunks, seed=seed),
            )
            idx += 1
            group = await_file(path / "group.json", [engine] if probe else [engine, actor])
            if group["version"] != current["version"] or len(group["rewards"]) != n or group["first"] != seed:
                raise RuntimeError("Invalid group record")
            seed += n
            if initial is None:
                initial = group["initial"]
            if group["initial"] != initial:
                raise RuntimeError("Changed initial state")
            current["runtime"] = check_engine(queue)
            if any(current["runtime"]["weights"][k] != v for k, v in weights[current["version"]].items()):
                raise RuntimeError("Actor/rollout checkpoint mismatch")
            group["data"] = str(path.relative_to(out))
            group["status"] = "probe" if probe else "mixed" if set(group["rewards"]) == {0, 1} else "uniform"
            record["groups"].append(group)
            print("group", group, flush=True)
            note()
            if group["status"] != "uniform":
                return group
        raise RuntimeError("No mixed group in budget")

    def send(group):
        index = len(record["attempts"])
        job = dict(
            version=group["version"],
            actor=len(weights) - 1,
            data=group["data"],
            score_centering=args.score_centering,
            name="train-" + group["name"],
            weights=weights[group["version"]],
            sent=perf_counter(),
        )
        (out / job["name"]).mkdir()
        write(out / f"train-{index}.json", job)
        record["attempts"].append(job)
        note()

    def consume():
        attempt = record["attempts"][-1]
        path = out / attempt["name"]
        done = await_file(path / "done.json", [actor])
        attempt.update(done)
        ranks = [read(path / f"rank-{i}.json") for i in range(world)]
        if any(r["accepted"] != done["accepted"] or r["expected"] != weights[-1] for r in ranks):
            raise RuntimeError("Inconsistent ranks")
        if done["accepted"]:
            if any(r["updated"] != ranks[0]["updated"] for r in ranks):
                raise RuntimeError("Shard disagreement")
            weights.append(ranks[0]["updated"])
        attempt["consumed"] = perf_counter()
        note()
        return done["accepted"]

    engine = queue = current = idx = None
    with ExitStack() as stack:
        record["actor_start"] = perf_counter()
        actor = launch(
            "actor",
            [
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                world,
                "-m",
                "ora.rl.online.actor",
                "--base",
                base,
                "--output",
                out,
                "--chunks",
                args.chunks,
            ],
            actor_env,
        )
        if args.hot:
            from .fleet import Fleet

            fleet = Fleet(args, devices[:rollout], launch, out, record, note)
            engines = fleet.workers
        else:
            start_pool(0, args.clients)
            engines = [engine]
        info = [await_file(out / f"actor-{i}.json", [actor, *engines]) for i in range(world)]
        weights.append(info[0]["weights"])
        if any(r["weights"] != weights[0] for r in info):
            raise RuntimeError("v0 mismatch")
        if args.hot:
            fleet.warm(weights)
            collect = fleet.collect
        group_a = collect("A")
        send(group_a)
        group_b = collect("B")
        if not consume():
            raise RuntimeError("Rejected fresh A")
        send(group_b)
        if args.hot:
            fleet.publish(weights)
        else:
            finish_pool()
        if not consume():
            if not args.hot:
                start_pool(1, args.clients)
            group_c = collect("C")
            send(group_c)
            if not args.hot:
                finish_pool()
            if not consume():
                raise RuntimeError("Rejected fresh C")
        elif args.hot:
            collect("verify1", probe=True)
            if args.score_centering:
                # Reserve the same seed range as the baseline's 16-episode C.
                fleet.seed += args.clients - 4
        if args.hot:
            fleet.publish(weights)
            collect("verify", probe=True)
            fleet.close()
            write(out / "release.json", dict(version=2))
        if actor.wait(timeout=180) != 0 or len(weights) != 3:
            raise RuntimeError("Missing update")
        record["actor_end"] = perf_counter()
        if not args.hot:
            start_pool(2, 1)
            collect("verify", probe=True)
            finish_pool()
    record.update(end=perf_counter(), verified=True, weights=weights)
    record["wall"] = record["end"] - start
    note()
    print("Verified", record["wall"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "draft", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    for k, v in dict(seed=1200, port=19720, chunks=80, probe_chunks=32, clients=16, max_groups=3).items():
        p.add_argument("--" + k.replace("_", "-"), default=v, type=int)
    p.add_argument("--hot", action="store_true")
    p.add_argument(
        "--score-centering",
        action="store_true",
        help="Use bypass REINFORCE, top-32 centering and TIS instead of PPO and the old-policy KL gate",
    )
    args = p.parse_args()
    if not 1 <= args.clients <= 16 or min(args.chunks, args.probe_chunks, args.max_groups) < 1:
        p.error("Invalid budgets")
    run(args)


if __name__ == "__main__":
    main()
