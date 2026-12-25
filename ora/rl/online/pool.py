"""Long-lived streaming rollout engine. Each worker owns exactly one simulator."""

import argparse
import asyncio
import importlib.metadata
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter

import torch

from . import fast, station


def write(path, data):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(data, allow_nan=False))
    t.replace(path)


def record(folder, ep, slot):
    start = perf_counter()
    seed = ep["seed"]
    torch.save(ep, folder / f"{seed}.pt")
    stats = {k: v for k, v in ep.items() if k != "turns"}
    if os.getenv("ORA_HOT_BASE") and folder.name.startswith("canary"):
        first = ep["turns"][0]
        stats["probe"] = dict(ids=first["generated"][1:-2], logp=first["logp"][1:-2])
    stats.update(slot=slot, save=perf_counter() - start, end=perf_counter())
    stats["turns"] = [
        {
            **{
                k: t[k]
                for k in (
                    "kind",
                    "chunk",
                    "start",
                    "end",
                    "prep",
                    "generate",
                    "decode",
                    "rid",
                    "image",
                    "feature",
                    "control",
                    "resident_before",
                    "resident_after",
                )
            },
            "head_seconds": t.get("head_seconds", 0.0),
            "wait": t.get("wait", 0.0),
            "spec": t["spec"],
            "count": len(t["generated"]),
            "input": len(t["input_ids"]),
        }
        for t in ep["turns"]
    ]
    write(folder / f"{seed}.json", stats)
    return stats


async def run(args, engine, policy, cfg):
    import sglang
    import sitecustomize

    from ora.rl.rollout.sglang_serving import serving_runtime_identity

    ready = perf_counter()
    identity = serving_runtime_identity()
    async with AsyncExitStack() as stack:
        envs = []
        for i in range(args.clients):
            for _ in range(360):
                try:
                    env = await stack.enter_async_context(station.ABC(args.port + i, station.PLATES))
                    break
                except ConnectionRefusedError:
                    await asyncio.sleep(1)
            else:
                raise RuntimeError("Station unavailable")
            envs.append(env)
        write(
            args.queue / "ready.json",
            dict(
                engine_ready=ready,
                revision=identity["revision"],
                patch=identity["sha256"],
                source=sglang.__file__,
                overlay=sitecustomize.__file__,
                cuda=torch.version.cuda,
                connected=perf_counter(),
                sglang=importlib.metadata.version("sglang"),
                torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(),
            ),
        )
        print("ready", args.clients, flush=True)
        expected = None
        for index in range(64):
            request = args.queue / f"command-{index}.json"
            for _ in range(14400):
                if request.is_file():
                    break
                await asyncio.sleep(0.25)
            job = json.loads(request.read_text())
            if job.get("stop"):
                return
            if "publish" in job:
                v = job["publish"]
                if not os.getenv("ORA_HOT_BASE") or v not in (args.version, args.version + 1):
                    raise RuntimeError("Invalid version transition")
                submitted = perf_counter()
                engine.collective_rpc("ora_hot_publish", version=v)
                ack = json.loads((args.queue / f"proof-{v}.json").read_text())
                ack.update(
                    submitted=submitted,
                    engine_pid=os.getpid(),
                    initializations=fast.INITIALIZATIONS,
                    confirmed=perf_counter(),
                )
                args.version = v
                write(args.queue / f"ack-{v}.json", ack)
                continue
            if os.getenv("ORA_HOT_BASE") and job["version"] != args.version:
                raise RuntimeError("Request for uncommitted version")
            start = perf_counter()
            folder = args.queue / job["name"]
            folder.mkdir()
            config = argparse.Namespace(
                scene=0,
                objects=1,
                version=args.version,
                seed=job["seed"],
                keep_frames=job.get("keep_frames", False),
                temperature=0.25,
                text_temperature=0.65,
                chunks=job["chunks"],
                group_size=job["size"],
                score_centering=os.getenv("ORA_CENTERED") == "1",
            )
            write(folder / "config.json", vars(config))
            (folder / "protocol.json").write_text(policy.protocol.model_dump_json())

            # One coroutine per station, even when collecting more than one wave.
            async def worker(i, env):
                nonlocal expected
                rows = []
                for j in range(i, config.group_size, args.clients):
                    if "replay" in job:
                        from .ablation import Playback

                        env = Playback(Path(job["replay"]), config.seed + j)
                    ep = await fast.episode(engine, policy, cfg, env, config, config.seed + j, expected)
                    if expected is None:
                        expected = ep["initial"]
                    if ep["initial"] != expected:
                        raise RuntimeError("Different ABC initial images/state")
                    if ep["chunks"] != config.chunks and ep["turns"][-1]["kind"] != "done":
                        raise RuntimeError("Incomplete horizon")
                    print("result", ep["seed"], ep["reward"], round(ep["wall"], 3), flush=True)
                    rows.append(await asyncio.to_thread(record, folder, ep, i))
                    del ep
                return rows

            async with asyncio.TaskGroup() as tg:
                tasks = [tg.create_task(worker(i, env)) for i, env in enumerate(envs)]
            rows = sorted([ep for task in tasks for ep in task.result()], key=lambda ep: ep["seed"])
            rewards = [r["reward"] for r in rows]
            validate(folder, rows, args.queue / "scheduler.jsonl", args.version)
            write(
                folder / "group.json",
                dict(
                    start=start,
                    end=perf_counter(),
                    rewards=rewards,
                    initial=expected,
                    version=args.version,
                    first=config.seed,
                    chunks=config.chunks,
                    name=job["name"],
                ),
            )
            print("group", job["name"], rewards, flush=True)


def validate(folder, rows, scheduler, version):
    from .isolation import check

    write(folder / "checks.json", check(rows, scheduler, version))


def main():
    p = argparse.ArgumentParser()
    for k in ("queue", "checkpoint", "draft"):
        p.add_argument("--" + k, type=Path, required=True)
    for k, d in dict(port=19720, clients=16, version=0).items():
        p.add_argument("--" + k, type=int, default=d)
    args = p.parse_args()
    os.environ["ORA_RL_STATS"] = str(args.queue / "scheduler.jsonl")
    os.environ["ORA_RL_POOL"] = "1"
    engine, policy, cfg = fast.start(args.checkpoint, args.draft, clients=args.clients)
    try:
        engine.loop.run_until_complete(run(args, engine, policy, cfg))
    finally:
        engine.shutdown()
