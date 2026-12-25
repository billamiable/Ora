"""A single group split across four permanent single-GPU inference replicas."""

import hashlib
import json
import os
from time import perf_counter

from .train import await_file, read, write


def same_signature(proofs, expected, previous):
    fields = ("weights", "scales", "action", "proposal", "draft_scale", "checked", "bindings", "scale_count")
    first = proofs[0]
    if (
        len(proofs) != 4
        or any(p["initializations"] != 1 for p in proofs)
        or len({p["scheduler_pid"] for p in proofs}) != 4
    ):
        raise RuntimeError("Missing or duplicate workers")
    if any(p[k] != first[k] for p in proofs for k in fields):
        raise RuntimeError("Replicas disagree")
    if any(first["weights"][k] != v for k, v in expected.items()):
        raise RuntimeError("Published policy differs from actor")
    if previous:
        if any(
            p["scheduler_pid"] != old["scheduler_pid"]
            or p["engine_pid"] != old["engine_pid"]
            or p["version"] != old["version"] + 1
            for p, old in zip(proofs, previous, strict=True)
        ):
            raise RuntimeError("Restarted replica or unexpected version")
        # An unchanged row maximum can give the same scale despite a
        # changed FP8 payload. hot.verify compares all recomputed scales.
        for k in ("action", "proposal"):
            if first[k] == previous[0][k]:
                raise RuntimeError(f"Unchanged {k}")


class Fleet:
    def __init__(self, args, devices, launch, out, record, note):
        self.out, self.args, self.record, self.note = out, args, record, note
        self.version = -1
        self.next_id = 0
        self.seed = args.seed
        self.workers = []
        self.paths = []
        self.first = None
        self.proofs = []
        self.last_probe = None
        record["publications"] = []
        record["mode"] = "hot"
        for i, dev in enumerate(devices):
            q = out / f"replica-{i}"
            q.mkdir()
            self.paths.append(q)
            record["engines"].append(dict(replica=i, clients=4, start=perf_counter()))
            self.workers.append(
                launch(
                    q.name,
                    [
                        "-m",
                        "ora.rl.online.service",
                        "--queue",
                        q,
                        "--clients",
                        4,
                        "--checkpoint",
                        args.checkpoint.resolve(),
                        "--draft",
                        args.draft.resolve(),
                        "--port",
                        args.port + i * 4,
                    ],
                    dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=dev,
                        ORA_HOT_BASE=str(args.checkpoint.resolve()),
                        SGLANG_QWEN35_PACKED_IN_PROJ="0",
                    ),
                )
            )
        for q, e in zip(self.paths, record["engines"], strict=True):
            e["ready"] = await_file(q / "ready.json", self.workers)
        note()

    def broadcast(self, jobs):
        if len(jobs) != len(self.workers) or any(p.poll() is not None for p in self.workers):
            raise RuntimeError("Incomplete fleet")
        for q, job in zip(self.paths, jobs, strict=True):
            write(q / f"command-{self.next_id}.json", job)
        self.next_id += 1

    def publish(self, weights):
        version = self.version + 1
        event = dict(version=version, start=perf_counter())
        self.broadcast([dict(publish=version)] * 4)
        proofs = [await_file(q / f"ack-{version}.json", self.workers) for q in self.paths]
        same_signature(proofs, weights[version], self.proofs)
        if any(p["version"] != version for p in proofs):
            raise RuntimeError("Out-of-version ack")
        event.update(acks=proofs, end=perf_counter())
        self.proofs = proofs
        self.version = version
        self.record["publications"].append(event)
        print("All replicas acknowledged", version, event["end"] - event["start"], flush=True)
        self.note()
        self.canary(event)

    def canary(self, event):
        # One fixed-seed request chain on each replica. Compare only the
        # shared prefix, where the policy conditions on identical history.
        name = "canary" + str(self.version)
        start = perf_counter()
        # Identical first frames hit the embedding cache. The vision overlay
        # captures only on a repeated layout with uncached frames.
        self.broadcast([dict(name=name, seed=8600, size=1, chunks=8, version=self.version)] * 4)
        log = []
        initial = None
        for i, q in enumerate(self.paths):
            part = await_file(q / name / "group.json", self.workers)
            if initial is None:
                initial = part["initial"]
            if initial != part["initial"] or part["version"] != self.version:
                raise RuntimeError("Wrong probe scene/version")
            self.check_runtime(q, part, i)
            log.append(read(q / name / "8600.json")["probe"])
        if self.first is None:
            self.first = initial
        if self.first != initial:
            raise RuntimeError("Changed probe initial state")
        changes = []
        if self.last_probe:
            for old, new in zip(self.last_probe, log, strict=True):
                delta = []
                for j, (x, y) in enumerate(zip(old["ids"], new["ids"])):
                    if x != y:
                        break
                    delta.append(abs(old["logp"][j] - new["logp"][j]))
                if not delta or max(delta) == 0:
                    raise RuntimeError("Unverified behavior change")
                changes.append(dict(n=len(delta), max_abs=max(delta), mean_abs=sum(delta) / len(delta)))
        self.last_probe = log
        event["probe"] = dict(
            start=start,
            end=perf_counter(),
            changes=changes,
            signatures=[hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in log],
        )
        self.note()

    def warm(self, weights):
        # One request chain per slot initializes the hook before the v0 audit.
        self.broadcast([dict(name="warm", seed=9100 + i * 4, size=4, chunks=1, version=0) for i in range(4)])
        self.record["warm"] = [await_file(q / "warm/group.json", self.workers) for q in self.paths]
        self.publish(weights)

    def collect(self, label, probe=False):
        if self.version < 0:
            raise RuntimeError("Missing v0 audit")
        for repeat in range(self.args.max_groups):
            name = label + str(repeat) if repeat else label
            width = 1 if probe else 4
            chunks = self.args.probe_chunks if probe else self.args.chunks
            stage = self.out / name
            stage.mkdir()
            start = perf_counter()
            self.broadcast(
                [
                    dict(name=name, size=width, chunks=chunks, seed=self.seed + i * width, version=self.version)
                    for i in range(4)
                ]
            )
            parts = [await_file(q / name / "group.json", self.workers) for q in self.paths]
            rewards = []
            configs = []
            protocol = None
            for i, (p, q) in enumerate(zip(parts, self.paths, strict=True)):
                src = q / name
                if self.first is None:
                    self.first = p["initial"]
                if (
                    p["initial"] != self.first
                    or p["version"] != self.version
                    or len(p["rewards"]) != width
                    or p["first"] != self.seed + i * width
                ):
                    raise RuntimeError("Incorrect start state, version or seeds")
                cfg = read(src / "config.json")
                cfg.update(group_size=4 * width, seed=self.seed)
                configs.append(cfg)
                view = hashlib.sha256((src / "protocol.json").read_bytes()).hexdigest()
                if protocol is None:
                    protocol = view
                if protocol != view or configs[0] != cfg:
                    raise RuntimeError("Different protocol or sampling rules")
                for seed in range(p["first"], p["first"] + width):
                    for ext in ("pt", "json"):
                        f = f"{seed}.{ext}"
                        (stage / f).symlink_to(src / f)
                rewards.extend(p["rewards"])
                if not (start <= p["start"] < p["end"]):
                    raise RuntimeError("Pre-barrier sample")
                self.check_runtime(q, p, i)
            write(stage / "config.json", configs[0])
            (stage / "protocol.json").symlink_to(self.paths[0] / name / "protocol.json")
            group = dict(
                first=self.seed,
                version=self.version,
                initial=self.first,
                name=name,
                data=name,
                chunks=chunks,
                rewards=rewards,
                start=start,
                end=perf_counter(),
                parts=parts,
                status="probe" if probe else "mixed" if set(rewards) == {0, 1} else "uniform",
            )
            write(stage / "group.json", group)
            self.record["groups"].append(group)
            print("group", name, "v", self.version, rewards, group["end"] - start, flush=True)
            self.note()
            self.seed += 4 * width
            if group["status"] != "uniform":
                return group
        raise RuntimeError("Uniform groups exhausted")

    def check_runtime(self, q, part, i):
        rows = [
            r
            for r in map(json.loads, (q / "scheduler.jsonl").read_text().splitlines())
            if part["start"] <= r["start"] <= part["end"]
        ]
        ack = self.proofs[i]
        if not rows or any(r["version"] != self.version or r["pid"] != ack["scheduler_pid"] for r in rows):
            raise RuntimeError("Version violation in live execution")
        if not any(r["extend"] and r["graph"] for r in rows) or not any(
            r["graph"] and r["short"] and r["subhead"] for r in rows
        ):
            raise RuntimeError("Prefill or short path not observed")
        if not any(r["graph"] and not r["extend"] and not r["short"] for r in rows):
            raise RuntimeError("Missing speculative long graph")
        if not any(r.get("vision", {}).get("replays", 0) for r in rows):
            raise RuntimeError("No vision graph")
        if not any(r.get("weights") == ack["weights"] and r["backend"] == "fa3" for r in rows):
            raise RuntimeError("Live policy not verified")

    def close(self):
        start = perf_counter()
        self.broadcast([dict(stop=True)] * 4)
        for p, e in zip(self.workers, self.record["engines"], strict=True):
            if p.wait(timeout=180) != 0:
                raise RuntimeError("Inference shutdown failed")
            e.update(stop=start, end=perf_counter())
