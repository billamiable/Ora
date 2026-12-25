"""Two online Dr. GRPO updates on one persistent actor."""

import argparse
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from miles.backends.training_utils.loss.hub.corrections import truncated_importance_sampling
from miles.backends.training_utils.loss.hub.math_utils import compute_policy_loss
from safetensors import safe_open
from safetensors.torch import save_file

from .audit import expected_weights
from .optimizer import ShardedAdam, Timeline
from .policy import LanguagePolicy
from .replay import load, metrics


def advantages(episodes):
    if len({e["initial"] for e in episodes}) != 1 or len({e["version"] for e in episodes}) != 1:
        raise ValueError("Expected the same initial scene and policy version")
    if len({e["seed"] for e in episodes}) != len(episodes):
        raise ValueError("Duplicate sample")
    rewards = [e["reward"] for e in episodes]
    if set(rewards) != {0, 1}:
        raise ValueError("A fresh, mixed binary-reward group is required")
    return [r - sum(rewards) / len(rewards) for r in rewards]


def objective(current, old, batch, advantage, world):
    # Distinguish two sources of mismatch. Use a fresh actor replay to measure
    # policy drift, and Miles TIS for the independent rollout-kernel gap.
    losses, clipped = compute_policy_loss(old - current, torch.full_like(old, advantage), 0.2, 0.2)
    corrected, stats = truncated_importance_sampling(
        argparse.Namespace(tis_clip_low=0.0, tis_clip=2.0), pg_loss=losses, log_ratio=old - batch.behavior
    )
    # Fixed decision budget: each response has at most 514 outputs.
    denominator = world * (batch.config["chunks"] + 16) * 514
    return corrected.sum() / denominator, dict(clip=clipped.mean().item(), tis_clip=stats["tis_clipfrac"].mean().item())


def family(name):
    if "embed_tokens" in name:
        return "embedding"
    if "linear_attn" in name:
        return "gdn"
    if "self_attn" in name:
        return "attention"
    if "mlp" in name:
        return "mlp"
    if name.startswith("head."):
        return "head"
    return "norm"


def publish(model, base, output):
    # SGLang quantizes every linear again at startup. Never edit packed tensors in place.
    output.mkdir()
    if os.getenv("ORA_PUBLISH_LANGUAGE_ONLY"):
        # Files live in a per-run tmpfs. No vision, graph or optimizer data is
        # sent. A job is posted to RPC only after the producer has closed it.
        start = perf_counter()
        state = {"model.language_model." + k: v.detach().cpu().contiguous() for k, v in model.net.state_dict().items()}
        state["lm_head.weight"] = model.head.weight.detach().cpu().contiguous()
        copied = perf_counter()
        save_file(state, output / "model.safetensors", metadata={"format": "pt"})
        write(
            output / "transfer.json",
            dict(start=start, copied=copied, end=perf_counter(), bytes=sum(v.nbytes for v in state.values())),
        )
        return
    for f in base.iterdir():
        if f.is_file() and f.suffix in {".json", ".pt", ".jinja"}:
            shutil.copyfile(f, output / f.name)
    state = {"model.language_model." + k: v.detach().cpu().contiguous() for k, v in model.net.state_dict().items()}
    state["lm_head.weight"] = model.head.weight.detach().cpu()
    with safe_open(base / "model.safetensors", framework="pt") as f:
        for k in f.keys():
            if k.startswith("model.visual."):
                state[k] = f.get_tensor(k)
        if set(state) != set(f.keys()):
            raise RuntimeError(f"Checkpoint mismatch: {list(set(state) ^ set(f.keys()))[:8]}")
        save_file(state, output / "model.safetensors", metadata={"format": "pt"})


def check_version(actor_version, behavior_version):
    lag = actor_version - behavior_version
    if lag not in (0, 1):
        raise ValueError("Wrong policy lag")
    return lag


def decide(stats):
    if not all(0 <= s < 0.01 for s in stats):
        return False
    return True


def write(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(path)


def update(args, job, model, opt, version, expected):
    rank, world = dist.get_rank(), dist.get_world_size()
    data = args.output / job["data"]
    out = args.output / job["name"]
    source = job["version"]
    lag = check_version(version, source)
    if job["actor"] != version or job["weights"] != expected[source]:
        raise RuntimeError("Unverified behavior policy")
    group = json.loads((data / "group.json").read_text())
    first = group["first"]
    size = len(group["rewards"])
    if size != 16 or size % world or source != group["version"] or group["chunks"] != args.chunks:
        raise ValueError("Invalid training group")
    episodes = []
    for seed in range(first, first + size):
        row = json.loads((data / f"{seed}.json").read_text())
        episodes.append({k: row[k] for k in ("initial", "version", "reward", "seed", "chunks")})
        if not 0 < row["chunks"] <= args.chunks or (row["chunks"] < args.chunks and row["turns"][-1]["kind"] != "done"):
            raise RuntimeError("Incomplete episode without terminal decision")
        if (row["seed"], row["version"], row["reward"]) != (
            seed,
            source,
            group["rewards"][seed - first],
        ):
            raise RuntimeError("Stale or partial trajectory")
    adv = advantages(episodes)
    timer = Timeline()
    torch.cuda.reset_peak_memory_stats()
    result = dict(
        rank=rank,
        actor=version,
        behavior_version=source,
        lag=lag,
        parameters=model.count,
        start=perf_counter(),
        samples=[],
        events=timer.events,
        expected=expected[version],
        accepted=False,
    )
    local = range(rank, size, world)
    centered = job.get("score_centering", False)
    result["score_centering"] = centered
    old_scores = []
    if lag and not centered:
        with timer.phase("reference_load"):
            reference = LanguagePolicy(args.base if source == 0 else args.output / f"v{source}")
            if expected_weights(reference) != expected[source]:
                raise RuntimeError("Stale reference")
        for i in local:
            with timer.phase("reference_data"):
                batch = load(data, first + i)
            with torch.no_grad(), timer.phase("reference_forward"):
                old_scores.append(batch.forward(reference))
            del batch
        del reference
        torch.cuda.empty_cache()
    allowed = True
    for micro, i in enumerate(local):
        with timer.phase("load"):
            batch = load(data, first + i)
            if batch.episode != episodes[i] or batch.config["group_size"] != size:
                raise ValueError("Trace disagreement")
        if centered != (batch.head_ids is not None):
            raise RuntimeError("Sampler/actor mode mismatch")
        if not centered:
            with torch.no_grad(), timer.phase("old_forward"):
                old = old_scores[micro] if lag else batch.forward(model)
        with torch.set_grad_enabled(allowed), timer.phase("forward"):
            if centered:
                current, head = batch.forward(model)
            else:
                current = batch.forward(model)
        if centered:
            from .centering import reinforce

            with timer.phase("centering"):
                loss, extra = reinforce(
                    current, batch.behavior, head, batch.head_logp, adv[i], size * (batch.config["chunks"] + 16) * 514
                )
        with timer.phase("loss"):
            compare = current.detach() if centered else old
            if not all(torch.isfinite(t).all() for t in (batch.behavior, compare, current)):
                raise RuntimeError("Nonfinite logprob")
            raw = metrics(compare, batch)
            if not torch.isfinite(torch.tensor(raw["all"]["sampled_kl"])):
                raise RuntimeError("Nonfinite sampled KL")
            gap = None if centered else metrics(current, replace(batch, behavior=old))
            if not {"text", "action", "route"} <= raw.keys():
                raise ValueError("Incomplete decisions")
            weights = (compare - batch.behavior).exp().clamp(max=2)
            ess = (weights.mean().square() / weights.square().mean()).item()
            if not ess > 0.5:
                raise RuntimeError("Insufficient TIS ESS")
            if not centered:
                loss, extra = objective(current, old, batch, adv[i], size)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            stats = dict(
                seed=first + i,
                reward=episodes[i]["reward"],
                tokens=batch.ids.numel(),
                advantage=adv[i],
                behavior=raw,
                drift=gap,
                tis_ess_frac=ess,
                loss=loss.item(),
                **extra,
            )
            result["samples"].append(stats)
        if not centered:
            with timer.phase("gate"):
                kl = gap["all"]["sampled_kl"]
                flag = torch.tensor(int(decide([kl])), device="cuda")
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                allowed = allowed and bool(flag.item())
                if not allowed and not lag:
                    raise RuntimeError(f"Same-version parity failed {kl}")
        if allowed:
            with timer.phase("backward"):
                loss.backward()
            opt.accumulate(timer, micro)
        with timer.phase("save_scores"):
            torch.save(
                dict(
                    behavior=batch.behavior.cpu(),
                    **({} if centered else {"old": old.cpu()}),
                    fresh=current.detach().cpu(),
                    types=batch.types,
                    targets=batch.targets.cpu(),
                ),
                out / f"scores-{first + i}.pt",
            )
        if centered:
            del head
        del current, batch, loss
    if allowed:
        result.update(opt.step(timer, family, version))
        result["accepted"] = True
        with timer.phase("fingerprint"):
            updated = expected_weights(model)
            if any(updated[k] == expected[version][k] for k in updated):
                raise RuntimeError("Ineffective update")
            expected.append(updated)
            result["updated"] = updated
        if rank == 0:
            with timer.phase("publish"):
                publish(model, args.base, args.output / f"v{version + 1}")
    else:
        with timer.phase("reject"):
            if opt.identity(version) != opt.last:
                raise RuntimeError("Rejected group mutated state")
            result["unchanged"] = opt.last
    with timer.phase("wait_publish"):
        dist.barrier()
    result.update(end=perf_counter(), peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    write(out / f"rank-{rank}.json", result)
    dist.barrier()
    if rank == 0:
        write(out / "done.json", dict(accepted=allowed, end=perf_counter()))
    return version + int(allowed)


def run(args):
    from time import sleep

    rank = dist.get_rank()
    timer = Timeline()
    with timer.phase("model_load"):
        model = LanguagePolicy(args.base)
    with timer.phase("init_shards"):
        opt = ShardedAdam(model, args.lr)
        expected = [expected_weights(model)]
    with timer.phase("ready"):
        dist.barrier()
    write(
        args.output / f"actor-{rank}.json",
        dict(pid=os.getpid(), events=timer.events, weights=expected[0], ready=perf_counter()),
    )
    version = 0
    for i in range(4):
        file = args.output / f"train-{i}.json"
        for _ in range(14400):
            if file.is_file():
                break
            sleep(0.25)
        job = json.loads(file.read_text())
        if job.get("stop"):
            break
        version = update(args, job, model, opt, version, expected)
        if version == 2:
            if os.getenv("ORA_PUBLISH_LANGUAGE_ONLY"):
                for _ in range(14400):
                    if (args.output / "release.json").is_file():
                        break
                    sleep(0.25)
                else:
                    raise TimeoutError("Missing final rollout acknowledgement")
                if opt.identity(version) != opt.last:
                    raise RuntimeError("Actor state changed after publication")
                write(args.output / f"released-{rank}.json", dict(pid=os.getpid(), state=opt.last, end=perf_counter()))
            return
    raise RuntimeError("Incomplete training")


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--chunks", type=int, default=80)
    args = parser.parse_args()
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=torch.device("cuda", device))
    try:
        run(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
