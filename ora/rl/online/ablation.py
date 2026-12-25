"""Paired v0 teacher forcing through the real speculative scheduler."""

import argparse
import json
import shutil
from pathlib import Path

import torch


class Playback:
    def __init__(self, path, seed):
        ep = torch.load(path / f"{seed}.pt", map_location="cpu", weights_only=True)
        self.turns = ep["turns"]
        self.prompt = self.turns[0]["prompt"]
        self.executions = []
        self.metrics = {"success": False}
        self.progress = 0

    async def reset(self, scene, objects):
        return self.turns[0]["frame"]

    async def step(self, actions, index, last):
        self.executions.append({"playback": True})
        if not last:
            return next(t["frame"] for t in self.turns if t["chunk"] == index + 1)

    async def drain(self, count):
        if count != len(self.executions):
            raise RuntimeError("Short playback")


def seeds(folder):
    config = json.loads((folder / "config.json").read_text())
    return range(config["seed"], config["seed"] + config["group_size"])


def prepare(folder, draft, output):
    from safetensors.torch import load_file, save_file

    from ora.inference.packed_weights import expand_row_weights

    ids = {}
    for seed in seeds(folder):
        ep = torch.load(folder / f"{seed}.pt", map_location="cpu", weights_only=True)
        ids[seed] = [t["generated"] for t in ep["turns"]]
    output.mkdir()
    (output / "tokens.json").write_text(json.dumps(ids))
    # Only the packed draft was available. The *target* uses original BF16
    # weights on both runs. This draft affects speculative block boundaries.
    cfg = json.loads((draft / "config.json").read_text())
    if cfg.pop("ora_precision") != "fp8":
        raise ValueError("Expected packed FP8 draft")
    weights = load_file(draft / "model.safetensors")
    expand_row_weights(weights, w8a8=True)
    if any(t.dtype == torch.float8_e4m3fn for t in weights.values()):
        raise RuntimeError("Incomplete draft expansion")
    save_file(weights, output / "model.safetensors", metadata={"format": "pt"})
    shutil.copyfile(draft / "mask_embedding.pt", output / "mask_embedding.pt")
    (output / "config.json").write_text(json.dumps(cfg))


def match(a, b):
    for key in ("ids", "pos", "idx", "targets"):
        if not torch.equal(getattr(a, key), getattr(b, key)):
            raise RuntimeError("Mismatch " + key)
    if (a.segments, a.types, a.protocol) != (b.segments, b.types, b.protocol):
        raise RuntimeError("Mask mismatch")
    if not all(a.config[k] == b.config[k] for k in ("temperature", "text_temperature", "version", "chunks")):
        raise RuntimeError("Replay settings mismatch")
    if any(not torch.equal(i, j) for i, j in zip(a.vision, b.vision, strict=True)):
        raise RuntimeError("Visual feature mismatch")
    if not torch.isfinite(b.behavior).all():
        raise RuntimeError("Nonfinite logprob")


def summarize(rows, types):
    summary = {}
    for k in ("thinking", "first", "other", "all"):
        ix = [i for i, v in enumerate(types) if k in (v, "all")]
        item = summary[k] = dict(n=len(ix))
        for key, val in rows.items():
            x = torch.cat(val)[ix].abs().double()
            item[key] = dict(mae=x.mean().item(), p95=x.quantile(0.95).item(), maximum=x.max().item())
        for key in ("mae", "p95"):
            old, new = item["fp8"][key], item["bf16"][key]
            item[key + "_drop"] = dict(absolute=old - new, relative=(old - new) / old if old else None)
    return summary


@torch.no_grad()
def compare(args):
    from .policy import LanguagePolicy
    from .replay import load

    rows = {k: [] for k in ("online_vs_fp8", "fp8", "bf16", "actor_change", "engine_change")}
    types = []
    model = LanguagePolicy(args.base)
    evidence = {}
    for name, d in (("online", args.online), ("fp8", args.fp8), ("bf16", args.bf16)):
        checks = json.loads((d / "checks.json").read_text())
        with (d.parent / "scheduler.jsonl").open() as f:
            record = json.loads(next(f))
        if bool(record["weights"]["tensors"]) != (name != "bf16") or record["backend"] != "fa3":
            raise RuntimeError("Precision or backend mismatch")
        evidence[name] = {**checks, "weights": record["weights"]}
    if len({e["weights"]["head"] for e in evidence.values()}) != 1:
        raise RuntimeError("Different v0 heads")
    for seed in seeds(args.online):
        a, f, b = [load(d, seed) for d in (args.online, args.fp8, args.bf16)]
        for other in (f, b):
            match(a, other)
        for mod in model.net.modules():
            mod.use_bf16 = False
        x = a.forward(model)
        for mod in model.net.modules():
            mod.use_bf16 = True
        y = a.forward(model)
        values = (a.behavior - f.behavior, x - f.behavior, y - b.behavior, x - y, f.behavior - b.behavior)
        for val, dest in zip(values, rows.values(), strict=True):
            dest.append(val.cpu())
        actions = set(a.protocol["action_schedule"][0])
        for t, target in zip(a.types, a.targets.tolist(), strict=True):
            types.append("first" if t == "route" and target in actions else "other" if t == "action" else "thinking")
        for directory in (args.fp8, args.bf16):
            ref = json.loads((args.online / f"{seed}.json").read_text())
            rerun = json.loads((directory / f"{seed}.json").read_text())
            for r, s in zip(ref["turns"], rerun["turns"], strict=True):
                if any(
                    r[k] != s[k]
                    for k in ("kind", "image", "feature", "control", "count", "resident_before", "resident_after")
                ):
                    raise RuntimeError("Frame/turn mismatch")
    result = dict(seeds=list(seeds(args.online)), evidence=evidence, summary=summarize(rows, types))
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    cmds = p.add_subparsers(dest="mode", required=True)
    for job, opts in (("prepare", "online draft output"), ("compare", "online fp8 bf16 base output")):
        sp = cmds.add_parser(job)
        for k in opts.split():
            sp.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(args.online, args.draft, args.output)
    else:
        compare(args)


if __name__ == "__main__":
    main()
