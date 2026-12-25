"""Audit teacher-forced logits independently of the trajectory loss."""

import argparse
import json
from pathlib import Path

import torch

from .policy import LanguagePolicy
from .replay import load, project


def section(v):
    x = torch.tensor(v, dtype=torch.float64).abs()
    return dict(n=len(x), mae=x.mean().item(), p95=x.quantile(0.95).item(), maximum=x.max().item())


@torch.no_grad()
def audit(args):
    model = LanguagePolicy(args.base, bf16=args.bf16)
    records = []
    groups = {}
    for seed in (1200, 1201):
        ep = torch.load(args.replay / f"{seed}.pt", weights_only=True, map_location="cpu")
        trace = load(args.replay, seed)
        p = trace.protocol
        assert not trace.ids.eq(248075).any()
        first = p["action_schedule"][0][0]
        stop = p["done_token_id"]
        hidden = model(trace.ids, trace.pos, trace.vision, trace.segments, trace.idx)
        x = project(model.head, hidden, trace)
        views = []
        k = 0
        for i, t in enumerate(ep["turns"]):
            ids = t["generated"]
            limit = 5 if t["kind"] == "action" else len(ids) - 2
            if t["kind"] == "action":
                assert len(ids) == 8 and ids[5] == p["stop_token_id"]
            else:
                assert ids[0] == p["think_token_id"] and ids[-3] == p["stop_token_id"]
            batch = {}
            for f in args.taps.glob(f"{seed}-{i}-*.pt"):
                offset = int(f.stem.split("-")[-1])
                part = torch.load(f, weights_only=True)
                assert part["prefix"] == ids[:offset]
                batch[offset] = part
            for j in range(int(t["forced"]), limit):
                offset = max(key for key in batch if key <= j)
                b = batch[offset]
                r = j - offset
                assert ids[j] == trace.targets[k].item()
                assert trace.idx[k].item() == trace.segments[i][0] + len(t["input_ids"]) + j - 1
                route = j == 0
                mode = "thinking" if t["kind"] == "text" else "first" if route else "other"
                if route or mode != "thinking":
                    legal = p["action_schedule"][0 if route else j]
                    if route:
                        legal = sorted([p["think_token_id"], *legal, stop])
                    assert b["cardinality"][r].item() == len(legal)
                    if r == 0:
                        assert b["support"].tolist() == legal
                else:
                    assert b["cardinality"][r].item() == first
                h = b["hidden"][r]
                views.append(h)
                records.append(
                    dict(
                        seed=seed,
                        turn=i,
                        chunk=t["chunk"],
                        kind=mode,
                        position=j,
                        slot=j if t["kind"] == "action" else -1,
                        from_round=offset,
                        actor=x[k].item(),
                        behavior=t["logp"][j],
                        sampled=b["logp"][r].item(),
                    )
                )
                k += 1
        assert k == len(x)
        sg = torch.stack(views).to("cuda")
        direct = project(model.head, sg, trace)
        cos = torch.nn.functional.cosine_similarity(sg.float(), hidden.float(), dim=-1)
        for rec, v, c in zip(records[-k:], direct.tolist(), cos.tolist(), strict=True):
            rec.update(projection=v, cosine=c)
    for name in ["all", "thinking", "first", "other"]:
        rows = [r for r in records if name == "all" or r["kind"] == name]
        groups[name] = dict(
            behavior=section([r["sampled"] - r["behavior"] for r in rows]),
            same_hidden=section([r["projection"] - r["behavior"] for r in rows]),
            actor=section([r["actor"] - r["behavior"] for r in rows]),
            hidden_cos=section([r["cosine"] for r in rows]),
        )
        print(name, groups[name])
    args.output.write_text(json.dumps(dict(summary=groups, records=records), allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("replay", "taps", "base", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--bf16", action="store_true")
    audit(p.parse_args())
