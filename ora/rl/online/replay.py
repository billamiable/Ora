"""Training views of native, chronological Ora session appends."""

import json
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Replay:
    ids: torch.Tensor
    pos: torch.Tensor
    vision: tuple
    segments: list
    idx: torch.Tensor
    targets: torch.Tensor
    types: list
    behavior: torch.Tensor
    config: dict
    protocol: dict
    episode: dict
    head_ids: torch.Tensor | None = None
    head_logp: torch.Tensor | None = None

    def forward(self, model):
        x = model(self.ids, self.pos, self.vision, self.segments, self.idx)
        return project(model.head, x, self)


def load(directory, seed, device="cuda"):
    ep = torch.load(directory / f"{seed}.pt", map_location="cpu", weights_only=True)
    cfg = json.loads((directory / "config.json").read_text())
    p = json.loads((directory / "protocol.json").read_text())
    ids, segments, positions, images, slots = [], [], [], [], []
    prev, targets, kinds, old = [], [], [], []
    heads, probs = [], []
    for index, t in enumerate(ep["turns"]):
        a = len(ids)
        ids.extend(t["input_ids"])
        new = t["generated"]
        end = len(new) - 1
        ids.extend(new[:end])
        length = len(ids)
        v = t["visual"]
        if isinstance(v, list):
            (v,) = [item for item in v if item is not None]
        if not v or v["dtype"] != "bfloat16":
            raise ValueError("No frozen image rows")
        features = (
            v["data"].view(torch.bfloat16)
            if isinstance(v["data"], torch.Tensor)
            else torch.frombuffer(bytearray(v["data"]), dtype=torch.bfloat16)
        ).reshape(v["shape"])
        assert features.size(1) == 4096 and len(v["token_indices"]) == len(features)
        images.append(features)
        slots.extend(v["token_indices"])
        position = t["positions"].long()
        pos = int(position.max()) + 1
        positions.extend([position, torch.arange(pos, pos + end)[None].expand(3, -1)])
        persistent = t["kind"] != "action"
        segments.append((a, length, persistent))
        if not persistent:
            assert t["resident_before"] == t["resident_after"]
            assert len(new) == 8 and new[5] == p["stop_token_id"]
            n = 5
        elif t["kind"] == "text":
            assert new[0] == p["think_token_id"] and new[-3] == p["stop_token_id"]
            n = len(new) - 2
        else:
            assert new[-1] == p["done_token_id"]
            n = len(new)
        if cfg.get("score_centering"):
            from .heads import K

            h = t["head"]
            begin = int(t["forced"])
            if (
                h["ids"].shape != (len(new), K)
                or h["logp"].shape != h["ids"].shape
                or not h["width"][begin:n].eq(K).all()
                or bool(begin) != (index == 0)
            ):
                raise ValueError("Missing sampled decision heads or invalid forced mask")
            heads.append(h["ids"][begin:n])
            probs.append(h["logp"][begin:n])
        for j in range(int(t["forced"]), n):
            prev.append(a + len(t["input_ids"]) + j - 1)
            targets.append(new[j])
            kinds.append("route" if not j else "action" if not persistent else "text")
            old.append(t["logp"][j])
    assert all(ids[i] == 248056 for i in slots) and ids.count(248056) == len(slots)

    def tensor(v):
        return torch.tensor(v, device=device)

    return Replay(
        tensor(ids).unsqueeze(0),
        torch.cat(positions, 1).to(device)[:, None, :],
        (tensor(slots), torch.cat(images).to(device)),
        segments,
        tensor(prev),
        tensor(targets),
        kinds,
        tensor(old),
        cfg,
        p,
        {k: ep[k] for k in ("reward", "initial", "seed", "version", "chunks")},
        torch.cat(heads).to(device) if heads else None,
        torch.cat(probs).to(device) if probs else None,
    )


def project(head, hidden, trace):
    p, c = trace.protocol, trace.config
    start = p["action_schedule"][0][0]
    stop = start + len(p["action_schedule"][0])
    assert all(row == list(range(start, stop)) for row in p["action_schedule"])
    combined = trace.head_ids is not None
    # Column 0 is the actual token even if it falls outside the sampler head.
    ids = trace.targets[:, None]
    if combined:
        ids = torch.cat((ids, trace.head_ids), 1)
    scores = []
    order = []
    for name in ("action", "route", "text"):
        ix = [i for i, k in enumerate(trace.types) if k == name]
        if not ix:
            continue
        temp = c["text_temperature"] if name == "text" else c["temperature"]
        if name == "action":
            weight = head.weight[start:stop]
            targets = ids[ix] - start
            if targets.min() < 0 or targets.max() >= stop - start:
                raise ValueError("Illegal action head")
        elif name == "route":
            routes = [p["think_token_id"], *range(start, stop), p["done_token_id"]]
            weight = head.weight[routes]
            raw = ids[ix]
            targets = torch.where(raw == routes[0], 0, raw - start + 1)
            if ((raw != routes[0]) & ((raw < start) | (raw > stop))).any():
                raise ValueError("Illegal routing head")
        else:
            # FastProtocolProcessor includes the robot-done token in text support.
            assert p["text_vocabulary_size"] == start and p["done_token_id"] == stop
            weight = head.weight
            targets = ids[ix]
            if ((targets < 0) | (targets == 248055) | ((targets >= start) & (targets != stop))).any():
                raise ValueError("Illegal thinking head")

        def logprob(x, w, target, temperature=temp, kind=name):
            if kind == "text":
                values = torch.cat((F.linear(x, w[:start]), F.linear(x, w[stop : stop + 1])), dim=-1)
                values[:, 248055] = -torch.inf
                target = torch.where(target == stop, start, target)
            else:
                values = F.linear(x, w)
            return F.log_softmax(values.float() * (1.0 / temperature), -1).gather(1, target)

        for h, y in zip(hidden[ix].split(256), targets.split(256), strict=True):
            scores.append(
                checkpoint(logprob, h, weight, y, use_reentrant=True, preserve_rng_state=False)
                if torch.is_grad_enabled()
                else logprob(h, weight, y)
            )
        order += ix
    aligned = torch.cat(scores)[torch.tensor(order, device=hidden.device).argsort()]
    return (aligned[:, 0], aligned[:, 1:]) if combined else aligned[:, 0]


def metrics(scores, batch):
    delta = scores.detach() - batch.behavior
    types = batch.types
    stats = {}
    for kind in ("all", "route", "text", "action"):
        x = delta if kind == "all" else delta[[i for i, k in enumerate(types) if k == kind]]
        if x.numel():
            stats[kind] = dict(
                tokens=len(x),
                p95_abs=x.abs().quantile(0.95).item(),
                mean_abs=x.abs().mean().item(),
                max_abs=x.abs().max().item(),
                ratio=x.exp().mean().item(),
                clip_frac=((x.exp() - 1).abs() > 0.2).float().mean().item(),
                sampled_kl=(x.expm1() - x).mean().item(),
            )
    return stats
