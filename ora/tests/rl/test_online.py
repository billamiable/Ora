"""Small contract tests. No downloads, model weights or simulator required."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ora.rl.online import actor, policy, replay, train


def test_visibility(monkeypatch):
    # The second turn is visible to itself, not to the third. The first persists.
    torch.manual_seed(8)
    m = SimpleNamespace(
        head_dim=4,
        q_proj=nn.Linear(4, 8, bias=False),
        k_proj=nn.Identity(),
        v_proj=nn.Identity(),
        o_proj=nn.Identity(),
        q_norm=nn.Identity(),
        k_norm=nn.Identity(),
    )
    monkeypatch.setattr(policy, "linear", lambda module, x: module(x))
    x = torch.randn(1, 6, 4, requires_grad=True)
    y = policy.attend(m, x, (torch.ones_like(x), torch.zeros_like(x)), [(0, 2, True), (2, 4, False), (4, 6, False)])
    y[:, 4].sum().backward()
    assert x.grad[:, :2].abs().sum() > 0 and x.grad[:, 4].abs().sum() > 0
    assert x.grad[:, 2:4].abs().sum() == 0 and x.grad[:, 5].abs().sum() == 0


def test_chronology(tmp_path):
    protocol = dict(stop_token_id=2, think_token_id=1, done_token_id=3)
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    (tmp_path / "config.json").write_text("{}")
    turns = []
    for name, first, ids, offset in [
        ("text", True, [1, 11, 12, 2, 4, 5], 0),
        ("action", False, [6, 7, 8, 9, 10, 2, 4, 5], 7),
        ("text", False, [1, 12, 2, 4, 5], 16),
        ("action", False, [6, 8, 7, 9, 10, 2, 4, 5], 22),
    ]:
        v = dict(dtype="bfloat16", data=torch.zeros(8192, dtype=torch.uint8), shape=[1, 4096], token_indices=[offset])
        turns.append(
            dict(
                kind=name,
                generated=ids,
                forced=first,
                positions=torch.tensor([[0, 1]] * 3),
                resident_before=0,
                resident_after=0,
                input_ids=[248056, 100],
                visual=[v],
                logp=[-0.2] * len(ids),
            )
        )
    ep = dict(turns=turns, initial="same", reward=1, version=0, seed=1, chunks=2)
    torch.save(ep, tmp_path / "1.pt")
    b = replay.load(tmp_path, 1, "cpu")
    assert b.ids.shape == (1, 31) and b.pos.shape == (3, 1, 31)
    assert b.vision[0].tolist() == [0, 7, 16, 22]
    assert b.targets.tolist() == [11, 12, 2, 6, 7, 8, 9, 10, 1, 12, 2, 6, 8, 7, 9, 10]
    assert b.types.count("route") == 3 and b.types.count("action") == 8
    assert [row[2] for row in b.segments] == [True, False, True, False]
    assert b.ids[0, b.idx + 1].tolist() == b.targets.tolist()
    # Follow the original per-position IDs through the forced-token mask.
    (tmp_path / "config.json").write_text('{"score_centering":true}')
    offset = 0
    for t in turns:
        n = len(t["generated"])
        t["head"] = dict(
            ids=torch.arange(offset, offset + n)[:, None].expand(n, 32).clone(),
            logp=torch.full((n, 32), -5.0),
            width=torch.full((n,), 32),
        )
        offset += n
    torch.save(ep, tmp_path / "1.pt")
    centered = replay.load(tmp_path, 1, "cpu")
    assert centered.head_ids[:, 0].tolist() == [1, 2, 3, 6, 7, 8, 9, 10, 14, 15, 16, 19, 20, 21, 22, 23]
    assert torch.equal(centered.targets, b.targets)
    turns[0]["head"]["width"][2] = 1
    torch.save(ep, tmp_path / "1.pt")
    with pytest.raises(ValueError):
        replay.load(tmp_path, 1, "cpu")


def test_group():
    rows = [dict(initial="same", version=0, seed=i, reward=int(i == 0)) for i in range(4)]
    assert actor.advantages(rows) == [0.75, -0.25, -0.25, -0.25]
    for key, value in (("initial", "new"), ("version", 1), ("seed", 2), ("reward", 0)):
        with pytest.raises(ValueError):
            actor.advantages([{**rows[0], key: value}, *rows[1:]])


def test_miles_objective():
    old = torch.tensor([-0.5, -0.5])
    current = old.clone().requires_grad_()
    b = SimpleNamespace(behavior=torch.tensor([-0.5, -3.0]), config={"chunks": 80})
    loss, stats = actor.objective(current, old, b, 0.5, 4)
    loss.backward()
    assert stats["tis_clip"] == 0.5
    assert current.grad[1] == 2 * current.grad[0] and current.grad[0] < 0
    assert loss.item() == pytest.approx(-1.5 / (96 * 514 * 4))


def test_sync_fails_closed():
    pre = {"weights": dict(fp8="old", head="old")}
    post = dict(initial="a", version=1, chunks=32)
    valid = {"weights": dict(fp8="new", head="new")}
    train.check_sync(pre, valid, "a", post)
    for key in ("fp8", "head"):
        with pytest.raises(RuntimeError):
            train.check_sync(pre, {"weights": {**valid["weights"], key: "old"}}, "a", post)
    with pytest.raises(RuntimeError):
        train.check_sync(pre, valid, "a", {**post, "chunks": 0})


def test_invalid_logprob(tmp_path):
    rows = [
        dict(
            extend=True,
            action=False,
            graph=True,
            weights=dict(per_token=1, tensors=1),
            backend="fa3",
            vision=dict(replays=1),
            max_verify_error=0,
        ),
        dict(extend=False, action=True, short=True, graph=True, subhead=True, max_verify_error=0.3),
        dict(extend=False, action=False, graph=True, max_verify_error=0),
    ]

    def check():
        (tmp_path / "scheduler.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return train.check_engine(tmp_path)

    with pytest.raises(RuntimeError):
        check()
    rows[1]["max_verify_error"] = 0.0
    assert check()["graphs"]["action"] == {"calls": 1, "replays": 1}
    rows[1]["short"] = False
    with pytest.raises(RuntimeError):
        check()


def test_single_global_group_and_version_gate():
    episodes = [dict(seed=i, version=1, initial="same", reward=int(i < 4)) for i in range(16)]
    assert actor.advantages(episodes) == [0.75] * 4 + [-0.25] * 12
    assert actor.check_version(1, 0) == 1 and actor.check_version(1, 1) == 0
    for a, b in ((0, 1), (2, 0)):
        with pytest.raises(ValueError):
            actor.check_version(a, b)
    assert not actor.decide([0, 0.01]) and not actor.decide([float("nan")])
    assert actor.decide([0.009999])


def test_batch_independent_randomness(monkeypatch):
    from ora.rl.online.sampling import draw

    monkeypatch.delenv("ORA_FORCE_TOKENS", raising=False)
    reqs = [SimpleNamespace(rid=f"rl-{i}-abc:1", output_ids=[5]) for i in (13, 17)]
    x = torch.zeros(2, 16, 256)
    a = draw(x, reqs)
    assert torch.equal(a[0], draw(x[:1], reqs[:1])[0])
    assert torch.equal(a, draw(x, reqs[::-1]).flip(0))
    assert not torch.equal(a[0], a[1])


def test_isolation(tmp_path):
    from ora.rl.online.isolation import check

    ids = ["rl-1-abc:0", "rl-2-def:0"]
    rows = [
        dict(
            seed=i,
            version=0,
            chunks=1,
            executions=[{}],
            turns=[
                dict(
                    kind="action",
                    rid=rid,
                    control="x",
                    image=str(i),
                    feature=str(i),
                    resident_before=0,
                    resident_after=0,
                )
            ],
        )
        for i, rid in enumerate(ids, 1)
    ]
    path = tmp_path / "scheduler"
    batch = dict(
        rids=ids,
        bs=2,
        start=1,
        end=2,
        kv=[1, 2],
        gdn=[3, 4],
        max_verify_error=1e-7,
        extend=True,
        short=False,
        graph=True,
    )
    path.write_text(json.dumps(batch))
    assert check(rows, path, 0)["max_active"] == 2
    for key in ("kv", "gdn"):
        path.write_text(json.dumps({**batch, key: [1, 1]}))
        with pytest.raises(ValueError):
            check(rows, path, 0)


def test_one_group_across_replicas():
    from ora.rl.online.fleet import same_signature

    expected = dict(head="h", fp8="w")

    def version(v):
        return [
            dict(
                scheduler_pid=100 + i,
                initializations=1,
                engine_pid=200 + i,
                version=v,
                weights=dict(expected),
                scales=f"s{v}",
                action=f"a{v}",
                proposal=f"p{v}",
                draft_scale="d",
                checked=4,
                bindings=8,
                scale_count=2,
            )
            for i in range(4)
        ]

    base, updated = version(0), version(1)
    same_signature(base, expected, [])
    same_signature(updated, expected, base)
    # A payload can change without moving a per-channel maximum.
    same_signature([{**p, "scales": "s0"} for p in updated], expected, base)
    for key, bad in (
        ("scheduler_pid", 999),
        ("version", 2),
        ("engine_pid", 200),
        ("scales", "s0"),
        ("weights", dict(fp8="x", head="h")),
    ):
        invalid = version(1)
        invalid[2][key] = bad
        with pytest.raises(RuntimeError):
            same_signature(invalid, expected, base)
    with pytest.raises(RuntimeError):
        same_signature(updated[:-1], expected, base)


def test_in_place_plan_and_missing_weights():
    from ora.rl.online.hot import mapping, verify

    target = {"model.gate_up_proj.weight": torch.zeros(6, 4)}
    a, b = torch.randn(3, 4), torch.randn(3, 4)
    source = {"model.gate_proj.weight": a, "model.up_proj.weight": b}
    plan = mapping(source, target)
    with pytest.raises(RuntimeError):
        verify(plan)
    for _, p, w in plan:
        p.copy_(w)
    verify(plan)
    assert torch.equal(target["model.gate_up_proj.weight"], torch.cat((a, b)))
    with pytest.raises(RuntimeError):
        mapping({**source, "unknown": a}, target)
