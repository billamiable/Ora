# ruff: noqa: E501
"""Validate the async trace, export relative timings and render a standalone report."""

import argparse
import json
from collections import defaultdict
from html import escape
from math import isclose
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "performance"


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def union(spans):
    result = []
    for a, b in sorted(spans):
        if b < a:
            raise ValueError("Negative interval")
        if not result or a > result[-1][1]:
            result.append((a, b))
        else:
            result[-1] = (result[-1][0], max(result[-1][1], b))
    return result


def duration(spans):
    return sum(b - a for a, b in union(spans))


def overlap(left, right):
    a, b = union(left), union(right)
    i = j = 0
    elapsed = 0.0
    while i < len(a) and j < len(b):
        elapsed += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return elapsed


def stats(values):
    v = sorted(values)
    if not v:
        return dict(n=0, total=0)
    index = 0.95 * (len(v) - 1)
    i = int(index)
    return dict(
        n=len(v),
        total=sum(v),
        mean=mean(v),
        p50=median(v),
        p95=v[i] + (index - i) * (v[min(i + 1, len(v) - 1)] - v[i]),
        maximum=v[-1],
    )


def span(row):
    return row["start"], row["end"]


def relative(row, t0, keys=("start", "end")):
    return {k: row[k] - t0 for k in keys}


def max_concurrency(spans):
    # Half-open intervals. A request ending exactly at the next start
    # does not count as simultaneous with that next request.
    active = peak = 0
    for _, delta in sorted((t, d) for a, b in spans if b > a for t, d in ((a, 1), (b, -1))):
        active += delta
        peak = max(active, peak)
    assert active == 0
    return peak


def vision_usage(dirs, group):
    # The overlay reports cumulative counters, including eager first sightings.
    rows = []
    for folder in dirs:
        prior = {}
        last = None
        for row in lines(folder / "scheduler.jsonl"):
            if "vision" not in row:
                continue
            if row["start"] < group["start"]:
                prior = row["vision"]
            elif row["end"] <= group["end"]:
                last = row["vision"]
        assert last and not last["failed"]
        delta = {k: last[k] - prior.get(k, 0) for k in ("captures", "replays", "eager") if k in last}
        assert min(delta.values()) >= 0
        rows.append(delta)
    return rows


def vision_table(groups):
    rows = []
    for g in groups:
        if "vision" not in g["checks"]:
            return ""
        counts = g["checks"]["vision"]
        rows.append(
            (
                g["name"],
                *[" / ".join(str(q.get(k, "—")) for q in counts) for k in ("captures", "replays", "eager")],
                num(g["checks"]["max_error"], 7),
            )
        )
    return """<h3>运行时核验</h3>
    <p>按副本顺序列出每组视觉尾部图计数的增量。首次遇到新布局会直接执行，重遇才捕获。已命中图像特征缓存的观测无需再次编码。长短验证与 prefill 图命中率见各组明细。行为误差核对目标模型的受限采样分数与服务端记录，独立于 actor 重算。</p>""" + table(
        ["组", "新捕获", "图重放", "非图执行", "行为校验最大差"], rows
    )


def sample(path, g, t0, training):
    start, end = span(g)
    hot = "parts" in g
    dirs = [path.parent / f"replica-{i}" for i in range(4)] if hot else [path.parent]
    data = merged_checks(dirs, g["name"]) if hot else read(path / "checks.json")
    if hot:
        data["vision"] = vision_usage(dirs, g)
    episodes = sorted((read(f) for f in path.glob("[0-9]*.json")), key=lambda e: e["seed"])
    assert [e["reward"] for e in episodes] == g["rewards"]
    assert len(episodes) == data["sessions"]
    assert len(episodes) == (len(dirs) if g["status"] == "probe" else 16)
    assert all(e["initial"] == g["initial"] and e["version"] == g["version"] for e in episodes)
    turns = [t for ep in episodes for t in ep["turns"]]
    ids = {t["rid"] for t in turns}
    assert len(ids) == len(turns) == data["requests"]
    by_id = defaultdict(list)
    batches = []
    for r in (r for folder in dirs for r in lines(folder / "scheduler.jsonl")):
        if r["rids"][0] not in ids:
            continue
        assert start <= r["start"] <= r["end"] <= end
        batches.append(r)
        for rid in r["rids"]:
            by_id[rid].append(r)
    assert set(by_id) == ids
    if read(path / "config.json").get("score_centering"):
        assert all(x["head_rows"] >= x["bs"] and x["head_gpu_ms"] >= 0 for x in batches)
        assert all(t["head_seconds"] > 0 for t in turns)
        data["topk"] = dict(
            k=32,
            committed=sum(t["count"] for t in turns),
            expanded=sum(x["head_rows"] for x in batches),
            scheduler_seconds=sum(x["head_gpu_ms"] for x in batches) * 0.001,
            client_seconds=sum(t["head_seconds"] for t in turns),
        )
    spans = [(by_id[e["turns"][0]["rid"]][0]["start"], by_id[e["turns"][-1]["rid"]][-1]["end"]) for e in episodes]
    data["max_active"] = max(sum(a <= x < b for a, b in spans) for x, y in spans)
    sim = []
    steps = []
    exposed = []
    ep_rows = []
    buckets = defaultdict(list)
    last = max(ep["end"] for ep in episodes)
    generated = []
    decisions = []
    reset = []
    save = []
    same_env = 0.0
    pure = accepted = proposed = 0
    text_intervals = []
    for ep in episodes:
        assert start <= ep["start"] < ep["end"] <= end
        replica = (ep["seed"] - g["first"]) // (len(episodes) // len(dirs))
        logs = lines(dirs[replica] / f"sim-{ep['slot']}" / "sim.jsonl")
        ep["slot"] += replica * 4
        actions = [r for r in logs if ep["start"] <= r[1] < ep["end"]]
        assert [r[0] for r in actions] == [f"act-{j}" for j in range(ep["chunks"])]
        frame_steps = [pair for r in actions for pair in r[3]]
        assert frame_steps
        steps.extend(frame_steps)
        sim.extend((r[1], r[2]) for r in actions)
        reset.append((ep["start"], ep["start"] + ep["reset"]))
        save.append((ep["end"] - ep["save"], ep["end"]))
        local = []
        chain = []
        for t in ep["turns"]:
            rs = by_id[t["rid"]]
            assert rs[0]["extend"]
            a = t["end"] - t["generate"]
            b = t["end"]
            if not a <= rs[0]["end"] <= rs[-1]["end"] <= b:
                raise ValueError("Broken inference clock")
            local.append((a, b))
            decisions.append((t["start"], b + t["decode"]))
            exposed.append((t["start"], a))
            for k, v in (
                ("prepare", t["prep"]),
                ("decode", t["decode"]),
                ("step_wait", t["wait"]),
                ("prefill", rs[0]["end"] - a),
                ("verify", rs[-1]["end"] - rs[0]["end"]),
                ("return", b - rs[-1]["end"]),
            ):
                if v:
                    buckets[k].append(v)
            kind = t["kind"]
            buckets[kind].append(t["generate"])
            if kind == "text":
                pure += t["count"] - 4
                text_intervals.append((a, b))
                accepted += t["spec"]["spec_num_correct_drafts"]
                proposed += t["spec"]["spec_num_proposed_drafts"]
                buckets["later_text" if t["chunk"] else "initial_text"].append(t["generate"])
            chain.append(t)
            if kind == "action":
                key = "open" if not t["chunk"] else "reasoned" if len(chain) > 1 else "direct"
                buckets[key].append(sum(x["generate"] for x in chain))
                buckets[key + "_e2e"].append(b + t["decode"] - chain[0]["start"])
                chain = []
        assert not chain or chain[-1]["kind"] == "done"
        same_env += overlap(local, frame_steps)
        generated.extend(local)
        ep_rows.append(
            dict(
                seed=ep["seed"],
                reward=ep["reward"],
                slot=ep["slot"],
                chunks=ep["chunks"],
                terminal=ep["turns"][-1]["kind"],
                reset=ep["reset"],
                episode=ep["wall"],
                save=ep["save"],
                wait=last - ep["end"],
                **relative(ep, t0),
            )
        )
    count = len(actions) if len(episodes) == 1 else sum(e["chunks"] for e in episodes)
    assert count == len(sim) == len(buckets["action"])
    assert sum(len(buckets[k]) for k in ("open", "direct", "reasoned")) == count
    assert isclose(
        sum(b - a for a, b in generated), sum(sum(buckets[k]) for k in ("prefill", "verify", "return")), abs_tol=0.001
    )
    call_intervals = [span(r) for r in batches]
    data["in_flight"] = max_concurrency(generated)
    data["concurrent_schedulers"] = max_concurrency(call_intervals)
    assert data["in_flight"] <= len(episodes) and data["concurrent_schedulers"] <= len(dirs)
    assert sum(x["chunks"] for x in ep_rows) == count
    assert all(x["chunks"] == g["chunks"] or x["terminal"] == "done" for x in ep_rows)
    assert all(g["start"] <= a <= b <= g["end"] for a, b in steps)
    return dict(
        **relative(g, t0),
        name=g["name"],
        status=g["status"],
        version=g["version"],
        budget=g["chunks"],
        wall=end - start,
        n=len(episodes),
        success=sum(g["rewards"]),
        chunks=count,
        episodes=ep_rows,
        checks=data,
        calls={k: stats(v) for k, v in buckets.items()},
        tail=stats(e["wait"] for e in ep_rows),
        finalization=end - last,
        pure=pure,
        accepted=accepted,
        proposed=proposed,
        generate_union=duration(generated),
        decisions_union=duration(decisions),
        text_union=duration(text_intervals),
        prepare_union=duration(exposed),
        reset_union=duration(reset),
        save_union=duration(save),
        physics=duration(steps),
        physics_sum=sum(b - a for a, b in steps),
        execute=duration(sim),
        ticks=len(steps),
        same_env=same_env,
        sim_generate=overlap(steps, generated),
        sim_scheduler=overlap(steps, call_intervals),
        sim_decision=overlap(steps, decisions),
        scheduler=duration(call_intervals),
        batch=stats(r["bs"] for r in batches),
        model_actor=overlap(call_intervals, training),
        generate_actor=overlap(generated, training),
        actor_compute=overlap([(start, end)], training),
        group_rate=count / (end - start),
        raw_tokens=sum(t["count"] for t in turns),
    )


def summarize_actor(path, job, t0, world, weights):
    results = []
    gpu = []
    core = []
    publish = []
    seeds = set()
    for rank in range(world):
        r = read(path / f"rank-{rank}.json")
        assert r["rank"] == rank and r["accepted"] == job["accepted"] and r["behavior_version"] == job["version"]
        assert r["expected"] == weights[job["actor"]] and r["lag"] == job["actor"] - job["version"] in (0, 1)
        assert r["parameters"] == 8985383424
        names = defaultdict(float)
        prev = r["start"]
        for e in r["events"]:
            a, b = span(e)
            assert prev <= a <= b <= r["end"]
            names[e["name"]] += b - a
            if e["name"] in ("old_forward", "reference_forward", "forward", "backward"):
                gpu.append((a, b))
            if e["name"] not in ("publish", "wait_publish"):
                core.append((a, b))
            if e["name"] == "publish":
                publish.append((a, b))
            prev = b
        for ep in r["samples"]:
            assert ep["seed"] not in seeds and ep["tis_ess_frac"] > 0.5
            seeds.add(ep["seed"])
        if r["accepted"]:
            assert r["updated"] == weights[job["actor"] + 1]
            assert r["after"]["step"] == job["actor"] + 1
            assert sum(x["count"] for x in r["update"].values()) == r["parameters"]
            assert all(x["grad_norm"] > 0 and x["changed"] > 0 for x in r["update"].values())
        r["events"] = [dict(**relative(e, t0), name=e["name"], allocated=e["allocated"]) for e in r["events"]]
        r.update(relative(r, t0))
        r["totals"] = dict(names)
        results.append(r)
    assert len(seeds) == 16
    samples = [item for rank in results for item in rank["samples"]]
    assert abs(sum(s["advantage"] for s in samples)) < 1e-9
    avg = mean(s["reward"] for s in samples)
    assert 0 < avg < 1 and all(s["advantage"] == s["reward"] - avg for s in samples)
    centered = job.get("score_centering", False)
    if centered:
        assert job["accepted"] and all(r["score_centering"] for r in results)
        for r in results:
            assert not set(r["totals"]).intersection(
                {"old_forward", "reference_load", "reference_forward", "gate", "reject"}
            )
            for key in ("forward", "centering", "backward"):
                assert sum(x["name"] == key for x in r["events"]) == 4
        assert all(e["drift"] is None for e in samples)
        kls = [e["behavior"]["all"]["sampled_kl"] for e in samples]
    else:
        kls = [e["drift"]["all"]["sampled_kl"] for e in samples]
        assert job["accepted"] == (min(kls) >= 0 and max(kls) < 0.01)
    start = min(r["start"] for r in results)
    end = max(r["end"] for r in results)
    return dict(
        name=job["name"].removeprefix("train-"),
        start=start,
        end=end,
        wall=end - start,
        sent=job["sent"] - t0,
        consumed=job["consumed"] - t0,
        done=job["end"] - t0,
        actor=job["actor"],
        version=job["version"],
        accepted=job["accepted"],
        ranks=results,
        **({"current_vs_sampler_k3": stats(kls)} if centered else {"kl": stats(kls)}),
        min_ess=min(s["tis_ess_frac"] for s in samples),
        compute=duration(gpu),
        active=duration(core),
        publish=duration(publish),
    ), gpu


def memory(path, t0, process, attempts):
    by_gpu = defaultdict(list)
    capacities = {}
    for t, g, used, busy, *total in lines(path / "memory.jsonl"):
        by_gpu[g].append((t - t0, used, busy))
        if total:
            capacities[g] = total[0]
    order = process.get("device_order", list(by_gpu))
    assert set(order) == set(by_gpu)
    roll = len(order) - 4
    result = []
    for index, g in enumerate(order):
        samples = by_gpu[g]
        capacity = capacities.get(g, 97871)  # Query for the earlier run on the same H20 host.
        result.append(
            dict(
                samples=len(samples),
                start=samples[0][0],
                end=samples[-1][0],
                total_mib=capacity,
                gap=max(b[0] - a[0] for a, b in zip(samples, samples[1:])),
                gap_start=max(zip(samples, samples[1:]), key=lambda q: q[1][0] - q[0][0])[0][0],
                peak_mib=max(s[1] for s in samples),
                last_mib=samples[-1][1],
            )
        )
        if index < roll:
            continue
        for a in attempts:
            r = a["ranks"][index - roll]
            trace = [(t, u) for t, u, b in samples if r["start"] <= t <= r["end"]]
            high = max(u for t, u in trace)
            grid = [r["start"], *(t for t, u in trace), r["end"]]
            r["device"] = dict(
                peak_mib=high,
                headroom_mib=capacity - high,
                total_mib=capacity,
                samples=len(trace),
                gap=max(b - a for a, b in zip(grid, grid[1:])),
                longest=max(x["tokens"] for x in r["samples"]),
            )
    return result


def fleet_events(run, r, attempts, t0):
    result = []
    for version, e in enumerate(r["publications"]):
        assert version == e["version"] and len(e["acks"]) == 4
        p = dict(version=version, **relative(e, t0), acks=[], probe={**e["probe"], **relative(e["probe"], t0)})
        assert p["end"] <= p["probe"]["start"] < p["probe"]["end"]
        if version:
            transfer = read(run / f"v{version}/transfer.json")
            p["transfer"] = dict(**relative(transfer, t0, ("start", "copied", "end")), bytes=transfer["bytes"])
            assert p["transfer"]["end"] <= p["start"]
            assert len(p["probe"]["changes"]) == 4 and all(x["max_abs"] > 0 for x in p["probe"]["changes"])
        for i, rep in enumerate(e["acks"]):
            keys = (
                "submitted",
                "start",
                "drain",
                "uploaded",
                "packed",
                "installed",
                "derived",
                "verified",
                "flushed",
                "confirmed",
            )
            assert [rep[k] for k in keys] == sorted(rep[k] for k in keys)
            assert (
                rep["version"] == version
                and rep["initializations"] == 1
                and rep["idle"]
                and e["start"] <= rep["submitted"] < rep["confirmed"] <= e["end"]
            )
            assert all(rep["weights"][k] == v for k, v in r["weights"][version].items())
            if version:
                prev = result[-1]["acks"][i]
                assert all(
                    rep[k] == prev[k] for k in ("scheduler_pid", "engine_pid", "bindings", "checked", "scale_count")
                )
                assert all(rep[k] != prev[k] for k in ("action", "proposal"))
            p["acks"].append({**rep, **relative(rep, t0, keys)})
        for field in ("weights", "scales", "action", "proposal", "draft_scale"):
            assert all(x[field] == p["acks"][0][field] for x in p["acks"])
        p["overlap"] = overlap([span(p)], [span(a) for a in attempts])
        p["parallel_union"] = duration([(x["submitted"], x["confirmed"]) for x in p["acks"]])
        p["block"] = p["end"] - p["start"]
        result.append(p)
    assert len(result) == 3
    workers = []
    for rank in range(4):
        actor = read(run / f"actor-{rank}.json")
        final = read(run / f"released-{rank}.json")
        assert actor["pid"] == final["pid"] and final["state"] == attempts[-1]["ranks"][rank]["after"]
        assert final["end"] >= r["groups"][-1]["end"]
        workers.append(dict(pid=actor["pid"], ready=actor["ready"] - t0, released=final["end"] - t0))
    for group in r["groups"]:
        v = group["version"]
        assert result[v]["probe"]["end"] <= group["start"] - t0
        if v < 2:
            assert group["end"] - t0 <= result[v + 1]["start"]
    warnings = [
        (run / f"replica-{i}" / "engine.log").read_text(errors="replace").count("leaked semaphore objects")
        for i in range(4)
    ]
    return dict(
        publications=result, actors=workers, warm=[relative(x, t0) for x in r["warm"]], semaphore_warnings=warnings
    )


def merged_checks(dirs, name):
    from collections import Counter

    rows = [read(p / name / "checks.json") for p in dirs]
    out = dict(
        replicas=rows,
        sessions=sum(x["sessions"] for x in rows),
        requests=sum(x["requests"] for x in rows),
        max_batch=max(x["max_batch"] for x in rows),
        max_error=max(x["max_error"] for x in rows),
        graphs={},
    )
    for k in ("prefill", "short", "long"):
        hist = Counter()
        for x in rows:
            hist.update(x["graphs"][k]["histogram"])
        out["graphs"][k] = dict(
            histogram=dict(hist), **{f: sum(x["graphs"][k][f] for x in rows) for f in ("calls", "graphs", "total")}
        )
    return out


def score_summary(run, g, record):
    # Aggregate saved scores offline on the CPU. Do not upload
    # trajectories. Saving the raw scores is part of the measured run.
    import torch

    p = read(run / g["data"] / "protocol.json")
    support = set(p["action_schedule"][0])
    scores = defaultdict(list)
    for i in range(g["first"], g["first"] + 16):
        raw = torch.load(run / record["name"] / f"scores-{i}.pt", map_location="cpu", weights_only=True)
        online, fresh = [raw[k].double() for k in ("behavior", "fresh")]
        centered = record.get("score_centering", False)
        assert ("old" not in raw) == centered
        if not centered:
            old = raw["old"].double()
        assert len(fresh) == len(online) == len(raw["targets"]) == len(raw["types"])
        for index, (kind, tok) in enumerate(zip(raw["types"], raw["targets"].tolist(), strict=True)):
            tag = (
                "first"
                if kind == "route" and tok in support
                else "other"
                if kind == "action"
                else "done"
                if tok == p["done_token_id"]
                else "thinking"
            )
            if tag == "other":
                assert tok in support
            if centered:
                scores[tag].append(fresh[index] - online[index])
            else:
                scores[tag].append((old[index] - online[index], fresh[index] - old[index]))

    def compare(delta):
        v = delta.abs()
        return dict(
            n=v.numel(),
            mae=v.mean().item(),
            p95=v.quantile(0.95).item(),
            maximum=v.max().item(),
            mean_ratio=delta.exp().mean().item(),
            mean_k3=(delta.expm1() - delta).mean().item(),
        )

    assert len(scores["other"]) == 4 * len(scores["first"])
    if centered:
        return {k: dict(current_vs_sampler=compare(torch.stack(v))) for k, v in scores.items()}
    return {
        kind: dict(
            backend=compare(torch.tensor([x.item() for x, y in s], dtype=torch.float64)),
            drift=compare(torch.tensor([y.item() for x, y in s], dtype=torch.float64)),
        )
        for kind, s in scores.items()
    }


def residual_table(d):
    parts = []
    for mode in ("fp8", "bf16"):
        for key, label in (("thinking", "思考"), ("first", "动作首码"), ("other", "动作后四码")):
            m = d["diagnosis"][mode]["summary"][key]
            parts.append(
                (
                    mode.upper(),
                    label,
                    m["actor"]["n"],
                    num(m["behavior"]["maximum"], 6),
                    num(m["actor"]["mae"], 5),
                    num(m["actor"]["p95"], 5),
                    num(m["actor"]["maximum"], 5),
                    num(m["same_hidden"]["mae"], 5),
                    num(m["same_hidden"]["p95"], 5),
                    num(m["same_hidden"]["maximum"], 5),
                )
            )
    result = "<h3>偏差出现在哪里</h3>" + table(
        ["精度", "位置", "n", "抽样与返回最大差", "完整均值", "P95", "最大", "同隐藏均值", "P95", "最大"], parts
    )
    result += """
    <p>另一次同轨迹回放在抽样点读取合法分布，抽样与返回最大差均为零。将服务端投影前的隐藏状态送进独立的 actor 输出头，首码误差接近零，后四码仍有少量偏差。完整重算在首个动作位置已经偏离，定位到投影前，但没有隔离具体层。两条轨迹的实际输入都没有用到草稿专用嵌入行。训练仍独立重算全序列。</p>
    <p>已检查目标索引、动作支持、掩码、温度、显式位置、视觉输入、KV 保留长度和 GDN 输入历史。仍需对照每层的 KV 与 GDN 数值和投机提交状态。待官方训练代码公布后在这组决策上交叉验证。</p>"""
    return result


def backend_table(d):
    rows = []
    for a in d["attempts"]:
        for k, tag in (("thinking", "思考"), ("first", "动作首码"), ("other", "动作后四码"), ("done", "完成符")):
            s = a.get("scores", {}).get(k)
            if not s:
                continue
            x = s["backend"]
            y = s["drift"]
            rows.append(
                (
                    a["name"],
                    f"v{a['version']}",
                    tag,
                    x["n"],
                    num(x["mae"], 5),
                    num(x["p95"], 5),
                    num(x["maximum"], 5),
                    num(y["mae"], 6),
                    num(y["mean_k3"], 6),
                )
            )
    if not rows:
        return ""
    return (
        "<h3>本次并发轨迹的逐 token 核查</h3>"
        + table(["组", "行为版", "位置", "n", "后端 MAE", "后端 P95", "后端最大差", "版本 MAE", "版本 K3 均值"], rows)
        + """
    <p>后端列固定行为版本比较 actor 重算与 SGLang 记录。版本列固定 actor 后端，比较消费与行为两个版本。表内 K3 按 token 聚合，实际门限按整局计算。独立统计自主思考、动作首码、后四码和完成符，不计强制后缀。</p>
    <div class="note warn"><b>动作偏差仍未解决。</b>后端误差没有直接代入版本门限，但行为分布、TIS 和更新方向可能间接影响漂移、终止时机与补采。这里没有消除偏差后重跑的反事实对照，无法量化它对拒绝、轨迹长度或端到端吞吐的因果影响。阶段耗时是这次实际执行成本，不能作为训练效果证据。</div>"""
    )


def collect(path, ablation):
    process = read(path / "process.json")
    t0 = process["start"]
    run = path / "run"
    r = read(run / "run.json")
    hot = r.get("mode") == "hot"
    assert r["verified"] and r["clients"] == 16 and r["devices"] == (8 if hot else 5)
    assert len({g["initial"] for g in r["groups"]}) == 1
    ranks = 4
    attempts = []
    training = []
    for job in r["attempts"]:
        a, gpu = summarize_actor(run / job["name"], job, t0, ranks, r["weights"])
        a["scores"] = score_summary(run, next(g for g in r["groups"] if g["data"] == job["data"]), job)
        samples = [s for rank in a["ranks"] for s in rank["samples"]]
        assert r.get("score_centering", False) == job.get("score_centering", False)
        pairs = (
            (("current_vs_sampler", "behavior"),)
            if r.get("score_centering")
            else (("backend", "behavior"), ("drift", "drift"))
        )
        for key, source in pairs:
            detail = [s[key] for s in a["scores"].values()]
            total = sum(s["n"] for s in detail)
            assert total == sum(s[source]["all"]["tokens"] for s in samples)
            for x, y in (("mae", "mean_abs"), ("mean_k3", "sampled_kl"), ("mean_ratio", "ratio")):
                merges = sum(s["n"] * s[x] for s in detail) / total
                logged = sum(s[source]["all"]["tokens"] * s[source]["all"][y] for s in samples) / total
                assert isclose(merges, logged, rel_tol=1e-5, abs_tol=1e-6)
        training.extend(gpu)
        attempts.append(a)
    updates = [a for a in attempts if a["accepted"]]
    assert len(updates) == 2 and [a["actor"] for a in updates] == [0, 1]
    for a, b in zip(updates[0]["ranks"], updates[1]["ranks"], strict=True):
        assert a["after"] == b["before"] and b["reused"]
    for a in attempts:
        if not a["accepted"]:
            assert all(rk["unchanged"] == v["after"] for rk, v in zip(a["ranks"], updates[0]["ranks"], strict=True))
    groups = [sample(run / g["data"], g, t0, training) for g in r["groups"]]
    assert groups[-1]["version"] == 2 and groups[-1]["status"] == "probe"
    if r.get("score_centering"):
        assert [a["version"] for a in updates] == [0, 0]
        assert [g["version"] for g in groups if g["status"] == "probe"] == [1, 2]
        for g in groups:
            assert g["raw_tokens"] == g["checks"]["topk"]["committed"]
            if g["status"] == "mixed":
                a = next(a for a in attempts if a["name"] == g["name"])
                assert a["scores"]["first"]["current_vs_sampler"]["n"] == g["chunks"]
                assert (
                    sum(x["current_vs_sampler"]["n"] for x in a["scores"].values())
                    == g["raw_tokens"] - 3 * g["chunks"] - 2 * g["calls"]["text"]["n"] - g["n"]
                )
    assert len(set(e["seed"] for g in groups for e in g["episodes"])) == sum(g["n"] for g in groups)
    for a in attempts:
        g = next(g for g in groups if g["name"] == a["name"])
        assert g["version"] == a["version"] and g["end"] <= a["sent"] <= a["start"] < a["end"] <= a["done"]
        assert sorted((x["seed"], x["reward"]) for u in a["ranks"] for x in u["samples"]) == sorted(
            (x["seed"], x["reward"]) for x in g["episodes"]
        )
    engines = []
    fleet = fleet_events(run, r, attempts, t0) if hot else None
    for e in r["engines"]:
        v = e.get("version", 0)
        d = run / (f"replica-{e['replica']}" if hot else f"sample-{v}")
        ready = e["ready"]
        times = [lines(d / f"sim-{i}" / "ready.jsonl")[0]["ready"] for i in range(e["clients"])]
        engine = dict(
            version=v,
            clients=e["clients"],
            runtime=e.get("runtime", dict(weights=r["weights"][0])),
            **relative(e, t0, ("start", "stop", "end")),
            **relative(ready, t0, ("engine_ready", "connected")),
            first_sim=min(times) - t0,
            last_sim=max(times) - t0,
        )
        assert all(engine["runtime"]["weights"][k] == val for k, val in r["weights"][v].items())
        assert all(engine["connected"] <= g["start"] < g["end"] <= engine["stop"] for g in groups if g["version"] == v)
        engines.append(engine)
    if hot:
        fleet["engines"] = engines
        engines = [
            dict(
                version=0,
                clients=16,
                start=min(e["start"] for e in engines),
                connected=max(e["connected"] for e in engines),
                engine_ready=max(e["engine_ready"] for e in engines),
                first_sim=min(e["first_sim"] for e in engines),
                last_sim=max(e["last_sim"] for e in engines),
                stop=min(e["stop"] for e in engines),
                end=max(e["end"] for e in engines),
            )
        ]
    actor = []
    for rank in range(ranks):
        x = read(run / f"actor-{rank}.json")
        actor.append(dict(ready=x["ready"] - t0, events=[dict(name=i["name"], **relative(i, t0)) for i in x["events"]]))
    clock = relative(r, t0, ("start", "actor_start", "actor_end", "end"))
    clock["wall"] = process["end"] - t0
    assert 0 <= clock["start"] < clock["end"] <= clock["wall"]
    gs = [span(g) for g in groups]
    acts = [span(a) for a in attempts]
    # The two spans include local waits/checks. Only the detailed intervals
    # represent overlapping compute submissions to the two GPU pools.
    clock.update(
        groups=duration(gs),
        actor=duration(acts),
        overlap=overlap(gs, acts),
        remainder=clock["wall"] - duration(gs + acts),
        api_compute=sum(g["model_actor"] for g in groups),
    )
    assert isclose(clock["groups"] + clock["actor"] - clock["overlap"] + clock["remainder"], clock["wall"])
    assert clock["overlap"] > 0 and clock["api_compute"] > 0
    env = {k: r["engines"][0]["ready"][k] for k in ("sglang", "torch", "gpu", "patch", "revision", "cuda")}
    return dict(
        implementation=process["implementation"],
        units="seconds from process start, bytes unless MiB, logp in nats",
        clock=clock,
        env=env,
        devices=memory(path, t0, process, attempts),
        fleet=fleet,
        actor_init=actor,
        engines=engines,
        groups=groups,
        attempts=attempts,
        weights=r["weights"],
        ablation=read(ablation),
        diagnosis=read(ablation.with_name("ora-logprob-check.json")),
        verified=True,
    )


STYLE = """
:root{--ink:#152e35;--muted:#50676b;--paper:#f3f5f2;--line:#d6e0dd;--green:#007765;--blue:#3159ac;--gold:#9c5300;--red:#a4452d}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.7 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,nav>div{width:min(1180px,calc(100% - 36px));margin:auto}header{padding:50px 0 22px}h1{font-size:clamp(27px,3.4vw,44px);line-height:1.24;letter-spacing:-.035em;margin:.35em 0}
h2{font-size:24px;line-height:1.4;margin:0 0 15px;letter-spacing:-.025em}h3{font-size:18px;margin:24px 0 10px}
a{color:var(--green)}p{margin:.7em 0}small,.dim{color:var(--muted);font-size:13px}.tag{font:700 12px/1.4 ui-monospace,monospace;color:var(--green);letter-spacing:.1em}code{font:13px ui-monospace,monospace;overflow-wrap:anywhere}
nav{position:sticky;top:0;z-index:3;background:#17383c}nav>div{display:flex;overflow:auto;gap:26px;padding:13px 0}nav a{white-space:nowrap;color:#fff;text-decoration:none;font-size:14px}nav a:hover{text-decoration:underline}
section{background:#fff;border:1px solid var(--line);border-radius:13px;margin:20px 0;padding:26px;scroll-margin-top:63px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:25px}.cards div{background:white;border:1px solid var(--line);border-radius:11px;padding:16px}.cards strong{display:block;font-size:clamp(21px,2.3vw,32px);line-height:1.5;color:var(--green);white-space:nowrap}.cards span{display:block;font-size:14px;font-weight:600}
.note{padding:12px 18px;border-left:4px solid var(--green);background:#ecf7f3;margin:16px 0}.warn{background:#fff4e7;border-color:var(--gold)}
.scroll{overflow:auto;margin:13px 0}table{border-collapse:collapse;width:100%;font-size:13.5px;text-align:right;white-space:nowrap}
th,td{border-bottom:1px solid #e1e8e5;padding:8px 11px;vertical-align:top}th{font-weight:600;color:#41575e;background:#f0f5f3}td:first-child,th:first-child{text-align:left}td.comment,th.comment{text-align:left;white-space:normal;min-width:225px}
tr.group{font-weight:650;background:#e4f2ee;color:#104d46}td.level1{padding-left:30px}td.level2{padding-left:51px;color:var(--muted)}td.level3{padding-left:72px;color:var(--muted)}tbody tr:hover{background:#f4f8fd}
details{border-top:1px solid var(--line);padding-top:12px;margin-top:15px}summary{cursor:pointer;font-weight:600;color:var(--green)}
.axis,.track{display:grid;grid-template-columns:100px minmax(0,1fr);align-items:center;gap:8px;margin:8px 0;font-size:13px}.axis div{display:flex;justify-content:space-between;color:var(--muted);font-size:12px}
.lane{position:relative;height:32px;background:repeating-linear-gradient(90deg,#edf1f0,#edf1f0 calc(25% - 1px),#cbdad5 calc(25% - 1px),#cbdad5 25%);border-radius:4px}
.bar{position:absolute;display:flex;align-items:center;justify-content:center;overflow:hidden;white-space:nowrap;color:white;border-radius:4px;font-size:12px;top:2px;bottom:2px;font-weight:650;cursor:help}
.bar:hover,.bar:focus{outline:2px solid #141b3c;z-index:1}.init{background:#62777c}.train{background:var(--blue)}.roll{background:var(--green)}.loss{background:#aa522b}.overlap{background:#664389}.sync{background:#916300}
#hint{color:#24454b;min-height:31px;padding:5px 10px;font-size:13px;background:#f0f4f3;border-radius:5px}.pos{color:var(--green)}.neg{color:var(--red)}footer{color:var(--muted);margin:26px 0 60px}ul{padding-left:22px}
@media(max-width:780px){.tag{font-size:10px;letter-spacing:0}.cards strong{font-size:19px}h1{font-size:24px;text-wrap:balance}section{padding:16px}.cards{grid-template-columns:1fr 1fr}.cards div{padding:11px}.axis,.track{grid-template-columns:72px minmax(0,1fr);font-size:12px}.axis div,.bar{font-size:10px}header{padding-top:30px}.cards small{font-size:12px}h2{font-size:20px}nav>div{gap:16px}}
@media print{nav{display:none}section{break-inside:auto}tr{break-inside:avoid}.scroll{overflow:visible}table{font-size:10px}*{print-color-adjust:exact}th,td{padding:4px}}
"""


def num(x, n=2):
    return f"{x:,.{n}f}"


def sec(x):
    return num(x) + " s"


def table(cols, rows, tree=False):
    out = '<div class="scroll"><table><thead><tr>'
    for i, k in enumerate(cols):
        c = ' class="comment"' if tree and i == len(cols) - 1 else ""
        out += f"<th{c}>{k}</th>"
    out += "</tr></thead><tbody>"
    for row in rows:
        level, row = (row[0], row[1:]) if tree else (-1, row)
        if len(row) != len(cols):
            raise ValueError(row)
        out += '<tr class="group">' if level == 0 else "<tr>"
        for i, value in enumerate(row):
            c = (
                f' class="level{level}"'
                if tree and not i
                else ' class="comment"'
                if tree and i == len(cols) - 1
                else ""
            )
            out += f"<td{c}>{value}</td>"
        out += "</tr>"
    return out + "</tbody></table></div>"


def detail(label, body):
    return f"<details><summary>{label}</summary>{body}</details>"


def timeline(d):
    c = d["clock"]
    bar_rows = defaultdict(list)

    def bar(lane, name, a, b, cls):
        assert 0 <= a <= b <= c["wall"]
        label = f"{name}　{sec(a)} → {sec(b)}　用时 {sec(b - a)}"
        width = 100 * (b - a) / c["wall"]
        inside = name if width > 5.5 else ""
        if cls == "roll" and 3 < width <= 5.5:
            inside = name.split()[0]
        bar_rows[lane].append(
            f'<span tabindex="0" class="bar {cls}" aria-label="{label}" style="left:{100 * a / c["wall"]:.5f}%;width:{width:.5f}%" title="{label}">{inside}</span>'
        )

    for x in d["engines"]:
        bar("推理启动", "v" + str(x["version"]), x["start"], x["connected"], "init")
        bar("权重交接", "释放推理" if d.get("fleet") else "关闭旧服务", x["stop"], x["end"], "init")
    for g in d["groups"]:
        bar("采样", "回采" if g["status"] == "probe" else g["name"] + " · v" + str(g["version"]), *span(g), "roll")
    if d.get("fleet"):
        times = d["fleet"]["warm"]
        bar("采样", "四副本预热", min(x["start"] for x in times), max(x["end"] for x in times), "init")
        for entry in d["fleet"]["publications"]:
            bar("权重交接", f"在线核验 v{entry['version']}", *span(entry), "sync")
            bar("采样", "定种子检查", *span(entry["probe"]), "init")
    bar("训练", "启动", c["actor_start"], max(r["ready"] for r in d["actor_init"]), "init")
    for a in d["attempts"]:
        bar("训练", a["name"] + (" 更新" if a["accepted"] else " 拒绝"), *span(a), "train" if a["accepted"] else "loss")
        for ev in a["ranks"][0]["events"]:
            if ev["name"] == "publish":
                bar("权重交接", "导出 v" + str(a["actor"] + 1), *span(ev), "sync")
        for g in d["groups"]:
            lo = max(a["start"], g["start"])
            hi = min(a["end"], g["end"])
            if hi > lo:
                bar("训推交集", a["name"] + " × " + g["name"], lo, hi, "overlap")
    axis = "".join(f"<span>{c['wall'] * i / 4:.0f}</span>" for i in range(5))
    body = f'<div class="axis"><b>相对秒数</b><div>{axis}</div></div>'
    for key in ("推理启动", "采样", "训练", "权重交接", "训推交集"):
        body += f'<div class="track"><b>{key}</b><div class="lane">{"".join(bar_rows[key])}</div></div>'
    return (
        body
        + '<div id="hint" aria-live="polite">悬停、轻触或用 Tab 选中时间条可查看起止时刻。</div><p class="dim">灰色表示启动、预热、定种子检查和退出。绿色为采样，蓝色为有效更新，棕红色为拒绝。金色为权重交接，紫色为组采样与训练的交集。</p>'
    )


def stage_table(d):
    rows = []

    def add(level, name, s, info):
        rows.append((level, name, num(s, 3), info))

    def integrate(idx, k):
        return max(a["events"][idx]["end"] - a["events"][idx]["start"] for a in d[k])

    c = d["clock"]
    ainit = max(r["ready"] for r in d["actor_init"]) - c["actor_start"]
    add(0, "进程墙钟", c["wall"], "启动训练脚本至退出，含冷启动、重叠和回采")
    add(1, "训练侧启动", ainit, "与 v0 推理冷启动重叠，截止到全部 rank 就绪")
    for i, label in enumerate(("策略加载", "主权重分片与指纹", "就绪同步")):
        add(2, label, integrate(i, "actor_init"), "取四卡中本项最大值")
    phases = {
        "reference_load": "加载同版本参考策略",
        "reference_data": "旧版轨迹读取",
        "reference_forward": "旧版打分",
        "load": "加载训练轨迹",
        "old_forward": "同版本重算或读取参考分数",
        "forward": "当前策略前向",
        "centering": "REINFORCE、TIS 和头部校正",
        "loss": "损失与统计",
        "gate": "KL 全卡门限",
        "backward": "反向与激活重算",
        "wait_gradients": "等待梯度齐备",
        "reduce_scatter": "梯度规约分片",
        "grad_d2h": "梯度 GPU → CPU",
        "accumulate_cpu": "主机累积",
        "save_scores": "保存逐 token 分数",
        "state_check": "核查 Adam 状态",
        "grad_h2d": "梯度 CPU → GPU",
        "norm": "梯度范数",
        "adam": "Adam 更新",
        "cast_and_check": "回写转换与变化计数",
        "all_gather": "分片拼回完整策略",
        "update_check": "更新与状态核验",
        "fingerprint": "策略指纹",
        "publish": "发布推理快照",
        "reject": "拒绝并复核状态",
        "wait_publish": "等待发布与同步",
    }
    events = []
    for e in d["engines"]:
        events.extend([(e["start"], "init", e), (e["stop"], "stop", e)])
    events.extend((x["start"], "group", x) for x in d["groups"])
    events.extend((x["start"], "actor", x) for x in d["attempts"])
    if d.get("fleet"):
        events.extend((e["start"], "publish", e) for e in d["fleet"]["publications"])
        times = d["fleet"]["warm"]
        events.append((min(e["start"] for e in times), "warm", dict(end=max(e["end"] for e in times))))
    for t, k, x in sorted(events, key=lambda e: e[0]):
        if k == "init":
            add(0, f"v{x['version']} 推理启动", x["connected"] - t, f"{t:.2f} s 开始，并行拉起 {x['clients']} 个环境")
            add(1, "模拟器全部就绪", x["last_sim"] - t, "从服务启动到最后一个 STATION_READY")
            add(1, "引擎就绪", x["engine_ready"] - t, "含解释器、模型加载、量化和建图，和模拟器初始化重叠")
            add(1, "建立仿真连接", x["connected"] - x["engine_ready"], "全部客户端连接完成")
        elif k == "warm":
            add(0, "预热", x["end"] - t, "四个副本各四个环境，单块，包含视觉图建立前的直接执行")
        elif k == "publish":
            add(0, f"v{x['version']} 在线发布与核验", x["block"], "等待全部副本确认，包含 RPC，初次仅预检")
            add(1, "RPC 并集", x["parallel_union"], "跨副本取区间并集，分解见权重交接表")
            add(0, "定种子检查", x["probe"]["end"] - x["probe"]["start"], "确认后每副本八块")
        elif k == "stop":
            add(
                0,
                "释放全部服务" if d.get("fleet") else f"v{x['version']} 释放服务",
                x["end"] - t,
                "从发出停止命令到服务进程退出",
            )
        elif k == "group":
            add(0, f"{x['name']} · v{x['version']} 采样", x["wall"], f"{t:.2f} s 开始，含保存与校验，{x['chunks']} 块")
            add(1, "重置与首帧", x["reset_union"], "多环境区间并集")
            add(1, "观测到动作及思考", x["decisions_union"], "各轮准备、请求、解码区间并集")
            add(2, "图像与输入准备", x["prepare_union"], "与其他环境请求可重叠")
            add(2, "generate 请求", x["generate_union"], "跨会话取并集，含排队与响应")
            add(3, "其中思考请求", x["text_union"], "含第一轮，可能和动作请求同时在途")
            add(2, "调度器调用", x["scheduler"], "各批次调用区间并集，非 GPU kernel 时间")
            add(1, "仿真执行区间", x["execute"], "含渲染、流水线和等待")
            add(2, "环境 step", x["physics"], f"跨环境并集，各环境累计 {sec(x['physics_sum'])}")
            add(2, "step 与请求交集", x["sim_generate"], "任意环境与任意请求，不能重复相加")
            add(1, "保存轨迹", x["save_union"], "线程写入区间并集")
            add(1, "尾部与检查", x["finalization"], "最后一局保存时间戳后至组完成")
        else:
            add(0, f"{x['name']} · 训练侧处理", x["wall"], f"{t:.2f} s 开始，最早 rank 开始到最晚结束")
            agg = x["ranks"][0]["totals"]
            for key in phases:
                if key in agg:
                    mx = max(v["totals"].get(key, 0) for v in x["ranks"])
                    add(1, phases[key], agg[key], f"rank 0 累计，单 rank 最大 {sec(mx)}")
    return table(["阶段及子项", "时间 / s", "计时范围"], rows, True)


def sampling_tables(g):
    calls = g["calls"]
    latency = []
    for key, label in [
        ("open", "首块"),
        ("direct", "稳态直接动作"),
        ("reasoned", "稳态思考后动作"),
        ("initial_text", "首块思考调用"),
        ("later_text", "后续思考调用"),
        ("action", "动作调用"),
        ("done", "完成调用"),
    ]:
        x = calls.get(key, {"n": 0})
        if not x["n"]:
            continue
        v = calls.get(key + "_e2e", {})
        latency.append(
            (
                label,
                x["n"],
                num(1000 * x["mean"], 1),
                num(1000 * x["p50"], 1),
                num(1000 * x["p95"], 1),
                num(1000 * v["p50"], 1) if v.get("n") else "—",
            )
        )
    parts = []
    for key, label in [
        ("prepare", "输入准备"),
        ("prefill", "提交到 prefill 返回"),
        ("verify", "验证跨度"),
        ("return", "返回客户端"),
        ("decode", "协议检查与解码"),
        ("step_wait", "动作请求至下一帧"),
    ]:
        v = calls.get(key, {})
        if v.get("n"):
            parts.append((label, v["n"], num(v["total"]), num(v["mean"] * 1000, 2), num(v["p95"] * 1000, 2)))
    gr = g["checks"]["graphs"]
    batch = []
    max_batch = 4 if "replicas" in g["checks"] else 16
    for k, label in [("prefill", "Prefill"), ("short", "动作短验证"), ("long", "长验证含混批")]:
        v = gr[k]
        batch.append(
            (
                label,
                v["calls"],
                v["graphs"],
                num(v["total"] / v["calls"]) if v["calls"] else "—",
                v["histogram"].get(str(max_batch), 0),
                max(map(int, v["histogram"]), default=0),
            )
        )
    episodes = [
        (
            e["slot"],
            e["seed"],
            e["reward"],
            e["chunks"],
            e["terminal"],
            num(e["reset"]),
            num(e["episode"]),
            num(e["save"]),
            num(e["wait"]),
        )
        for e in g["episodes"]
    ]
    body = table(["类型", "n", "均值 ms", "P50 ms", "P95 ms", "观测至解码 P50 ms"], latency)
    body += table(["请求分解", "n", "累计 s", "均值 ms", "P95 ms"], parts)
    body += table(["调度批次", "调用", "走图批次", "平均 batch", f"batch {max_batch} 次数", "峰值"], batch)
    body += f"<p>草稿命中 {g['accepted']:,} / {g['proposed']:,}。{g['ticks']:,} 次底层环境 step 与同一环境请求的交集累计 {sec(g['same_env'])}，与任意调度批次的墙钟交集 {sec(g['sim_scheduler'])}。单次行为分数复核最大绝对误差 {g['checks']['max_error']:.2g}。</p>"
    body += table(["环境", "策略种子", "终奖", "块", "末轮", "重置 s", "局耗时 s", "保存 s", "组内等待 s"], episodes)
    return detail(f"{g['name']} · v{g['version']}　请求、批次与逐局明细", body)


def memory_table(d):
    rows = []
    for a in d["attempts"]:
        if not a["accepted"]:
            continue
        for r in a["ranks"]:
            m = r["device"]
            rows.append(
                (
                    a["actor"] + 1,
                    r["rank"],
                    f"{m['longest']:,}",
                    num(m["peak_mib"] / 1024),
                    num(m["headroom_mib"] / 1024),
                    num(r["peak"] / 2**30),
                    num(r["reserved"] / 2**30),
                    m["samples"],
                    num(m["gap"], 3),
                )
            )

    def peak(step):
        return max(x["device"]["peak_mib"] for x in [a for a in d["attempts"] if a["accepted"]][step]["ranks"]) / 1024

    capacity = d["devices"][-1]["total_mib"] / 1024
    return (
        f"""<h3>两次有效更新的显存</h3>
    <p>整卡容量 {capacity:.2f} GiB。首步四卡最大采样峰值 {peak(0):.2f} GiB，第二步 {peak(1):.2f} GiB，第二步最小采样余量 {capacity - peak(1):.2f} GiB。首步反向时已有 FP32 主权重，第一次 Adam 调用创建两阶矩。第二步反向与约 {8985383424 * 2 / 2**30:.2f} GiB/卡的两阶矩共存。序列和显存分配器状态也有变化，差额不能全部归到 Adam。</p>"""
        + table(
            ["更新", "rank", "最长序列", "整卡峰值", "整卡余量", "allocated", "reserved", "整卡采样 n", "最大间隔 s"],
            rows,
        )
        + """
    <p class="dim">容量单位 GiB。各列只统计该 rank 处理该组的窗口，最长序列为实际完整回放 token 数。allocated、reserved 为复位后 PyTorch 峰值，两者包含关系不能相加。余量用设备总容量减去 nvidia-smi 采样峰值，采样可能漏峰。重计算和激活卸载保持原配置。</p>"""
    )


def publication_table(d):
    fleet = d["fleet"]
    events = fleet["publications"]
    rows = []
    hashes = []
    timings = []
    evidence = []
    for event in events:
        v = event["version"]
        transfer = event.get("transfer")
        q = event["acks"][0]
        probe = event["probe"]
        rows.append(
            (
                f"v{v}",
                num(transfer["copied"] - transfer["start"]) if v else "—",
                num(transfer["end"] - transfer["copied"]) if v else "—",
                num(event["start"] - transfer["end"]) if v else "—",
                num(event["block"]),
                num(event["parallel_union"]),
                num(event["overlap"]),
                num(probe["end"] - probe["start"]),
                num(probe["end"] - transfer["start"]) if v else "—",
            )
        )
        hashes.append(
            (
                f"v{v}",
                q["weights"]["fp8"][:12],
                q["scales"][:12],
                q["weights"]["head"][:12],
                q["action"][:12],
                q["proposal"][:12],
                q["draft_scale"][:12],
            )
        )
        for i, x in enumerate(event["acks"]):
            changes = probe["changes"][i] if v else {}
            evidence.append(
                (
                    f"v{v}",
                    i,
                    x["engine_pid"],
                    x["scheduler_pid"],
                    x["initializations"],
                    x["checked"],
                    x["bindings"],
                    changes.get("n", "—"),
                    num(changes["max_abs"], 6) if v else "—",
                )
            )
            stamps = [
                x[k]
                for k in (
                    "submitted",
                    "drain",
                    "uploaded",
                    "packed",
                    "installed",
                    "derived",
                    "verified",
                    "flushed",
                    "confirmed",
                )
            ]
            timings.append(
                (
                    f"v{v}",
                    i,
                    *[num(b - a, 4) for a, b in zip(stamps, stamps[1:])],
                    num(event["end"] - x["confirmed"], 4),
                )
            )
    shared = events[-1]["acks"][0]
    probe = d["groups"][-1]
    text = f"""<p>四个推理进程和调度器各启动一次。四个 actor 进程在最终回采后才释放，Adam 状态再次核验。每轮封锁新组，确认无在途请求和活动会话，复用 SGLang 调度器 RPC。rank 0 发布 {shared["bytes"] / 1e9:.2f} GB 语言策略至共享内存盘，四份副本并行读取、打包、原地写入并校验。视觉权重与优化器不传给推理副本。</p>"""
    text += table(
        [
            "版本",
            "actor D2H",
            "写共享内存",
            "待下发",
            "发布阻塞",
            "RPC 并集",
            "与训练交集",
            "定种子检查",
            "导出至检查结束",
        ],
        rows,
    )
    text += '<p class="dim">单位为秒。v0 只做初始一致性核验。发布阻塞为发起四路下发到全部确认，包含排队、主机校验和慢副本等待。RPC 并集按四个引擎的提交至确认求并集。待下发是写完后的间隔。导出已计入训练窗口，交集按发布阻塞与各次训练侧处理的区间计算，不能重复加总。</p>'
    text += table(
        [
            "版本",
            "副本",
            "RPC 与排空",
            "读与 H2D",
            "打包",
            "原地写入",
            "派生头",
            "校验",
            "刷新缓存",
            "确认返回",
            "等全体",
        ],
        timings,
    )
    text += f"""<p>原地写入包括投影和逐通道尺度。核对 {shared["scale_count"]} 份尺度、共享嵌入中的 DFlash mask 行、动作子词表和提案头。KV 的 {shared["kv_constants"]} 个运行时尺度保持不变。重置 KV 分配器、GDN 和草稿缓存。启动后各版本检查图所用存储地址、形状和步长，实际采样要求 FA3、视觉图、prefill、长短验证图与行为分数全部通过。</p>"""
    text += table(["版本", "首层 FP8", "FP8 尺度", "动作头样本", "动作子头", "草稿提案样本", "草稿尺度"], hashes)
    text += '<p class="dim">表中指纹为四个副本一致的摘要前 12 位。尺度或局部样本可在小步更新后保持相同，另有逐张量检查。</p>'
    text += table(
        ["版本", "副本", "引擎 PID", "调度 PID", "累计启动", "核对张量", "绑定数", "共同前缀 n", "最大 |Δ logp|"],
        evidence,
    )
    text += f"""<p>每版确认后，各副本用同一初态和同一种子做八块检查，仅比较与上版共有的思考前缀。四个副本均有分数变化。另用 v2 正式回采 {probe["n"]} 局共 {probe["chunks"]} 块，终奖为 {probe["success"]}/{probe["n"]}。预热、定种子检查和验证都排除在训练成功率与组吞吐之外。</p>"""
    return text


def compare_runs(d):
    if not d.get("baseline"):
        return ""
    rows = []
    rates = []
    for run in (d["baseline"], d):
        c = run["clock"]
        m = run.get("fleet")
        gs = [g for g in run["groups"] if g["status"] != "probe"]
        rate = sum(g["chunks"] for g in gs) / sum(g["wall"] for g in gs)
        rates.append(rate)
        rows.append(
            (
                "4+4 常驻" if m else "1+4 重启（诊断）",
                num(c["wall"]),
                num(rate),
                num(c["overlap"]),
                num(c["api_compute"]),
                sum(not a["accepted"] for a in run["attempts"]),
                num(sum(x["wall"] for x in gs)),
                num(sum(x["wall"] for x in run["attempts"] if x["accepted"])),
            )
        )
    return (
        "<h3>正式 4+4 与此前 1+4 诊断</h3>"
        + f"""<p>本次候选组采样吞吐为此前的 {rates[1] / rates[0]:.2f} 倍，完整流程用时为此前的 {d["clock"]["wall"] / d["baseline"]["clock"]["wall"]:.1%}。两次各用四张训练卡，采样阶段的变化不会等比例缩短整轮。</p>"""
        + table(
            [
                "配置",
                "完整墙钟 s",
                "采样块/s",
                "窗口交集 s",
                "前后向∩调度 s",
                "KL 拒绝组",
                "候选组墙钟 s",
                "两次更新 s",
            ],
            rows,
        )
        + """
    <p class="dim">同节点、模型、初态、16 局、4 卡训练、80 块上限与采样规则。两次运行之间改变了卡数、批次、权重交接、验证局数和预热。1+4 是开发中间版的诊断记录，C 组期间另有单卡低优先级接口检查。后续明细只用本次 4+4 的数据。均仅一次，不据此单独归因热更或异步的净加速。</p>"""
    )


def critical_path(d):
    c = d["clock"]
    groups = d["groups"]
    jobs = d["attempts"]
    total = c["wall"]
    calls = [span(a) for a in jobs]
    assert isclose(duration(calls), sum(a["wall"] for a in jobs))
    assert min(a[0] for a in calls) >= groups[0]["start"]
    assert max(a[1] for a in calls) <= groups[-1]["start"]
    covered = []

    def note(label, t, explain):
        assert t >= -1e-6
        covered.append((label, t, explain))

    note("启动到首组", groups[0]["start"], "含并行启动、预热与 v0 检查")
    for accept, label in ((True, "有效组训练"), (False, "被拒组处理")):
        jobs_of_kind = [a for a in jobs if a["accepted"] == accept]
        if jobs_of_kind:
            note(
                label,
                sum(a["wall"] for a in jobs_of_kind),
                "、".join(a["name"] for a in jobs_of_kind) + "，含与推理或在线发布的交集",
            )
    group_intervals = [span(g) for g in groups if g["status"] != "probe"]
    note(
        "训练外候选采样",
        duration(group_intervals) - overlap(group_intervals, calls),
        "含补采，扣除训练侧处理期间的部分",
    )
    checks = [span(g) for g in groups if g["status"] == "probe"]
    note("训练外回采", duration(checks) - overlap(checks, calls), "新策略短局，不含定种子探针")
    note("退出", total - groups[-1]["end"], "最终回采结束至进程退出")
    note("其余间隔", total - sum(v for k, v, n in covered), "含未被训练覆盖的下发、探针、等待及调度")
    assert isclose(sum(x[1] for x in covered), total)
    return (
        "<h3>整轮墙钟如何分配</h3><p>每段时间只计一次。采样与训练重叠时优先计入训练。此表描述实测时间的构成，无法推算去掉某阶段后的净收益。</p>"
        + table(["区间", "墙钟 s", "占比", "范围"], [(k, num(v), f"{v / total:.1%}", n) for k, v, n in covered])
    )


def render(d):
    if "current_vs_sampler_k3" in d["attempts"][0]:
        raise ValueError("Use compare_centering.py for the centered experiment")
    hot = bool(d.get("fleet"))
    replicas = 4 if hot else 1
    title = "四副本在线热更新" if hot else "单推理卡与四卡训练"
    subtitle = "4 个单卡 SGLang 副本，每个并发 4 局" if hot else "1 张推理卡共享 SGLang，版本切换时重启服务"
    headline = (
        "推理引擎只初始化一次，四副本 v1 / v2 发布阻塞分别为 "
        + "、".join(sec(x["block"]) for x in d["fleet"]["publications"][1:])
        + "。"
        if hot
        else "切换版本时重新加载了引擎。"
    )

    c = d["clock"]
    groups = d["groups"]
    at = d["attempts"]
    training = [g for g in groups if g["status"] != "probe"]
    valid = [a for a in at if a["accepted"]]
    selected = [g for g in training if any(x["name"] == g["name"] for x in valid)]
    probe = groups[-1]
    samples = sum(x["n"] for x in training)
    completed = sum(x["chunks"] for x in training)
    total = sum(x["wall"] for x in training)
    success = sum(g["success"] for g in training)
    wait = mean(e["wait"] for g in training for e in g["episodes"])
    reject = [a for a in at if not a["accepted"]]
    retries = sum(x["status"] == "uniform" for x in training)
    text = sum(x["pure"] for x in training)
    tokens = sum(g["raw_tokens"] for g in training)
    steps = sum(g["physics"] for g in training)
    model = sum(g["generate_union"] for g in training)
    load = sum(x["connected"] - x["start"] for x in d["engines"])
    backward = sum(x["ranks"][0]["totals"]["backward"] for x in valid)
    fwd = sum(x["ranks"][0]["totals"]["old_forward"] + x["ranks"][0]["totals"]["forward"] for x in valid)
    sizes = d["devices"]

    def section(tag, title, body):
        return f'<section id="{tag}"><h2>{title}</h2>{body}</section>'

    def card(title, big, note):
        return f"<div><span>{title}</span><strong>{big}</strong><small>{note}</small></div>"

    intro = card("完整墙钟", sec(c["wall"]), "含冷启动、回采与退出")
    intro += card("组采样吞吐", num(completed / total) + " 块/s", f"{completed:,} 块 · {samples} 局")
    intro += card("采样与训练交集", sec(c["overlap"]), "组窗口与训练侧处理窗口")
    intro += card("有效更新", f"2 / {len(at)} 次", f"v0 → v1 → v2 · 丢弃 {len(reject) + retries} 组")
    version = d["implementation"]
    out = [
        f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Ora · H20 异步在线训练实测</title><style>{STYLE}</style></head>
<body><main><header><div class="tag">ORA　/　SIM RL　　·　　H20 × {len(sizes)}　　/　　ABC MUJOCO</div>
<h1>{"16 路并发采样与两次异步策略更新" if hot else "诊断记录 · 单卡采样与四卡训练"}</h1>
<p>{title} · ABC 摆盘。{subtitle}，4 张训练卡保留 Actor 和 Adam 状态。每组 16 条同初态轨迹，单局最多 80 个动作块。验证对象为完整语言策略的计算链路。</p>
<div class="cards">{intro}</div></header></main>
<nav><div><a href="#read">结论</a><a href="#time">时间线</a><a href="#tree">分层计时</a><a href="#sample">并发采样</a><a href="#actor">策略更新</a><a href="#sync">同步与显存</a><a href="#paired">精度消融</a><a href="#scope">复跑边界</a></div></nav><main>"""
    ]
    if reject:
        rejected = reject[0]
        unused = next(g for g in training if g["name"] == rejected["name"])
        story = f"组 {rejected['name']} 的 v0 数据送入 v1 actor 时，最大逐局漂移为 {rejected['kl']['maximum']:.5f}，触发 0.01 门限。该组采样 {sec(unused['wall'])}，训练侧处理 {sec(rejected['wall'])}，整组未更新。部署 v1 后另采的 {valid[-1]['name']} 组用时 {sec(selected[-1]['wall'])}。重叠的这一批数据没有产生第二次更新，不能把交集当作净提速。"
    else:
        story = (
            "第二批 v0 轨迹在 v1 上通过逐局门限，参与了第二次更新。本次没有同配置串行对照，交集不能直接换算成净提速。"
        )
    lagged = next(g for g in training if g["name"] == at[1]["name"])
    queue = at[1]["sent"] - lagged["end"]
    active = sum(a["wall"] for a in valid)
    ab = d["ablation"]["summary"]
    out.append(
        section(
            "read",
            "主要结论",
            f"""
    <p><b>实际达到 {max(g["checks"]["max_active"] for g in training)} 路同时活跃，调度批次最高 {max(g["checks"]["max_batch"] for g in training)}。</b>采样窗口共 {sec(total)}，其中至少一个生成请求在途 {sec(model)}，环境 step 并集 {sec(steps)}，其中 {sec(sum(g["sim_generate"] for g in training))} 与在途请求重叠。{headline}从启动到服务可用耗时 {sec(load)}，也是短跑要付出的成本。</p>
    <p><b>两次有效更新占完整墙钟的 {active / c["wall"]:.1%}。</b>两次共 {sec(active)}，rank 0 反向含重算 {sec(backward)}，旧分数与当前策略前向合计 {sec(fwd)}。{lagged["name"]} 组采样结束后等了 {sec(queue)} 才送入训练。{story}</p>
    <p><b>关掉 FP8 后，思考和动作的变化不同。</b>同轨迹思考分数平均绝对偏差下降 {ab["thinking"]["mae_drop"]["relative"]:.1%}，动作后四码的 BF16 残余仍达 {ab["other"]["bf16"]["mae"]:.3f} nat。仅切换精度无法解释动作差异。偏差对拒绝和吞吐的因果影响仍未知。</p>
    <p><b>端到端吞吐。</b>按全部墙钟折算，每小时 {7200 / c["wall"]:.2f} 次有效更新。含丢弃组的候选数据为 {completed / c["wall"]:.2f} 块/s，进入有效更新的为 {sum(x["chunks"] for x in selected) / c["wall"]:.2f} 块/s。只观测了两个更新，包含一次性成本。</p>
    {compare_runs(d)}
    <div class="note">采集 {samples} 局，终局成功 {success} 局（{success / samples:.1%}）。真正进入两次更新的 32 局共 {sum(g["chunks"] for g in selected):,} 块。全同奖组 {retries} 个，版本门限拒绝 {len(reject)} 个。回采验证不计入成功率。</div>""",
        )
    )
    out.append(
        section(
            "time",
            "01　从进程启动到 v2 回采",
            timeline(d)
            + f"""
    <p>按单调时钟计算，全部采样窗口 {sec(c["groups"])}（含回采），训练侧处理 {sec(c["actor"])}，两者重叠 {sec(c["overlap"])}。其余 {sec(c["remainder"])} 含启动、等待、推理侧发布与进程收尾。相加后扣掉一次交集，得到 {sec(c["wall"])}。</p>
    <p class="dim">将范围缩小到任一训练卡的前后向与 SGLang 调度调用，区间交集为 {sec(c["api_compute"])}。调度调用由主机进入和返回时刻确定，不能推断 GPU 内核同时运行的精确时长。权重导出位于训练窗口内部。</p>"""
            + critical_path(d),
        )
    )
    out.append(
        section(
            "tree",
            "02　按开始时刻展开计时",
            '<p class="dim">深色行为父阶段，缩进表示子项。不同资源与同一阶段的子项可能重叠。训练子项按操作类型合并四个微批，表中同一列保留 rank 0 的真实记录。</p>'
            + stage_table(d),
        )
    )
    rows = []
    for g in groups:
        chk = g["checks"]
        status = {"probe": "回采", "uniform": "同奖", "mixed": "更新" if g in selected else "超门限"}[g["status"]]
        rows.append(
            (
                g["name"],
                "v" + str(g["version"]),
                status,
                f"{g['success']}/{g['n']}",
                g["chunks"],
                num(g["wall"]),
                num(g["group_rate"]),
                str(chk["max_active"])
                + " / "
                + str(chk.get("in_flight", "—"))
                + " / "
                + str(chk.get("concurrent_schedulers", "—")),
                f"{g['batch']['mean']:.1f} / {chk['max_batch']}",
                num(g["tail"]["mean"]),
                num(g["tail"]["maximum"]),
            )
        )
    sampling = table(
        [
            "组",
            "版本",
            "用途",
            "成功",
            "块数",
            "采样 s",
            "块/s",
            "活跃 / 请求 / 调度",
            "平均/峰值 batch",
            "等待均值 s",
            "最长 s",
        ],
        rows,
    )
    sampling += f"""<p>三列并发峰值依次为首末调度之间的活跃会话、同时在途的 generate 请求和同时处在调度调用内的副本数。batch 按单个调度器的实际请求数统计。对每个会话，从本局保存完成到最后一局保存完成计算组内等待，训练候选组平均 {sec(wait)}。达到 80 块上限的有 {sum(e["chunks"] == g["budget"] for g in training for e in g["episodes"])}/{samples} 局，实际长度范围 {min(e["chunks"] for g in training for e in g["episodes"])}–{max(e["chunks"] for g in training for e in g["episodes"])} 块。吞吐按实际块数除以组墙钟，含 reset、执行、保存和检查。所有训练候选组共输出 {tokens:,} 个 token（含控制符），组窗口吞吐 {tokens / total:.1f} token/s。</p>
    <h3>思考量与实际调度</h3>"""
    rows = []
    for g in groups:
        v = g["calls"]["text"]
        rows.append(
            (
                g["name"],
                v["n"],
                g["pure"],
                num(g["text_union"]),
                num(g["pure"] / g["text_union"]),
                num(g["pure"] / v["total"]),
                num(g["pure"] / g["wall"]),
                num(g["scheduler"]),
                num(g["sim_generate"]),
            )
        )
    sampling += table(
        [
            "组",
            "思考轮",
            "纯文本 token",
            "请求并集 s",
            "并集 token/s",
            "按请求累计 token/s",
            "按整组 token/s",
            "调度并集 s",
            "仿真∩请求 s",
        ],
        rows,
    )
    sampling += f"""<p class="dim">纯思考排除开头路由、停止、换行和终止符，共 {text:,} 个训练候选 token。按并集计算并发吞吐，按累计请求时长计算单流加权速率。均含 prefill、验证和调度。三种分母对应不同问题。</p>
    <p>每块按时间顺序合并此前的思考与动作。稳态排除每局第一块。请求分解使用客户端提交到首批返回、后续验证跨度和返回客户端三个相邻区间，包含排队。输入准备与请求统计为跨会话累计。动作到下一帧的等待可与后续物理执行分离。</p>"""
    latency = []
    for g in training:
        for k, label in (("open", "首块"), ("direct", "稳态直接动作"), ("reasoned", "稳态思考后动作")):
            row = g["calls"].get(k)
            if not row:
                continue
            wall = g["calls"][k + "_e2e"]
            latency.append(
                (
                    g["name"],
                    label,
                    row["n"],
                    num(row["mean"] * 1000, 1),
                    num(row["p50"] * 1000, 1),
                    num(row["p95"] * 1000, 1),
                    num(wall["p50"] * 1000, 1),
                    num(wall["p95"] * 1000, 1),
                )
            )
    sampling += "<h3>一次观测到可执行动作</h3>" + table(
        ["组", "路径", "块数", "生成均值", "生成 P50", "生成 P95", "观测至解码 P50", "观测至解码 P95"], latency
    )
    sampling += '<p class="dim">单位 ms。生成时长对该块涉及的请求求和。观测至解码从当前帧准备开始计到动作解码完成，含中间轮次及客户端调度，未包含送入环境执行的时间。</p>'
    sampling += "".join(sampling_tables(g) for g in groups)
    sampling += vision_table(groups)
    out.append(section("sample", "03　采样吞吐与组内等待", sampling))

    rows = []
    for a in at:
        samples_a = [s for r in a["ranks"] for s in r["samples"]]

        def weighted(k, v):
            cells = [s["behavior"][k] for s in samples_a]
            return sum(c[v] * c["tokens"] for c in cells) / sum(c["tokens"] for c in cells)

        rows.append(
            (
                a["name"],
                f"v{a['version']} → v{a['actor']}",
                num(a["wall"]),
                num(a["compute"]),
                num(a["kl"]["maximum"], 6),
                str(sum(s["drift"]["all"]["sampled_kl"] >= 0.01 for s in samples_a)) + "/16",
                num(weighted("all", "mean_abs"), 4),
                num(weighted("all", "ratio"), 4),
                num(a["min_ess"], 4),
                f"{mean(s['tis_clip'] for s in samples_a):.2%}",
                "通过" if a["accepted"] else "拒绝",
            )
        )
    act = table(
        [
            "组",
            "行为 → 消费",
            "墙钟 s",
            "前后向并集 s",
            "最大 KL",
            "超限局数",
            "后端 MAE",
            "后端比值",
            "最小 ESS 占比",
            "TIS 截断",
            "处理",
        ],
        rows,
    )
    act += "<p>同一后端的漂移按每局 mean(expm1(δ) − δ) 估计，δ 为当前与旧版 actor 的 logp 差，门限严格小于 0.01。后端 MAE 与平均比值按 token 加权，用相同版本的 actor 与在线分数计算。TIS 权重为 min(2, exp(old − behavior))，截断比例按局平均。漂移和后端偏差分开检验。</p>"
    transfers = (
        sum(sum(r["totals"][k] for k in ("grad_d2h", "accumulate_cpu", "grad_h2d")) for j in valid for r in j["ranks"])
        / 8
    )
    comm = sum(sum(r["totals"][k] for k in ("reduce_scatter", "all_gather")) for j in valid for r in j["ranks"]) / 8
    act += f"<p>跨两次有效更新和四张卡，平均每卡每次梯度搬运与主机累积占用 {sec(transfers)}，规约分片与参数聚合占用 {sec(comm)}。这是同步计时的阶段成本，不能直接解释为关掉卸载就能节省的时间。激活卸载开销未单独测量。</p>"
    act += "<h3>连续 Adam 与数据搬运</h3><p>每卡依次处理四条完整轨迹。全组先算中心化优势，分母固定为 16 × 96 × 514。梯度以 FP32 规约分片并在 CPU 页锁定内存累积，整组完成后传回 GPU。Adam 的 FP32 主权重、一二阶矩和步号一直驻留 GPU，四卡分别持有四分之一。模型更新后按原精度回写再 all-gather。</p>"
    rows = []
    for a in valid:
        for r in a["ranks"]:
            t = r["totals"]
            rows.append(
                (
                    a["name"],
                    r["rank"],
                    len(r["samples"]),
                    num(t["old_forward"] + t["forward"] + t.get("reference_forward", 0)),
                    num(t["backward"]),
                    num(t["wait_gradients"]),
                    num(t["reduce_scatter"]),
                    num(t["grad_d2h"]),
                    num(t["accumulate_cpu"]),
                    num(t["grad_h2d"]),
                    num(t["adam"], 3),
                    num(t["all_gather"]),
                    num(r["peak"] / 2**30),
                )
            )
    act += table(
        ["组", "rank", "局", "前向", "反向", "等梯度", "规约", "D2H", "主存累积", "H2D", "Adam", "聚合", "峰值 GiB"],
        rows,
    )
    info = valid[1]["ranks"][0]["before"]
    act += f"""<p class="dim">除显存外用秒计。显存是 PyTorch 分配峰值。通信、搬运均在各卡同步计时，包含框架调用与排队；规约包含类型转换。激活换入换出包含在前后向内，未单列。每卡 Adam 状态含主权重 {info["bytes"] / 2**30:.2f} GiB，{info["tensors"]} 组参数分片，每个微批梯度 D2H 约 {8985383424 / 2**30:.2f} GiB，每步 H2D 一次同等大小。</p>"""
    rows = []
    for a, b in zip(valid[0]["ranks"], valid[1]["ranks"], strict=True):
        rows.append(
            (
                a["rank"],
                a["after"]["sample"][:14],
                b["before"]["sample"][:14],
                b["after"]["sample"][:14],
                "1 → 2",
                num(b["after"]["sample_abs"][1], 7),
                num(b["after"]["sample_abs"][2], 10),
            )
        )
    act += table(["rank", "首步后摘要", "次步前摘要", "次步后摘要", "步号", "一阶矩抽样 L1", "二阶矩抽样 L1"], rows)
    act += '<p class="dim">在进程内核对所有状态张量地址和步数。摘要抽取每片的 step、主权重及两阶矩各一个数，表中展示摘要前 14 位。抽样不能替代全量内容校验。四卡小模型另与普通 Adam 对照了两步参数和状态。</p>'
    rows = []
    for a in valid:
        for k, v in a["ranks"][0]["update"].items():
            rows.append(
                (
                    a["name"],
                    k,
                    f"{v['count']:,}",
                    f"{v['grad_norm']:.6g}",
                    f"{v['changed']:,}",
                    f"{v['changed'] / v['count']:.2%}",
                )
            )
    act += detail(
        "全语言策略各模块的梯度与变化", table(["组", "模块", "参数量", "梯度 L2", "变化量", "变化比例"], rows)
    )
    act += backend_table(d)
    for a in reject:
        scores = a["scores"]
        q = [(s["drift"]["n"] * s["drift"]["mean_k3"], k) for k, s in scores.items()]
        frac = sum(v for v, k in q if k in ("first", "other")) / sum(v for v, k in q)
        act += f"<p>{a['name']} 组全部已采决策的版本漂移 K3 项加总，动作五个位置合计占 {frac:.1%}。这是已采轨迹上的贡献分解。实际校验按整局执行，版本漂移与同版本后端偏差使用不同的比较对象。</p>"
    out.append(section("actor", "04　版本门限与连续优化器", act))
    rows = []
    for i, w in enumerate(d["weights"]):
        deployed = next((e for e in d["engines"] if e["version"] == i), None)
        rows.append(
            (
                f"v{i}",
                w["fp8"][:14],
                w["head"][:14],
                "匹配" if deployed else "未部署",
                sec(valid[i - 1]["publish"]) if i else "—",
                sec(deployed["connected"] - deployed["start"]) if deployed else "—",
            )
        )
    sync = table(["版本", "首层 FP8 摘要", "动作头样本摘要", "部署核验", "导出至内存盘", "服务启动至可用"], rows)
    sync += f"""<p>只在组边界更换推理权重。每次部署从快照重新量化并新建图、动作子头、KV 与 GDN。v2 验证局执行 {probe["chunks"]} 块，同初态终奖 {probe["success"]}。指纹覆盖首层 MLP 与输出头样本。重载还包含解释器、仿真器与建图，无法单列纯量化时间。</p>"""
    if hot:
        sync = publication_table(d)
    else:
        sync += '<p class="dim">本次为 1+4 运行，C 组阶段使用另一张空闲卡进行低优先级热更接口预检，未纳入本页计时和显存统计。存在主机资源竞争的可能。</p>'
    sync += memory_table(d)
    sync += table(
        ["设备角色", "整卡峰值 GiB", "采样次数", "最大采样间隔 s", "最后读数 MiB"],
        [
            (
                f"推理与渲染 {i}" if i < replicas else f"训练 rank {i - replicas}",
                num(g["peak_mib"] / 1024),
                g["samples"],
                num(g["gap"], 3),
                g["last_mib"],
            )
            for i, g in enumerate(sizes)
        ],
    )
    sync += '<p class="dim">nvidia-smi 目标间隔 200 ms，实际间隔受负载影响。整卡采样包括缓存与上下文，可能漏掉短峰值。优化器内存已包含在整卡峰值内。</p>'
    if hot:
        full = max(sizes, key=lambda x: x["gap"])
        active_gap = max(r["device"]["gap"] for a in at for r in a["ranks"])
        sync += f"""<p>全程最长采样间隔 {sec(full["gap"])} 从第 {num(full["gap_start"])} 秒开始。训练侧处理各组期间，各 rank 的最大采样间隔为 {active_gap:.3f} s。最后一次采样的最大显存读数为 {max(g["last_mib"] for g in sizes)} MiB。</p>"""
        if any(d["fleet"]["semaphore_warnings"]):
            sync += f"""<p class="dim">驱动返回成功。{sum(bool(v) for v in d["fleet"]["semaphore_warnings"])} 个引擎日志中出现 Python resource_tracker 退出清理信号量的警告。显存释放情况以设备读数为准，未逐项验证系统信号量回收。</p>"""
    out.append(section("sync", "05　权重交接、回采与显存", sync))
    rows = []
    for key, label in (("thinking", "思考"), ("first", "动作首码"), ("other", "动作后四码"), ("all", "全部")):
        v = ab[key]

        def delta(k):
            diff = v[k + "_drop"]
            return f"{diff['absolute']:+.5f}（{diff['relative']:+.2%}）"

        rows.append(
            (
                label,
                v["n"],
                num(v["fp8"]["mae"], 5),
                num(v["bf16"]["mae"], 5),
                delta("mae"),
                num(v["fp8"]["p95"], 5),
                num(v["bf16"]["p95"], 5),
                delta("p95"),
            )
        )
    paired = """<p>独立于正式计时。更新前在原始 v0 上取两局各 24 块，FP8 在线与强制回放的全部 730 个决策分数逐一相同。两种精度回放使用相同图像、冻结特征、历史、位置、已生成 token、温度、词表、决策掩码和淘汰规则。按 |logp(actor) − logp(SGLang)| 统计，下降量为 FP8 减 BF16，相对值以 FP8 为分母。</p>"""
    paired += table(["决策", "n", "FP8 均值", "BF16 残余", "均值下降", "FP8 P95", "BF16 P95", "P95 下降"], rows)
    paired += '<div class="note warn">两侧 BF16 前向都关闭 FP8。DFlash2 草稿由现有压缩权重展开为 BF16，不能恢复打包前的精度。投机边界和矩阵内核可能改变。增量 GDN 与整段 FLA、FA3 与 SDPA 的差异仍在。动作首码的平均误差反而增大，样本量不足以单独归因。</div>'
    paired += residual_table(d)
    out.append(section("paired", "06　同轨迹概率偏差消融", paired))
    env = d["env"]
    out.append(
        section(
            "scope",
            "07　实现与测量边界",
            f"""
    <p>实现 <code>{version}</code>。SGLang {escape(env["sglang"])}，源码 <code>{env["revision"][:12]}</code>。PyTorch {escape(env["torch"])}，CUDA {env["cuda"]}。使用 Ora 补丁版、FA3、DFlash2、动作短验证与视觉及 prefill/decode 图。真实批次和重放次数见组明细。目标策略与 actor 前向使用 FP8 W8A8，反向为 BF16 直通梯度，保留原有 FP32 参数。冻结视觉编码器、动作编解码与草稿。</p>
    <p>依据 <a href="https://ora-omni.github.io/#rl">Ora 项目页</a> 的 Dr. GRPO、16 局、终局二值奖励、联合思考与动作、clip 0.2 与组内不除以标准差。页面的 BF16/FP8 对应评测。本次 RL 精度、并发度、调度与 KL 估计均为本 fork 选择。Miles 提供损失和 TIS，调度为本地实现。</p>
    <p>一台 H20 服务器，ABC 摆盘场景 0，一只盘子。每块 5 个动作，首轮强制思考，动作与路由温度 0.25，文本 0.65。策略主动结束时按真实块数结算，强制 token 与环境输入不计入损失。两步在线验证不支持学习曲线或稳态扩展效率结论。历史四局同步记录单独保留，未混入本页任何计时。</p>""",
        )
    )
    out.append("""<footer>Ora Sim RL · 独立单文件报告　/　墙钟按单调时钟对齐，百分位使用线性插值。</footer></main>
    <script>for(const b of document.querySelectorAll('.bar'))for(const e of ['focus','mouseenter','click'])b.addEventListener(e,()=>{document.getElementById('hint').textContent=b.title})</script></body></html>""")
    return "\n".join(line.rstrip() for line in "\n".join(out).splitlines()) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--data", type=Path, default=DOC / "ora-online-rl.json")
    parser.add_argument("--report", type=Path, default=DOC / "ora-online-rl.html")
    parser.add_argument("--ablation", type=Path, default=ROOT / "docs" / "ora-logprob-ablation.json")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.trace:
        data = collect(args.trace, args.ablation)
        if args.baseline:
            prior = read(args.baseline)
            assert not prior.get("fleet") and data["fleet"] and prior["verified"]
            data["baseline"] = dict(
                implementation=prior["implementation"],
                clock=prior["clock"],
                groups=[{k: g[k] for k in ("name", "wall", "status", "chunks")} for g in prior["groups"]],
                attempts=[{k: a[k] for k in ("name", "wall", "accepted")} for a in prior["attempts"]],
            )
        args.data.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
    args.report.write_text(render(read(args.data)))


if __name__ == "__main__":
    main()
