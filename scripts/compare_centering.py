# ruff: noqa: E501
"""Validate the centered run and compare it with the pinned pre-bypass trace."""

import argparse
import json
from html import escape
from math import ceil, isclose
from pathlib import Path
from statistics import mean

if __package__:
    from . import summarize_online_rl as s
else:
    import summarize_online_rl as s


PREFIX = s.DOC / "ora-score-centering"
BASE = s.DOC / "ora-online-rl.json"
OLD_IMPL = "9987c0102b341321651707f01d2eaf88a67978e1"
OLD_REPORT = "fed0eed7795c7e10a230c8a2475c935fa42e417c"


def validate_tokens(directory, group, old_dir=None):
    """Offline check on CPU. Never publish raw tokens, RGB, or trajectories."""
    import torch

    cfg = s.read(directory / "config.json")
    assert cfg["score_centering"] and cfg["temperature"] == 0.25 and cfg["text_temperature"] == 0.65
    assert (cfg["scene"], cfg["objects"]) == (0, 1)
    if old_dir:
        prior = s.read(old_dir / "config.json")
        assert s.read(directory / "group.json")["initial"] == s.read(old_dir / "group.json")["initial"]
        assert s.read(directory / "protocol.json") == s.read(old_dir / "protocol.json")
        assert all(
            cfg[k] == prior[k]
            for k in ("scene", "objects", "temperature", "text_temperature", "seed", "chunks", "group_size")
        )
    masked = generated = hits = decisions = same = 0
    peak = 0.0
    for ep in group["episodes"]:
        filename = f"{ep['seed']}.pt"
        trace = torch.load(directory / filename, map_location="cpu", weights_only=True)
        if old_dir:
            before = torch.load(old_dir / filename, map_location="cpu", weights_only=True)
            assert trace["initial"] == before["initial"] and trace["seed"] == before["seed"]
            same += int([t["generated"] for t in before["turns"]] == [t["generated"] for t in trace["turns"]])
            del before
        for i, t in enumerate(trace["turns"]):
            ids = torch.tensor(t["generated"])
            n = len(ids)
            begin = int(t["forced"])
            assert begin == int(i == 0)
            end = n - {"text": 2, "action": 3, "done": 0}[t["kind"]]
            heads = t["head"]
            assert heads["ids"].shape == heads["logp"].shape == (n, 32)
            generated += n
            masked += n - (end - begin)
            decisions += end - begin
            sl = slice(begin, end)
            assert heads["width"][sl].eq(32).all()
            match = heads["ids"][sl] == ids[sl, None]
            q = heads["logp"][sl]
            sampled = torch.tensor(t["logp"])[sl, None]
            assert torch.isfinite(q).all() and (q.exp().sum(1) <= 1.0001).all()
            assert not (q[:, 1:] > q[:, :-1]).any()
            hits += int(match.sum())
            if match.any():
                peak = max(peak, float((q - sampled)[match].abs().max()))
            assert ((sampled.flatten() <= q[:, -1] + 1e-4) | match.any(1)).all()
    assert peak < 1e-4 and generated == group["raw_tokens"] == masked + decisions
    return dict(
        decisions=decisions,
        masked=masked,
        hits=hits,
        outside=decisions - hits,
        max_error=peak,
        exact_sequences=same if old_dir else None,
        compared_to_prior=bool(old_dir),
    )


def collect(path, old, raw_prior):
    d = s.collect(path, s.ROOT / "docs" / "ora-logprob-ablation.json")
    assert old["implementation"] == OLD_IMPL and old["env"] == d["env"]
    assert d["weights"][0] == old["weights"][0]
    d["baseline_report"] = OLD_REPORT
    d["objective"] = "bypass-reinforce-top32-tis2"
    d["kl_gate"] = False
    if raw_prior:
        assert s.read(raw_prior / "process.json")["implementation"] == OLD_IMPL
    for group in d["groups"]:
        folder = path / "run" / group["name"]
        prior = None
        if raw_prior and group["name"] in ("A", "B", "verify"):
            prior = raw_prior / "run" / group["name"]
        audit = validate_tokens(folder, group, prior)
        group["checks"]["topk"].update(audit)
        job = next((a for a in d["attempts"] if a["name"] == group["name"]), None)
        if job:
            assert sum(v["current_vs_sampler"]["n"] for v in job["scores"].values()) == audit["decisions"]
    return d


def candidates(d):
    return [g for g in d["groups"] if g["status"] != "probe"]


def accepted(d):
    return [a for a in d["attempts"] if a["accepted"]]


def accounting(d):
    a, b = d["attempts"][:2]
    g = next(x for x in d["groups"] if x["name"] == b["name"])
    intersection = s.overlap([s.span(g)], [s.span(a)])
    assert isclose(d["clock"]["overlap"], intersection)
    assert b["sent"] >= max(g["end"], a["end"])
    used = [x for x in candidates(d) if any(v["name"] == x["name"] for v in accepted(d))]
    roll = sum(x["wall"] for x in candidates(d))
    chunks = sum(x["chunks"] for x in candidates(d))
    valid = sum(x["chunks"] for x in used)
    wall = d["clock"]["wall"]
    return dict(
        wall=wall,
        initial=d["groups"][0]["start"],
        roll=roll,
        rate=chunks / roll,
        valid=valid,
        effective=valid / wall,
        rollout_b=g["wall"],
        overlap=intersection,
        covered=intersection / g["wall"],
        covered_actor=intersection / a["wall"],
        queued=b["sent"] - g["end"],
        actor_tail=max(0, a["end"] - g["end"]),
        rollout_tail=max(0, g["end"] - a["end"]),
        first=a["wall"],
        second=accepted(d)[-1]["wall"],
        rejection=sum(j["wall"] for j in d["attempts"] if not j["accepted"]),
        replacement=sum(x["wall"] for x in candidates(d) if x["name"].startswith("C")),
        probe=sum(x["wall"] for x in d["groups"] if x["status"] == "probe"),
        training=d["clock"]["actor"],
        compute=d["clock"]["api_compute"],
        success=sum(x["success"] for x in candidates(d)),
        n=sum(x["n"] for x in candidates(d)),
        end2=accepted(d)[-1]["end"],
        exit=wall - d["groups"][-1]["end"],
    )


COLORS = dict(
    boot="#72868a",
    sample="#047860",
    actor="#315bb0",
    reject="#bb4e2f",
    probe="#0b8497",
    sync="#a46a0b",
    overlap="#7444ae",
    wait="#8d5070",
)
LABELS = ["原版 · PPO 与 KL 门限", "本次 · REINFORCE 与 score centering"]


def svg_chart(old, new):
    """One linear time axis. Do not stretch tiny events to a minimum width."""
    xmax = ceil(max(d["clock"]["wall"] for d in (old, new)) / 100) * 100
    scale = 1080 / xmax

    def x(t):
        return 161 + t * scale

    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 735" width="1280" height="735" role="img" aria-label="H20 四加四两版训练、采样与同步实测时间线">',
        '<style>.chron text{font-family:system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}.chron g[tabindex]:focus rect,.chron g[tabindex]:hover rect{stroke:#092633;stroke-width:2}</style>',
        '<g class="chron"><rect width="1280" height="735" rx="14" fill="white"/>',
    ]

    def txt(u, v, label, size=14, color="#183940", bold=500, align="start"):
        p.append(
            f'<text x="{u:.2f}" y="{v}" text-anchor="{align}" fill="{color}" font-size="{size}" font-weight="{bold}">{escape(label)}</text>'
        )

    def rect(u, v, w, h, color, r=3):
        p.append(f'<rect x="{u:.3f}" y="{v}" width="{w:.3f}" height="{h}" rx="{r}" fill="{color}"/>')

    txt(24, 35, "Ora  /  H20 × 8     两次在线更新的实测时间线", 23, bold=700)
    txt(1240, 35, "ABC 摆盘    ·    16 路    ·    相对秒数", 15, align="end")
    for i, (name, label) in enumerate(
        zip(
            COLORS,
            ("启动与退出", "采样", "有效更新", "拒绝处理", "探针与回采", "权重交接", "训推重叠", "B 组等待"),
            strict=True,
        )
    ):
        rect(25 + i * 153, 57, 16, 12, COLORS[name])
        txt(48 + i * 153, 69, label, 14)
    for t in range(0, xmax + 1, 100):
        txt(x(t), 103, str(t), 13, "#4d6b76", align="middle")
    for i, d in enumerate((old, new)):
        base = 118 + i * 282
        wall = d["clock"]["wall"]
        m = accounting(d)
        rect(14, base, 1250, 264, "#f5f8f8" if not i else "#eff6f5", 8)
        txt(26, base + 29, LABELS[i], 17, bold=700)
        txt(
            1241,
            base + 29,
            f"总墙钟 {wall:.2f} s   ·   第一次 {m['first']:.2f} s   ·   第二次 {m['second']:.2f} s",
            16,
            bold=650,
            align="end",
        )
        for lane, name in enumerate(("采样与验证", "训练", "导出与下发", "A 更新 ∩ B 采样", "B 采完待提交")):
            y = base + 46 + lane * 36
            rect(x(0), y, 1080, 24, "#e2ebec", 3)
            txt(26, y + 17, name, 13)
        for t in range(0, xmax + 1, 100):
            rect(x(t), base + 43, 1, 177, "#d2dfdf", 0)

        def bar(row, start, end, color, label, short=""):
            assert 0 <= start <= end <= wall
            if end == start:
                return
            width = (end - start) * scale
            title = f"{label}　{start:.3f} → {end:.3f} s　耗时 {end - start:.3f} s"
            p.append(f'<g tabindex="0" aria-label="{title}"><title>{title}</title>')
            y = base + 46 + row * 36
            rect(x(start), y, width, 24, COLORS[color], min(width / 4, 3))
            if short and width > max(16, len(short) * 11):
                txt(x((start + end) / 2), y + 17, short, 13, "white", 650, "middle")
            p.append("</g>")

        e = d["engines"][0]
        bar(0, e["start"], e["connected"], "boot", "引擎启动与环境连接", "启动")
        bar(0, e["stop"], e["end"], "boot", "关闭服务")
        bar(1, d["clock"]["actor_start"], max(r["ready"] for r in d["actor_init"]), "boot", "Actor 初始化", "启动")
        warm = d["fleet"]["warm"]
        bar(0, min(r["start"] for r in warm), max(r["end"] for r in warm), "boot", "预热")
        for g in d["groups"]:
            probe = g["status"] == "probe"
            label = f"{g['name']} · v{g['version']}"
            bar(0, *s.span(g), "probe" if probe else "sample", label, "" if probe else g["name"])
        for job in d["attempts"]:
            name = job["name"] + (" 更新" if job["accepted"] else " 拒绝")
            bar(1, *s.span(job), "actor" if job["accepted"] else "reject", name, name)
            for ev in job["ranks"][0]["events"]:
                if ev["name"] == "publish":
                    bar(2, *s.span(ev), "sync", f"导出 v{job['actor'] + 1}")
        for pub in d["fleet"]["publications"]:
            bar(2, *s.span(pub), "sync", f"全部副本确认 v{pub['version']}")
            bar(0, *s.span(pub["probe"]), "probe", f"固定前缀 v{pub['version']}")
        a, b = d["attempts"][:2]
        g = next(g for g in d["groups"] if g["name"] == b["name"])
        bar(
            3,
            max(a["start"], g["start"]),
            min(a["end"], g["end"]),
            "overlap",
            "A 更新与 B 采样",
            f"{m['overlap']:.1f}s",
        )
        bar(4, g["end"], b["sent"], "wait", "B 组排队", f"{m['queued']:.1f}s")
        p.append(
            f'<path d="M{x(wall):.2f} {base + 41}v182" stroke="#15343e" stroke-width="1.6" stroke-dasharray="3,3"/>'
        )
        txt(
            161,
            base + 244,
            f"交集占 B 采样 {m['covered']:.1%}    ·    占 A 更新 {m['covered_actor']:.1%}    ·    前后向与调度交集 {m['compute']:.2f} s    ·    B 等待 {m['queued']:.2f} s",
            14,
        )
    txt(
        24,
        709,
        "同一线性时间轴，虚线是进程退出。导出属于训练窗口，交集与等待已在总墙钟内。悬停各色区间查看时间。",
        14,
        "#47636c",
    )
    return "".join(p) + "</g></svg>"


def mean_phase(a, *keys):
    return mean(sum(r["totals"].get(k, 0) for k in keys) for r in a["ranks"])


def phase_table(old, new):
    batches = old["attempts"] + new["attempts"]
    rows = []
    phases = [
        ("参考策略加载", "reference_load"),
        ("参考数据读取", "reference_data"),
        ("参考策略前向", "reference_forward"),
        ("训练数据读取", "load"),
        ("旧策略打分或取缓存", "old_forward"),
        ("当前策略前向", "forward"),
        ("TIS 与 score centering", "centering"),
        ("损失与诊断", "loss"),
        ("KL 判定与跨卡等待", "gate"),
        ("反向含重算", "backward"),
        ("等待梯度", "wait_gradients"),
        ("梯度规约", "reduce_scatter"),
        ("梯度 D2H", "grad_d2h"),
        ("主机累积", "accumulate_cpu"),
        ("分数保存", "save_scores"),
        ("Adam 状态核查", "state_check"),
        ("梯度 H2D", "grad_h2d"),
        ("梯度范数", "norm"),
        ("Adam", "adam"),
        ("转换与比对", "cast_and_check"),
        ("分片拼接", "all_gather"),
        ("更新核查与指纹", "update_check", "fingerprint"),
        ("拒绝复核", "reject"),
        ("导出或等导出", "publish", "wait_publish"),
    ]
    rows.append(("处理墙钟", *[s.num(a["wall"]) for a in batches]))
    for title, *keys in phases:
        row = [title]
        for a in batches:
            ran = any(any(k in r["totals"] for k in keys) for r in a["ranks"])
            row.append(s.num(mean_phase(a, *keys), 3) if ran else "—")
        rows.append(row)
    oldscore = sum(mean_phase(a, "old_forward", "reference_forward") for a in old["attempts"])
    gate = sum(mean_phase(a, "gate") for a in old["attempts"])
    loading = sum(mean_phase(a, "reference_load", "reference_data") for a in old["attempts"])
    current = sum(mean_phase(a, "forward") for a in old["attempts"] if not a["accepted"])
    return (
        f"""<p>原版三次训练侧处理累计，平均每卡花 <b>{oldscore:.2f} s</b> 打旧策略分数，另花 {loading:.2f} s 加载参考策略与数据。KL 判定阶段共 {gate:.2f} s，包含不同 rank 进度不一导致的等待。本次这些阶段均未执行。</p>
    <p>原版 B 还用了 {current:.2f} s 做当前策略前向。本次直接用 B 前向算损失并反传，没有独立的 B 全组复查，也没有 C 更新。原版被拒处理整段已包括上述部分成本，不能再加一遍。这些旧阶段的计时不等于端到端净节省。</p>"""
        + s.table(
            ["阶段 / 秒", *["原 " + a["name"] for a in old["attempts"]], *["新 " + a["name"] for a in new["attempts"]]],
            rows,
        )
        + """
    <p class="dim">首行从最早 rank 开始到最晚 rank 结束。其余行为每卡累计时间的四卡均值，破折号表示未执行。A 与第二次有效更新均有四个微批。原版 TIS 计入损失，新版另列加权和头部校正。梯度跨卡同步、等待、显存换入换出与执行有耦合。</p>"""
    )


def comparison(old, new):
    left, right = map(accounting, (old, new))
    wall_delta = left["wall"] - right["wall"]
    rows = []
    for label, key in (
        ("启动至首组", "initial"),
        ("候选组采样合计", "roll"),
        ("每秒采样块数", "rate"),
        ("A 训练侧处理", "first"),
        ("B 组采样", "rollout_b"),
        ("A 训练与 B 采样交集", "overlap"),
        ("前后向与调度调用交集", "compute"),
        ("B 采完后 A 剩余", "actor_tail"),
        ("A 完成后 B 剩余", "rollout_tail"),
        ("B 采完至提交", "queued"),
        ("拒绝处理", "rejection"),
        ("补采 C", "replacement"),
        ("第二次有效更新", "second"),
        ("训练侧全部处理", "training"),
        ("启动到二次更新结束", "end2"),
        ("短局回采", "probe"),
        ("末次回采后收尾", "exit"),
        ("完整进程墙钟", "wall"),
        ("有效数据块 / 进程秒", "effective"),
    ):
        a, b = left[key], right[key]
        rows.append((label, s.num(a), s.num(b), f"{b - a:+.2f}"))
    html = s.table(["指标 · 时间为秒", "原版", "本次", "本次 − 原版"], rows)
    html += f"""<p>原版和本次分别有 {left["valid"]:,}、{right["valid"]:,} 个动作块进入更新。整轮耗时差 {wall_delta:.2f} s，用时比 {right["wall"] / left["wall"]:.1%}。按首组开始至第二次有效更新完成计算，原版 {left["end2"] - left["initial"]:.2f} s，本次 {right["end2"] - right["initial"]:.2f} s。此窗口排除进程冷启动和最后的 v2 下发、回采、退出。</p>
    <p>采样吞吐分母是所有候选组的墙钟，包括原版 B 和 C，不含探针。端到端有效吞吐仅把进入训练的块作分子，分母含冷启动和全部验证。训练侧处理包含导出。B 在 A 完成后才能提交，排队时间与 A 会重叠。前后向与调度交集按主机区间并集相交计算，未测 GPU 内核级交集。</p>"""
    return html


def batches(old, new):
    rows = []
    for label, d in (("原", old), ("新", new)):
        for g in d["groups"]:
            chk = g["checks"]
            role = (
                "短回采"
                if g["status"] == "probe"
                else "同奖"
                if g["status"] == "uniform"
                else "更新"
                if any(a["name"] == g["name"] for a in accepted(d))
                else "拒绝"
            )
            rows.append(
                (
                    label + " " + g["name"],
                    "v" + str(g["version"]),
                    role,
                    f"{g['success']}/{g['n']}",
                    g["chunks"],
                    s.num(g["wall"]),
                    s.num(g["group_rate"]),
                    f"{chk['in_flight']} / {chk['max_batch']}",
                    s.num(g["tail"]["mean"]),
                    g["pure"],
                    s.num(g["generate_union"]),
                    s.num(g["physics"]),
                    s.num(g["sim_generate"]),
                )
            )
    body = s.table(
        [
            "组",
            "策略",
            "用途",
            "成功",
            "块",
            "秒",
            "块/s",
            "在途 / batch 峰值",
            "等同组 s",
            "纯思考 token",
            "推理 s",
            "仿真 s",
            "交集 s",
        ],
        rows,
    )
    body += '<p class="dim">各列的时间并集独立计算。推理从发出请求到结果返回，仿真只取环境 step。等待为先完成的每局到本组最后一局完成写入的平均时间。batch 为每个 SGLang 调度器实际收到的请求数，四个副本各服务四局。</p>'
    for d, label in ((old, "原版"), (new, "本次")):
        m = accounting(d)
        gs = candidates(d)
        lens = [e["chunks"] for g in gs for e in g["episodes"]]
        body += f"<p>{label}候选组终奖成功 {m['success']}/{m['n']}，长度 {min(lens)}–{max(lens)} 块。全同奖 {sum(g['status'] == 'uniform' for g in gs)} 组。</p>"
    body += "<p>首组和 B 组使用相同策略种子范围 1200–1215、1216–1231。原版 v1 补采 C，本次 B 直接更新后走既有的 v1 短回采分支，使用 1232–1235。两版 v2 回采均为 1248–1251。真实轨迹可因并发时序和数值路径改变。</p>"
    if all(g["checks"]["topk"]["compared_to_prior"] for g in candidates(new)):
        body += (
            "<p>已回查原始初态、协议、温度和种子。按每次调用的全部生成 ID 逐局比较，"
            + "，".join(
                f"{g['name']} 有 {g['checks']['topk']['exact_sequences']}/16 局与原版完全相同" for g in candidates(new)
            )
            + "。同种子不保证轨迹相同。</p>"
        )
    return body


def overhead(d):
    rows = []
    for g in d["groups"]:
        k = g["checks"]["topk"]
        rows.append(
            (
                g["name"],
                k["committed"],
                k["expanded"],
                k["decisions"],
                k["masked"],
                k["outside"],
                s.num(k["scheduler_seconds"], 4),
                s.num(k["client_seconds"], 4),
                f"{g['checks']['max_error']:.3g}",
                f"{k['max_error']:.3g}",
            )
        )
    body = s.table(
        [
            "组",
            "生成位置",
            "计算行",
            "参与决策",
            "掩码排除",
            "样本在头外",
            "服务端累计 s",
            "客户端累计 s",
            "调度复核最大差",
            "头内样本最大差",
        ],
        rows,
    )
    selected = [g["checks"]["topk"] for g in candidates(d)]
    top = sum(g["scheduler_seconds"] for g in selected)
    client = sum(g["client_seconds"] for g in selected)
    cent = sum(mean_phase(a, "centering") for a in d["attempts"])
    return (
        body
        + f"""<p>候选组中，四个调度器的头部计算累计 {top:.3f} s，各客户端提取和核验累计 {client:.3f} s。两次更新平均每卡用 {cent:.3f} s 计算 TIS、头部与尾部修正。这些数来自不同资源，彼此和主流程有重叠。</p>
    <p>服务端用 CUDA Event 计时，覆盖原生头部提取函数，以及首位置额外的 FP32 log_softmax。投机验证先对展开行取头部，引擎只返回已提交行。客户端在收到结果后按主机时钟记录解析和检查。调度复核比较目标 logits 与选中及候选分数，头内样本复核比较两处返回值。</p>
    <p class="dim">排队、跨进程传输、额外校验与日志、轨迹读写及 Actor 同一次投影中的 gather 没有完全拆出。校正阶段包含原版已有的 IS 工作，反向重算也含 gather。没有按相同输入只切换 top-k 回传的独立运行，不能把两次采样墙钟之差解释为 top-k 增量。</p>"""
    )


def probabilities(old, new):
    rejected = next(a for a in old["attempts"] if not a["accepted"])
    before = [u for r in rejected["ranks"] for u in r["samples"]]
    count = sum(u["drift"]["all"]["sampled_kl"] >= 0.01 for u in before)
    rows = []
    by_kind = []
    traces = []
    for a in new["attempts"]:
        samples = [u for r in a["ranks"] for u in r["samples"]]
        diag = a["current_vs_sampler_k3"]
        rows.append(
            (
                a["name"],
                f"v{a['version']} → v{a['actor']}",
                s.num(diag["mean"], 5),
                s.num(diag["maximum"], 5),
                s.num(a["min_ess"], 4),
                f"{mean(u['tis_clip'] for u in samples):.2%}",
                *[s.num(mean(u[k] for u in samples), 6) for k in ("q_mass", "p_mass", "alpha", "sc_correction")],
            )
        )
        for key, tag in (("thinking", "思考"), ("first", "动作首码"), ("other", "动作后四码"), ("done", "完成符")):
            if key not in a["scores"]:
                continue
            v = a["scores"][key]["current_vs_sampler"]
            by_kind.append(
                (a["name"], tag, v["n"], *[s.num(v[k], 5) for k in ("mae", "p95", "maximum", "mean_ratio", "mean_k3")])
            )
        for u in sorted(samples, key=lambda u: u["seed"]):
            traces.append(
                (
                    a["name"],
                    u["seed"],
                    u["reward"],
                    u["advantage"],
                    u["tokens"],
                    u["behavior"]["all"]["tokens"],
                    s.num(u["behavior"]["all"]["sampled_kl"], 6),
                    s.num(u["tis_ess_frac"], 4),
                    f"{u['tis_clip']:.2%}",
                )
            )
    return (
        f"""<p>原版固定 Actor 后端比较 v1 与 v0，B 中 {count}/16 局越过门限，最大 {rejected["kl"]["maximum"]:.5f}。本次只有一次当前策略前向，逐局顺带计算 K3 = mean(exp(δ) − 1 − δ)，δ = log p(当前 Actor) − log q(行为 sampler)。A 为同版后端偏差，B 同时含版本变化和后端偏差。两者均不参与拒绝。无法判定本次 B 在原门限下会被拒几局。</p>"""
        + s.table(
            [
                "组",
                "采样 → 消费",
                "K3 组均值",
                "K3 逐局最大",
                "最小 ESS 比例",
                "TIS 截断",
                "q 头部质量",
                "p 头部质量",
                "α 均值",
                "校正均值",
            ],
            rows,
        )
        + """
    <p>数值验证覆盖尾部重标定、样本在头外、完整支持集、梯度与掩码。在三组 1,024 行合成 logits 上，按补丁公式独立计算的校正项和梯度与本实现的最大绝对差均为 0。这只能核验数学实现。</p>
    <p>先对每个位置按合法全集计算 logp，再取 sampler 的头部 H 和实际 token y。思考温度 0.65，路由与动作温度 0.25。首轮强制路由和协议后缀不参与训练。头部由采样器给出，取 32 项并没有把采样限制在这 32 项内。</p>
    <p>定义 w(r) = min(2,r)，ρ = (1 − Σ_H q)/(1 − Σ_H p)，两端尾质量各以 10⁻⁶ 为下限，α = ρ w(1/ρ)。只让 log p 求导。以 A 表示组内中心化的终局优势，sg 表示停止梯度。</p>
    <div class="note"><code>A [−sg(w(p_y/q_y)) log p_y + Σ_H sg(q_i w(p_i/q_i) − α p_i) log p_i]</code></div>
    <p>沿用 16 × 96 × 514 固定预算归一化。PEAR 默认不加 IS，本次按 Fast-RUA 补丁的 token 级截断 IS 规则实现，Miles 对采样项加权。尾部近似假定两分布在头部之外成比例。校正项之外不再乘一次 IS。TIS、头部质量与校正按局均值汇总，校正值的大小不能直接代表梯度大小。</p>"""
        + s.table(["组", "决策", "n", "|Δ logp| 均值", "P95", "最大", "平均 p/q", "K3 按 token"], by_kind)
        + s.detail(
            "展开 32 局的 K3、奖励和截断",
            s.table(["组", "种子", "奖励", "优势", "回放长度", "决策数", "K3", "ESS 比例", "TIS 截断"], traces),
        )
    )


def residency(new):
    first, second = accepted(new)
    rows = []
    for a, b in zip(first["ranks"], second["ranks"], strict=True):
        assert b["before"] == a["after"] and b["reused"] and b["after"]["step"] == 2
        rows.append(
            (
                b["rank"],
                a["after"]["sample"][:12],
                b["before"]["sample"][:12],
                b["after"]["sample"][:12],
                "1 → 2",
                s.num(b["after"]["bytes"] / 2**30),
                b["parameters"],
            )
        )
    body = s.table(["rank", "A 后", "B 前", "B 后", "Adam step", "每卡状态 GiB", "参与求导参数"], rows)
    body += "<p>每卡四局累积，四卡规约后按全组更新。主权重、两阶矩和步号常驻 GPU 的 FP32 分片。逐张量验证地址和步号，表内摘要仅采样部分元素。显存含梯度重算和激活卸载。</p>"
    changes = []
    for a in accepted(new):
        for k, v in a["ranks"][0]["update"].items():
            changes.append((a["name"], k, f"{v['count']:,}", f"{v['grad_norm']:.6g}", f"{v['changed']:,}"))
    body += s.detail("展开梯度与实际更新", s.table(["组", "模块", "参数", "梯度范数", "变化的参数元素"], changes))
    body += s.memory_table(new)
    body += s.table(
        ["卡", "峰值 GiB", "末次采样 MiB", "最大采样间隔 s"],
        [
            (
                ("推理 " if i < 4 else "训练 ") + str(i % 4),
                s.num(u["peak_mib"] / 1024),
                u["last_mib"],
                s.num(u["gap"], 3),
            )
            for i, u in enumerate(new["devices"])
        ],
    )
    warnings = sum(bool(v) for v in new["fleet"]["semaphore_warnings"])
    if warnings:
        body += f'<p class="dim">退出时 {warnings} 个推理副本报告 Python 信号量清理警告，未单独检查系统信号量。整卡读数来自 nvidia-smi，目标采样间隔 200 ms。</p>'
    return body


def render(old, new, chart):
    metrics = [accounting(x) for x in (old, new)]
    base, now = metrics
    assert OLD_IMPL == old["implementation"] and new["baseline_report"] == OLD_REPORT
    assert new["verified"] and new["objective"] == "bypass-reinforce-top32-tis2" and not new["kl_gate"]
    assert len(new["attempts"]) == 2 and [j["actor"] - j["version"] for j in new["attempts"]] == [0, 1]
    rel = 1 - now["wall"] / base["wall"]
    change = ("缩短" if rel >= 0 else "增加") + f"{abs(rel):.1%}"
    saved = base["wall"] - now["wall"]

    def card(k, v, caption):
        return f"<div><span>{k}</span><strong>{v}</strong><small>{caption}</small></div>"

    cards = card("完整墙钟", s.sec(now["wall"]), f"原版 {base['wall']:.2f} s · {change}")
    cards += card("端到端有效吞吐", f"{now['effective']:.2f} 块/s", f"原版 {base['effective']:.2f} 块/s")
    cards += card(
        "A 更新与 B 采样交集", s.sec(now["overlap"]), f"覆盖 B {now['covered']:.1%} · 占 A {now['covered_actor']:.1%}"
    )
    cards += card("B 采完后等待", s.sec(now["queued"]), f"原版 {base['queued']:.2f} s")

    def section(tag, title, content):
        return f'<section id="{tag}"><h2>{title}</h2>{content}</section>'

    headers = [
        ("timeline", "总览"),
        ("timing", "墙钟"),
        ("actor", "训练"),
        ("rollout", "采样"),
        ("score", "概率"),
        ("weights", "热更新"),
        ("memory", "显存"),
        ("detail", "分层计时"),
        ("limits", "边界"),
    ]
    nav = "".join(f'<a href="#{k}">{v}</a>' for k, v in headers)
    style = (
        s.STYLE
        + """
    #plot{overflow:auto;margin:14px -5px}#plot svg{display:block;width:100%;height:auto;min-width:925px}
    .scroll{border-radius:7px}header{padding-bottom:14px}td:first-child{text-align:left}
    details{padding:.3em 0}details[open]>summary{border-bottom:1px solid #d6e0dd}
    @media print{#plot svg{min-width:0}.scroll{overflow:visible}h2,h3{break-after:avoid}}
    """
    )
    out = [
        f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Ora · H20 4+4 异步训练对照</title><style>{style}</style></head>
    <body><main><header><div class="tag">ORA SIM RL　 /　 H20 × 8　 /　 ABC MUJOCO</div>
    <h1>直接训练 B 组后，整轮墙钟{change}</h1>
    <p>四个 SGLang 副本各跑四个环境，另四张卡训练完整语言策略。对照原版 PPO 和本次带 top-32 score centering 的 REINFORCE。每次运行只做两次有效更新，未验证收敛。</p>
    <div class="cards">{cards}</div></header></main><nav><div>{nav}</div></nav><main>"""
    ]
    head = f"""<p><b>本次直接使用异步采得的 B 组。</b>原版在 v1 消费 v0 的 B 时拒收，处理耗时 {base["rejection"]:.2f} s，另用 {base["replacement"]:.2f} s 补采 C。本次 A、B 分别更新一次，未做单独参考前向或 KL 拒绝。第二次更新从原版 C 的 {base["second"]:.2f} s 变为 B 的 {now["second"]:.2f} s。</p>
    <p><b>B 采完时 A 还需 {now["actor_tail"]:.2f} s。</b>A 更新用时 {now["first"]:.2f} s，B 采样用时 {now["rollout_b"]:.2f} s。有效更新合计占本次进程墙钟 {(now["first"] + now["second"]) / now["wall"]:.1%}。要进一步降低单步时间，可先看反向重算、长轨迹引起的跨卡等待和权重导出。</p>
    <div id="plot">{chart}</div><p id="hint" aria-live="polite">悬停、轻触或用 Tab 查看区间的起点、终点及持续时间。窄屏可横向滚动。</p>
    <div class="note warn">整轮原版减本次为 {saved:.2f} s。两版同时改变了损失、旧策略重算、门限、头部传输和回采分支，实际轨迹也不同。无法把总差值单独归因给关闭 KL 或 score centering。动作 logprob 偏差未解决。</div>"""
    out.append(section("timeline", "01　真实重叠与等待", head))
    out.append(
        section(
            "timing",
            "02　按相同边界比较墙钟",
            comparison(old, new) + s.detail("展开本次互斥区间", s.critical_path(new)),
        )
    )
    out.append(section("actor", "03　训练拆分与省去的工作", phase_table(old, new)))
    body = batches(old, new) + "<h3>新增的 top-32 工作</h3>" + overhead(new)
    body += "<h3>本次各组的请求与仿真</h3><p>首块含首次思考。稳态排除首块，按生成请求和观测准备至动作解码分别计时。纯思考数量去除路由、停止与强制后缀。下表按思考请求的区间并集给出并发吞吐。</p>"
    body += s.table(
        ["组", "思考请求", "纯思考 token", "并集 s", "并集 token/s", "累计请求 s", "整组 token/s"],
        [
            (
                g["name"],
                g["calls"]["text"]["n"],
                g["pure"],
                s.num(g["text_union"]),
                s.num(g["pure"] / g["text_union"]),
                s.num(g["calls"]["text"]["total"]),
                s.num(g["pure"] / g["wall"]),
            )
            for g in new["groups"]
        ],
    )
    body += s.vision_table(new["groups"]) + "".join(s.sampling_tables(g) for g in new["groups"])
    out.append(section("rollout", "04　并发采样与候选词表开销", body))
    out.append(section("score", "05　校正公式与逐局诊断", probabilities(old, new)))
    pubs = []
    for lab, data in (("原", old), ("新", new)):
        for p in data["fleet"]["publications"][1:]:
            t = p["transfer"]
            pubs.append(
                (
                    lab + f" v{p['version']}",
                    s.num(t["end"] - t["start"]),
                    s.num(p["start"] - t["end"]),
                    s.num(p["block"]),
                    s.num(p["overlap"]),
                    s.num(p["probe"]["end"] - p["probe"]["start"]),
                    s.num(p["probe"]["end"] - t["start"]),
                )
            )
    out.append(
        section(
            "weights",
            "06　从导出到常驻副本回采",
            s.table(["版本", "导出 s", "待下发 s", "发布阻塞 s", "与训练交集 s", "探针 s", "全跨度 s"], pubs)
            + "<p>本次第二次更新完成后还要等 v1 短回采结束，才能切换到 v2。这段等待在待下发列中。v1 发布允许与 B 的训练侧处理重叠。</p><h3>本次逐副本证据</h3>"
            + s.publication_table(new),
        )
    )
    out.append(section("memory", "07　连续 Adam、参数与显存", residency(new)))
    out.append(
        section(
            "detail",
            "08　本次全流程分层计时",
            "<p>依开始时刻排序，组内按模块展开。训练子项取 rank 0 累计并附四卡中的最大值。区间并集、等待和操作计时可能交叉，不可直接相加。</p>"
            + s.stage_table(new),
        )
    )
    env = new["env"]
    info = f"""<p>本次实现 <code>{new["implementation"]}</code>，原版报告 <code>{OLD_REPORT}</code>，原版运行实现 <code>{OLD_IMPL}</code>。SGLang {escape(env["sglang"])}，PyTorch {escape(env["torch"])}，CUDA {env["cuda"]}。使用 Ora 仓库 overlay，未引入上游 Native。H20 单节点，四张训练卡和四个单卡副本。</p>
    <p>同一公开 BF16 权重源。策略及 Actor 语言投影前向 FP8 W8A8，保留原有 BF16 和 FP32 参数，BF16 直通梯度。FA3、DFlash2、动作短路、视觉和 prefill/decode 图均保留。冻结视觉编码、动作编解码与草稿。ABC 单盘摆放、场景 0，每块五步，最多 80 块。终局二值奖励，思考与动作共同训练。</p>
    <p><a href="https://ora-omni.github.io/#rl">Ora 公开说明</a> 给出 Dr. GRPO 和门限等信息。精度与并发为工程选择，本次目标函数是独立对照。两版各测一次，首轮含加载与建图，计时还包括审计、同步与写盘。短回采只核实新版本生效。</p>
    <h3>保留原版的 730 个决策精度消融</h3>
    <p>下表来自独立的两局各 24 块强制回放，未计入时间线。思考 MAE 从 {new["ablation"]["summary"]["thinking"]["fp8"]["mae"]:.5f} 降至 {new["ablation"]["summary"]["thinking"]["bf16"]["mae"]:.5f}。动作残余仍大。投机分界、推理及训练内核存在差异，BF16 草稿由压缩版展开。尚未证明校正能消除误差或改善学习效果。</p>"""
    out.append(section("limits", "09　版本、配置与偏差边界", info + s.residual_table(new)))
    out.append("""<footer>Ora · H20 4+4　/　时间单位为秒，概率使用自然对数。原始序列和模型快照未包含在报告中。</footer></main>
    <script>for(const bar of document.querySelectorAll('.chron g[tabindex]'))for(const evt of ['mouseenter','focus','click'])bar.addEventListener(evt,()=>{document.querySelector('#hint').textContent=bar.getAttribute('aria-label')})</script></body></html>""")
    return "\n".join(line.rstrip() for line in "\n".join(out).splitlines()) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--prior-trace", type=Path)
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--prefix", type=Path, default=PREFIX)
    args = parser.parse_args()
    old = s.read(args.baseline)
    data = args.prefix.with_suffix(".json")
    if args.trace:
        d = collect(args.trace, old, args.prior_trace)
        data.write_text(json.dumps(d, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    new = s.read(data)
    chart = svg_chart(old, new)
    args.prefix.with_suffix(".svg").write_text(chart + "\n")
    args.prefix.with_suffix(".html").write_text(render(old, new, chart))


if __name__ == "__main__":
    main()
