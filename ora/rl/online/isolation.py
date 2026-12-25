"""Validate the simulator, session, cache and score evidence before publication."""

import json
import math
from collections import Counter


def check(episodes, path, version):
    owners = {}
    sessions = {}
    features = {}
    for ep in episodes:
        if ep["version"] != version or len(ep["executions"]) != ep["chunks"]:
            raise ValueError("Wrong policy version or simulator ACK count")
        session = ep["turns"][0]["rid"].split(":")[0]
        if session in sessions or not session.startswith(f"rl-{ep['seed']}-"):
            raise ValueError("Invalid session owner")
        sessions[session] = ep["seed"]
        resident = 0
        for i, t in enumerate(ep["turns"]):
            rid = t["rid"]
            if rid != f"{session}:{i}" or t["resident_before"] != resident:
                raise ValueError("Broken attention history")
            if t["kind"] == "action":
                if t["control"] is None:
                    raise ValueError("No action")
            else:
                resident += t["input"] + t["count"] - 1
            if t["resident_after"] != resident:
                raise ValueError("Invalid eviction boundary")
            if features.setdefault(t["feature"], t["image"]) != t["image"]:
                raise ValueError("A visual feature was reused across different frames")
            owners[rid] = session
    by_session = {}
    span = {}
    rows = []
    prefill = Counter()
    for row in map(json.loads, path.read_text().splitlines()):
        if not any(r in owners for r in row["rids"]):
            continue
        n = len(row["rids"])
        if len(set(row["kv"])) != n or len(set(row["gdn"])) != n or n != row["bs"]:
            raise ValueError("Aliased KV/GDN slots")
        if not math.isfinite(row.get("max_verify_error", float("inf"))) or row["max_verify_error"] >= 1e-4:
            raise ValueError("Missing or inconsistent behavior scores")
        rows.append(row)
        for rid, kv, gdn in zip(row["rids"], row["kv"], row["gdn"], strict=True):
            session = owners[rid]
            if row["extend"]:
                prefill[rid] += 1
            if by_session.setdefault(session, (kv, gdn)) != (kv, gdn):
                raise ValueError("Session changed KV/GDN slot")
            span.setdefault(session, [row["start"], row["end"]])[1] = row["end"]
    if set(prefill) != set(owners):
        raise ValueError("Missing prefill")
    for key, (lo, hi) in span.items():
        for other, (a, b) in span.items():
            if key != other and max(lo, a) < min(hi, b):
                if any(x == y for x, y in zip(by_session[key], by_session[other], strict=True)):
                    raise ValueError("Overlapping sessions reused storage")
    graphs = {}
    for name, select in (
        ("prefill", lambda r: r["extend"]),
        ("short", lambda r: r["short"]),
        ("long", lambda r: not r["short"] and not r["extend"]),
    ):
        batch = [r for r in rows if select(r)]
        graphs[name] = dict(
            calls=len(batch),
            graphs=sum(r["graph"] for r in batch),
            histogram=dict(Counter(r["bs"] for r in batch)),
            total=sum(r["bs"] for r in batch),
        )
    return dict(
        sessions=len(sessions),
        unique_slots=len(set(by_session.values())),
        features=len(features),
        requests=len(owners),
        max_error=max(r["max_verify_error"] for r in rows),
        graphs=graphs,
        max_batch=max(r["bs"] for r in rows),
        max_active=max(sum(x <= a < y for x, y in span.values()) for a, b in span.values()),
    )
