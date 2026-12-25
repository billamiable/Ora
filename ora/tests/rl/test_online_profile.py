"""CPU-only tests for timing aggregation and the published profile."""

import unittest
from math import isclose

from scripts.summarize_online_rl import DOC, duration, max_concurrency, overlap, read, render, span, stats


class TestOnlineProfile(unittest.TestCase):
    def test_concurrent_windows(self):
        clients = [(0, 3), (1, 4), (4, 5), (7, 8)]
        actor = [(2, 4), (3, 6), (7.5, 9)]
        self.assertEqual(duration(clients), 6)
        self.assertEqual(max_concurrency(clients), 2)
        self.assertEqual(max_concurrency([(1, 2), (2, 3), (3, 3)]), 1)
        self.assertEqual(overlap(clients, actor), 3.5)
        self.assertEqual(duration(actor + clients), duration(actor) + duration(clients) - overlap(actor, clients))
        self.assertAlmostEqual(stats([5, 1, 3])["p95"], 4.8)
        with self.assertRaises(ValueError):
            duration([(2, 1)])

    def test_report_matches_trace(self):
        data = read(DOC / "ora-online-rl.json")
        self.assertTrue(data["verified"])
        self.assertEqual(render(data), (DOC / "ora-online-rl.html").read_text())
        groups = data["groups"]
        jobs = data["attempts"]
        clock = data["clock"]
        self.assertAlmostEqual(overlap(list(map(span, groups)), list(map(span, jobs))), clock["overlap"])
        self.assertGreater(clock["overlap"], 0)
        self.assertTrue(0 < clock["api_compute"] <= clock["overlap"])
        total = duration(list(map(span, groups + jobs))) + clock["remainder"]
        self.assertTrue(isclose(total, clock["wall"]))
        self.assertEqual(len(data["devices"]), 8)
        self.assertEqual(groups[-1]["version"], 2)
        self.assertEqual(groups[-1]["status"], "probe")
        for job in jobs:
            group = next(g for g in groups if g["name"] == job["name"])
            self.assertEqual(group["n"], 16)
            self.assertEqual(group["version"], job["version"])
            self.assertGreaterEqual(job["start"], group["end"])
            self.assertEqual(job["scores"]["first"]["backend"]["n"], group["chunks"])
            self.assertEqual(job["scores"]["other"]["backend"]["n"], 4 * group["chunks"])
            self.assertEqual(job["accepted"], 0 <= job["kl"]["maximum"] < 0.01)
        first, second = [j for j in jobs if j["accepted"]]
        for a, b in zip(first["ranks"], second["ranks"], strict=True):
            self.assertEqual(a["after"], b["before"])
            self.assertEqual(b["after"]["step"], 2)
        initial, v1, v2 = data["fleet"]["publications"]
        self.assertEqual([initial["version"], v1["version"], v2["version"]], [0, 1, 2])
        for pub in (initial, v1, v2):
            self.assertEqual(len(pub["acks"]), 4)
            for old, new in zip(initial["acks"], pub["acks"], strict=True):
                self.assertEqual(new["initializations"], 1)
                self.assertEqual(new["scheduler_pid"], old["scheduler_pid"])
                self.assertEqual(new["engine_pid"], old["engine_pid"])
                self.assertEqual(new["version"], pub["version"])

    def test_centered_comparison(self):
        from xml.etree import ElementTree as ET

        from scripts import compare_centering as report

        old = read(report.BASE)
        new = read(report.PREFIX.with_suffix(".json"))
        self.assertEqual(old["weights"][0], new["weights"][0])
        self.assertFalse(new["kl_gate"])
        self.assertEqual(len(new["attempts"]), 2)
        self.assertEqual([a["name"] for a in new["attempts"]], ["A", "B"])
        self.assertEqual([a["version"] for a in new["attempts"]], [0, 0])
        self.assertEqual([a["actor"] for a in new["attempts"]], [0, 1])
        a, b = new["attempts"]
        for a_rank, b_rank in zip(a["ranks"], b["ranks"], strict=True):
            self.assertTrue(b_rank["reused"])
            self.assertEqual(a_rank["after"], b_rank["before"])
            self.assertEqual(b_rank["after"]["step"], 2)
        for j in new["attempts"]:
            self.assertTrue(j["accepted"])
            self.assertNotIn("kl", j)
            self.assertGreater(j["min_ess"], 0.5)
            for r in j["ranks"]:
                self.assertEqual(len(r["samples"]), 4)
                self.assertFalse(set(r["totals"]) & {"old_forward", "gate", "reference_forward", "reference_load"})
                self.assertGreater(r["totals"]["centering"], 0)
                self.assertGreater(r["totals"]["backward"], 0)
            group = next(g for g in new["groups"] if g["name"] == j["name"])
            base = next(g for g in old["groups"] if g["name"] == j["name"])
            self.assertEqual([ep["seed"] for ep in base["episodes"]], [ep["seed"] for ep in group["episodes"]])
            h = group["checks"]["topk"]
            self.assertEqual(h["committed"], h["masked"] + h["decisions"])
            self.assertEqual(h["hits"] + h["outside"], h["decisions"])
            self.assertEqual(h["k"], 32)
            self.assertLess(h["max_error"], 1e-4)
            self.assertEqual(h["decisions"], sum(v["current_vs_sampler"]["n"] for v in j["scores"].values()))
            self.assertEqual(group["checks"]["in_flight"], 16)
        self.assertEqual([g["version"] for g in new["groups"] if g["status"] == "probe"], [1, 2])
        self.assertEqual(
            [e["seed"] for e in new["groups"][-1]["episodes"]], [e["seed"] for e in old["groups"][-1]["episodes"]]
        )
        for d in (old, new):
            m = report.accounting(d)
            self.assertAlmostEqual(m["overlap"], d["clock"]["overlap"])
            self.assertTrue(0 < m["covered"] <= 1 and 0 < m["covered_actor"] <= 1)
            self.assertGreaterEqual(m["queued"], m["actor_tail"])
        svg = report.svg_chart(old, new)
        ET.fromstring(svg)
        self.assertEqual(svg + "\n", report.PREFIX.with_suffix(".svg").read_text())
        self.assertEqual(report.render(old, new, svg), report.PREFIX.with_suffix(".html").read_text())


if __name__ == "__main__":
    unittest.main()
