"""Ora FP8 simulator policy. Support fresh engines and versioned in-place publications."""

import argparse
import json
import os
import uuid
from pathlib import Path
from time import perf_counter

import torch

from ora.rl.rollout.sglang_serving import SglangServingCfg, validate_serving_runtime
from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg
from serving.sglang.serve import DEFAULT_CAMERAS, EngineSession, FastProtocolProcessor, Policy, graph_config

from . import station

INITIALIZATIONS = 0


def start(checkpoint, draft, context=16384, *, clients=1):
    global INITIALIZATIONS
    INITIALIZATIONS += 1
    if os.getenv("ORA_HOT_BASE") and INITIALIZATIONS != 1:
        raise RuntimeError("Refusing to restart an online replica")
    from sglang import Engine

    validate_serving_runtime(audit_files=True)
    policy = Policy(checkpoint, max_input_tokens=context)
    p = policy.protocol
    cfg = Qwen35SglangSessionCfg(
        protocol=p,
        max_context_tokens=context,
        newline_token_id=policy.newline_token_id,
        image_token_id=policy.image_token_id,
        hidden_size=policy.hidden_size,
        capture_visual_features=True,
    )
    os.environ["OMNI_KEEP_ROUTES"] = f"{p.think_token_id},{policy.reply_start_id}"
    vocab = set(p.action_schedule[1]) | {
        p.stop_token_id,
        policy.newline_token_id,
        policy.terminal_id,
        policy.terminal_b_id,
    }
    os.environ["OMNI_ACTION_VOCAB"] = ",".join(map(str, sorted(vocab)))
    os.environ["DFLASH_CHAIN_MODE"] = "optimistic"
    settings = SglangServingCfg(
        max_context_tokens=context,
        max_total_tokens=(context + 256) * clients,
        max_running_requests=clients,
        mem_fraction_static=0.67 if clients > 1 else 0.57,
        attention_backend="fa3",
    ).engine_settings(checkpoint)
    shapes = tuple((*map(int, c.split("=")[1].split("x")), 3) for c in DEFAULT_CAMERAS)
    settings.update(
        cuda_graph_config=graph_config(policy, shapes, clients, "breakable"),
        chunked_prefill_size=16384,
        enable_mixed_chunk=clients == 1,
        enable_deterministic_inference=False,
        speculative_algorithm="DFLASH",
        speculative_draft_model_path=str(draft.resolve()),
        speculative_num_draft_tokens=16,
        mm_feature_transport="cuda_ipc",
        one_model_vision_tail_graph=True,
        quantization="fp8",
        speculative_draft_model_quantization="fp8",
    )
    if os.getenv("PLAYGROUND_PRECISION") == "bf16":
        settings.pop("quantization")
        settings.pop("speculative_draft_model_quantization")
    settings["context_length"] += 32
    return Engine(**settings), policy, cfg


class Trace:
    def __init__(self, backend):
        self.backend = backend
        self.server_args = backend.server_args
        self.tokenizer_manager = backend.tokenizer_manager

    async def async_generate(self, **kw):
        kw["sampling_params"]["custom_params"]["sample_route"] = True
        self.req = kw
        kw["session_params"]["capture_visual_features"] = True
        if os.getenv("ORA_CENTERED") == "1":
            from .heads import K

            kw["top_logprobs_num"] = K
        self.out = await self.backend.async_generate(**kw, return_logprob=True, logprob_start_len=-1)
        return self.out


async def episode(backend, policy, cfg, env, args, seed, expected_initial=None):
    import hashlib

    t0 = perf_counter()
    frame = await env.reset(args.scene, args.objects)
    initial = hashlib.sha256(b"".join(frame["images"]) + frame["state"]["data"]).hexdigest()
    if expected_initial is not None and initial != expected_initial:
        raise RuntimeError("Initial RGB/state changed between ABC resets")
    reset = perf_counter() - t0
    ss = EngineSession(
        Trace(backend),
        cfg,
        policy.protocol,
        FastProtocolProcessor.to_str(),
        (policy.terminal_id, policy.terminal_b_id),
        f"rl-{seed}-{uuid.uuid4().hex}",
        seed,
    )
    await ss.open()
    turns = []
    chunks = 0
    try:
        while chunks < args.chunks:
            if len(turns) >= args.chunks + 16:
                raise RuntimeError("Too many thoughts")
            t = perf_counter()
            pre = policy.prepare_gpu(station.observation(frame, len(turns)), env.prompt if not turns else None)
            before = ss.resident_tokens
            start = perf_counter()
            kind, tokens, fired = await ss.generate(
                pre,
                [args.text_temperature, 0, args.temperature, 0],
                force=policy.protocol.think_token_id if not turns else None,
            )
            end = perf_counter()
            req = ss.engine.req
            out = ss.engine.out
            meta = out["meta_info"]
            ids = list(out["output_ids"])
            logp = meta["output_token_logprobs"]
            if not ids or fired or kind == "truncated" or [z[1] for z in logp] != ids:
                raise RuntimeError("Invalid output / logprob alignment")
            if kind == "action":
                actions = policy.decode(tokens)
            turn = dict(
                start=t,
                end=end,
                kind=kind,
                generated=ids,
                input_ids=req["input_ids"],
                positions=torch.tensor(req["session_params"]["mrope_positions"]),
                visual=meta.get("one_model_visual_features"),
                logp=[float(x[0]) for x in logp],
                chunk=chunks,
                resident_before=before,
                resident_after=ss.resident_tokens,
                forced=not turns,
                prep=start - t,
                generate=end - start,
                decode=perf_counter() - end,
                spec={k: v for k, v in meta.items() if k.startswith("spec_")},
            )
            if os.getenv("ORA_CENTERED") == "1":
                from .heads import decode

                stamp = perf_counter()
                turn["head"] = decode(meta, ids, turn["logp"])
                turn["head_seconds"] = perf_counter() - stamp
            for capture in turn["visual"]:
                if capture:
                    capture["data"] = torch.frombuffer(bytearray(capture["data"]), dtype=torch.uint8)
            if os.environ.get("ORA_RL_POOL"):
                if meta["id"] != req["rid"] or not turn["visual"]:
                    raise RuntimeError("Unexpected response owner")
                (cap,) = [x for x in turn["visual"] if x is not None]
                turn.update(
                    rid=req["rid"],
                    image=hashlib.sha256(b"".join(frame["images"])).hexdigest(),
                    feature=hashlib.sha256(cap["data"].numpy()).hexdigest(),
                    control=hashlib.sha256(actions.tobytes()).hexdigest() if kind == "action" else None,
                )
            if getattr(args, "keep_frames", False):
                turn.update(frame=frame, prompt=env.prompt)
            turns.append(turn)
            if len(turns) < 5 or chunks % 10 == 0:
                print("turn", seed, chunks, kind, len(ids), turn["generate"], turn["spec"], env.progress, flush=True)
            if kind == "done":
                if not chunks:
                    raise RuntimeError("No action executed")
                break
            if kind == "text":
                continue
            step = perf_counter()
            frame = await env.step(actions, chunks, chunks + 1 == args.chunks)
            turn["wait"] = perf_counter() - step
            chunks += 1
        await env.drain(chunks)
    finally:
        await ss.close()
    return dict(
        start=t0,
        initial=initial,
        seed=seed,
        version=args.version,
        chunks=chunks,
        turns=turns,
        reset=reset,
        executions=env.executions,
        wall=perf_counter() - t0,
        reward=int(env.metrics["success"]),
    )


def main():
    p = argparse.ArgumentParser()
    for k, d in dict(
        port=19861, scene=0, objects=1, seed=1200, chunks=80, group_size=4, version=0, max_groups=2
    ).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=d)
    p.add_argument("--temperature", type=float, default=0.25)
    p.add_argument("--text-temperature", type=float, default=0.65)
    for k in ["checkpoint", "draft", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True)
    os.environ["ORA_RL_STATS"] = str(args.output.resolve() / "scheduler.jsonl")
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str))
    t = perf_counter()
    backend, policy, cfg = start(args.checkpoint, args.draft)
    import importlib.metadata

    import sglang
    import sitecustomize

    from ora.rl.rollout.sglang_serving import serving_runtime_identity

    identity = serving_runtime_identity()
    runtime = dict(
        init=perf_counter() - t,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        sglang=importlib.metadata.version("sglang"),
        revision=identity["revision"],
        patch=identity["sha256"],
        source=sglang.__file__,
        overlay=sitecustomize.__file__,
        gpu=torch.cuda.get_device_name(),
    )
    (args.output / "runtime.json").write_text(json.dumps(runtime))
    print("init", runtime, flush=True)

    async def run():
        (args.output / "protocol.json").write_text(policy.protocol.model_dump_json())
        async with station.ABC(args.port, station.PLATES) as env:
            groups = []
            expected_initial = None
            for g in range(args.max_groups):
                first = args.seed + g * args.group_size
                rewards = []
                for seed in range(first, first + args.group_size):
                    ep = await episode(backend, policy, cfg, env, args, seed, expected_initial)
                    expected_initial = ep["initial"]
                    print("episode", seed, ep["reward"], ep["wall"], flush=True)
                    rewards.append(ep["reward"])
                    tick = perf_counter()
                    torch.save(ep, args.output / f"{seed}.pt")
                    stats = {k: v for k, v in ep.items() if k != "turns"}
                    stats["save"] = perf_counter() - tick
                    stats["turns"] = [
                        {
                            **{
                                k: t[k] for k in ("kind", "chunk", "start", "end", "prep", "generate", "decode", "spec")
                            },
                            "wait": t.get("wait", 0.0),
                            "count": len(t["generated"]),
                            "input": len(t["input_ids"]),
                        }
                        for t in ep["turns"]
                    ]
                    (args.output / f"{seed}.json").write_text(json.dumps(stats))
                    del ep
                groups.append(dict(first=first, rewards=rewards))
                (args.output / "groups.json").write_text(json.dumps(groups))
                if len(set(rewards)) > 1 or args.version or args.group_size == 1:
                    return

    try:
        backend.loop.run_until_complete(run())
    finally:
        backend.shutdown()
