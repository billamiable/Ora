"""TP=1 Qwen3.5 hot publication inside the existing SGLang scheduler.

Every replica first proves that the packing plan reproduces the *live* v0
weights byte for byte. The same plan writes into graph-owned storage for v1/v2.
The coordinator withholds all subsequent groups on any failed acknowledgement.
"""

import json
import os
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open

from .audit import digest, fingerprint

FUSED = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
}


def source_names(key):
    for fused, parts in FUSED.items():
        if "." + fused + "." in key:
            return [key.replace("." + fused + ".", "." + part + ".") for part in parts]
    return [key]


def mapping(source, target):
    pairs = []
    used = set()

    def add(name, value, padded=False):
        t = target[name]
        if padded and value.shape[0] < t.shape[0]:
            t = t[: value.shape[0]]
        if value.shape != t.shape or value.dtype != t.dtype:
            raise RuntimeError(f"Layout mismatch {name} {value.shape} {value.dtype} vs {t.shape} {t.dtype}")
        pairs.append((name, t, value))

    for name, p in target.items():
        if name.endswith(".weight_scale"):
            continue
        keys = source_names(name)
        parts = [source[k] for k in keys]
        used.update(keys)
        w = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if p.dtype == torch.float8_e4m3fn:
            from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8

            q, scale = per_token_group_quant_fp8(w.contiguous(), w.size(1))
            scale_name = name.removesuffix(".weight") + ".weight_scale"
            add(name, q.T)
            add(scale_name, scale.reshape(target[scale_name].shape))
        else:
            if name.endswith("conv1d.weight"):
                w = w.reshape_as(p)
            add(name, w.to(p.dtype), name in ("model.embed_tokens.weight", "lm_head.weight"))
    if set(source) != used or {k for k, _, _ in pairs} != set(target):
        raise RuntimeError(f"Unmapped policy weights {list(set(source) - used)[:4]}")
    return pairs


def target_params(model):
    return {k: v for k, v in model.named_parameters() if not k.startswith(("visual.", "model.visual."))}


def verify(pairs):
    # FP8 tensors have transposed strides. Compare byte encodings of elements.
    results = []
    for key, p, w in pairs:
        if p.dtype == torch.float8_e4m3fn:
            p, w = p.view(torch.uint8), w.view(torch.uint8)
        results.append((p == w).all())
    failures = [k for (k, _, _), ok in zip(pairs, torch.stack(results).tolist(), strict=True) if not ok]
    if failures:
        raise RuntimeError(f"Live target mismatch {len(failures)} tensors: {failures[:6]}")


def snapshots(model, draft):
    import action_head

    tensors = target_params(model)
    head = model.lm_head.weight
    sub = action_head._sub[(head.data_ptr(), head.device)]
    proposal = draft.draft_proposal
    tensors.update(subhead=sub, proposal=proposal.weight, proposal_scale=proposal.weight_scale)
    return {k: (t.data_ptr(), tuple(t.stride()), tuple(t.shape)) for k, t in tensors.items()}


@torch.inference_mode()
def publish(scheduler, version):
    import action_head
    from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8

    worker = scheduler.draft_worker
    model = scheduler.tp_worker.model_runner.model
    draft = worker.draft_model
    prior = getattr(worker, "_ora_version", 0)
    bound = getattr(worker, "_ora_binding", None)
    if version != 0 if bound is None else version != prior + 1:
        raise RuntimeError("Unordered publication")
    if not scheduler.is_fully_idle() or scheduler.session_controller.sessions:
        raise RuntimeError("Live request or session at publication")
    if any(getattr(m, "_fused_in_proj_weight", None) is not None for m in model.modules()):
        raise RuntimeError("Additional derived GDN weight cache unsupported")
    head = model.lm_head.weight
    if draft.lm_head.weight.data_ptr() != head.data_ptr():
        raise RuntimeError("Unshared draft head")
    before = snapshots(model, draft)
    if bound is not None and before != bound:
        raise RuntimeError("Lost graph tensor binding")
    directory = Path(os.environ["ORA_RL_STATS"]).parent
    path = Path(os.environ["ORA_HOT_BASE"]) if version == 0 else directory.parent / f"v{version}"
    row = dict(version=version, scheduler_pid=os.getpid(), start=perf_counter(), prior=prior)

    def mark(name):
        torch.cuda.synchronize()
        row[name] = perf_counter()

    mark("drain")
    source = {}
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith("model.language_model.") or key == "lm_head.weight":
                source[key.replace("model.language_model.", "model.").replace(".self_attn.", ".")] = f.get_tensor(
                    key
                ).to("cuda", non_blocking=True)
        mark("uploaded")
    row["bytes"] = sum(w.nbytes for w in source.values())
    if sum(w.numel() for w in source.values()) != 8985383424:
        raise RuntimeError("Incomplete language policy")
    # DFlash installs a trained mask in an otherwise unused embedding row.
    # Reapply that same overlay to staging; verify the row along with all others.
    from sglang.srt.arg_groups.overrides import resolving_view

    draft_dir = Path(resolving_view(worker.server_args).speculative_draft_model_path)
    mask = torch.load(draft_dir / "mask_embedding.pt", map_location="cpu", weights_only=True)
    mid = int(mask["mask_token_id"])
    if mid != worker._mask_token_id or mask.get("per_position") or getattr(worker, "_full_embed_gpu", None) is not None:
        raise RuntimeError("Unsupported DFlash mask or cached embedding")
    source["model.embed_tokens.weight"][mid].copy_(mask["embedding"])
    row["mask_token"] = mid
    row["mask"] = digest(source["model.embed_tokens.weight"][mid])
    target = target_params(model)
    # KV storage scales are runtime constants, not actor parameters.
    kv_scales = {k: float(target.pop(k).item()) for k in list(target) if k.endswith((".attn.k_scale", ".attn.v_scale"))}
    if getattr(worker, "_ora_kv_scales", kv_scales) != kv_scales:
        raise RuntimeError("Changed KV scale")
    worker._ora_kv_scales = kv_scales
    row["kv_constants"] = len(kv_scales)
    missing = [n for n in target if not n.endswith(".weight_scale") and any(k not in source for k in source_names(n))]
    if missing:
        raise RuntimeError(f"Unmapped scheduler tensors {missing[:12]}")
    pairs = mapping(source, target)
    mark("packed")
    if version:
        for _, p, w in pairs:
            p.copy_(w)
    mark("installed")
    selected = action_head.ids(head.device)
    if len(action_head._sub) != 1:
        raise RuntimeError("Unexpected subhead multiplicity")
    sub = action_head._sub[(head.data_ptr(), head.device)]
    proposal = draft.draft_proposal
    q, s = per_token_group_quant_fp8(head.contiguous(), head.shape[1])
    derived = [
        ("draft_proposal", proposal.weight, q.T),
        ("draft_scale", proposal.weight_scale, s.T.contiguous()),
        ("action", sub, head.index_select(0, selected)),
    ]
    if version:
        for _, p, w in derived:
            p.copy_(w)
    mark("derived")
    verify(pairs + derived)
    if snapshots(model, draft) != before:
        raise RuntimeError("Rebound graph storage")
    scales = [p.flatten() for name, p in target.items() if name.endswith(".weight_scale")]
    row.update(
        weights=fingerprint(model),
        scale_count=len(scales),
        scales=digest(torch.cat(scales)),
        action=digest(sub),
        proposal=digest(proposal.weight[:, 248100:252000]),
        draft_scale=digest(proposal.weight_scale),
        bindings=len(before),
        checked=len(pairs),
        idle=True,
    )
    if len(scales) != row["weights"]["tensors"]:
        raise RuntimeError("Missing per-channel scale")
    mark("verified")
    if not scheduler.flush_cache(empty_cache=False):
        raise RuntimeError("KV/GDN flush rejected")
    mark("flushed")
    worker._ora_version = version
    worker._ora_binding = before
    (directory / f"proof-{version}.json").write_text(json.dumps(row))


def install():
    from sglang.srt.managers.scheduler import Scheduler

    Scheduler.ora_hot_publish = publish
