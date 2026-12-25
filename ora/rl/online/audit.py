"""Checks in the local one-stream DFlash scheduler."""

import hashlib
import json
import os
from time import perf_counter


def digest(t):
    import torch

    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def expected_weights(model):
    """Independently pack the actor's first MLP to compare with live SGLang."""
    import torch
    from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8

    layer = model.net.layers[0].mlp
    w = torch.cat([layer.gate_proj.weight.detach(), layer.up_proj.weight.detach()])
    packed, _ = per_token_group_quant_fp8(w, w.size(1))
    return dict(fp8=digest(packed.T), head=digest(model.head.weight[248100:252000]))


def fingerprint(model):
    import torch

    packed = [(n, p) for n, p in model.named_parameters() if p.dtype == torch.float8_e4m3fn]

    head = next(p for n, p in model.named_parameters() if n.endswith("lm_head.weight"))
    modes = [
        m.quant_method.use_per_token_if_dynamic
        for m in model.modules()
        if type(getattr(m, "quant_method", None)).__name__ == "Fp8LinearMethod"
    ]
    if os.getenv("PLAYGROUND_PRECISION") == "bf16":
        if packed or modes:
            raise RuntimeError("Quantized BF16 target")
        w = next(p for n, p in model.named_parameters() if "gate_up_proj.weight" in n)
        if w.dtype != torch.bfloat16:
            raise RuntimeError("Incorrect target precision")
        return dict(per_token=0, tensors=0, bf16=digest(w), head=digest(head[248100:252000]))
    name, weight = next((n, p) for n, p in packed if "gate_up_proj" in n)
    if not modes or not all(modes):
        raise RuntimeError("Noncausal FP8 activation scaling")
    return dict(
        per_token=len(modes), tensors=len(packed), probe=name, fp8=digest(weight), head=digest(head[248100:252000])
    )


def observe(forward, is_action, short, module):
    import torch
    from sglang.srt.layers.sampler import Sampler

    concurrent = bool(os.getenv("ORA_RL_POOL"))
    if concurrent:
        from . import sampling

        sampling.install(module)
    current = []
    topk = os.getenv("ORA_CENTERED") == "1"
    routes, events = [], []
    if topk:
        from . import heads

        heads.install(routes, events)

    preprocess = Sampler._preprocess_logits
    sample = Sampler.forward

    def remember(self, logits, sampling_info):
        logits = preprocess(self, logits, sampling_info)
        if sampling_info.has_custom_logit_processor:
            self.ora_route = logits.float().clone()
            if topk and current:
                routes[:] = [self.ora_route]
        return logits

    def checked_route(self, logits_output, *args, **kw):
        self.ora_route = None
        token = sample(self, logits_output, *args, **kw)
        if self.ora_route is not None:
            x = self.ora_route
            if concurrent and current:
                picked = sampling.draw(x, current).reshape_as(token).to(token.dtype)
                token.copy_(picked)
                lp = x.log_softmax(-1).gather(1, token.long()[:, None])
                logits_output.next_token_logprobs.copy_(lp.reshape_as(logits_output.next_token_logprobs))
            if routes:
                errors.append(heads.check_logits(x, logits_output))
                routes.clear()
            evidence = x.gather(1, token.long()[:, None]).flatten() - x.logsumexp(1)
            errors.append((evidence - logits_output.next_token_logprobs.flatten()).abs().max())
            self.ora_route = None
        return token

    Sampler._preprocess_logits = remember
    Sampler.forward = checked_route
    original = module.compute_spec_logprobs
    errors = []

    def checked(batch, logits_output, predict, *, chain_stride):
        original(batch, logits_output, predict, chain_stride=chain_stride)
        # In this protocol T=1 at the sampler. The processor already scaled each slot.
        x = logits_output.next_token_logits.float()
        if topk and current:
            errors.append(heads.check_logits(x, logits_output))
        check = x.gather(1, predict.long()[:, None]).flatten() - x.logsumexp(1)
        error = (check - logits_output.next_token_logprobs.flatten()).abs()
        errors.append(torch.where(torch.isfinite(check), error, 0.0).max())

    module.compute_spec_logprobs = checked
    signature = None

    def run(self, batch, *args, **kw):
        nonlocal signature
        if batch is None or not batch.reqs:
            return forward(self, batch, *args, **kw)
        rid = batch.reqs[0].rid
        extend = batch.forward_mode.is_extend()
        if concurrent and rid.startswith("rl-"):
            current[:] = batch.reqs
            self._rl_requests = current
        if not concurrent and extend and rid.startswith("rl-"):
            torch.cuda.manual_seed(int(rid.split("-")[1]) * 10000 + int(rid.split(":")[-1]))
        errors.clear()
        events.clear()
        action = is_action(batch)
        tick = perf_counter()
        out = forward(self, batch, *args, **kw)
        if getattr(self, "_warned_sampling_fallback", False):
            raise RuntimeError("DFLASH sampling fallback")
        if rid.startswith("rl-"):
            import action_head

            runner = self.target_worker.model_runner
            model = runner.model
            item = dict(
                end=perf_counter(),
                rid=rid,
                extend=extend,
                action=action,
                short=action and short.eligible(self),
                graph=bool(out.can_run_cuda_graph),
                subhead=bool(action_head._sub),
            )
            if concurrent:
                reqs = batch.reqs
                item.update(
                    start=tick,
                    rids=[r.rid for r in reqs],
                    bs=len(reqs),
                    kv=[int(r.kv.req_pool_idx) for r in reqs],
                    gdn=[int(r.kv.mamba_pool_idx.item()) for r in reqs]
                    if hasattr(reqs[0].kv, "mamba_pool_idx")
                    else [],
                    pos=[len(r.output_ids) for r in reqs],
                )
                current.clear()
            hot = bool(os.getenv("ORA_HOT_BASE"))
            if hot:
                if signature is None:
                    from .hot import install

                    install()
                item.update(version=getattr(self, "_ora_version", 0), pid=os.getpid())
            if signature is None or (hot and extend and rid.endswith(":0")):
                signature = fingerprint(model)
                item.update(weights=signature, backend=runner.prefill_attention_backend_str)
            if extend:
                cache = model.visual.one_model_vision_tail.cache
                item.update(vision=dict(cache.statistics(), eager=getattr(cache, "eager", 0)))
            if errors:
                item["max_verify_error"] = torch.stack(errors).max().item()
            if topk:
                if not events:
                    raise RuntimeError("No sampler heads observed")
                events[-1][1].synchronize()
                item.update(
                    head_gpu_ms=sum(a.elapsed_time(b) for a, b, _ in events), head_rows=sum(n for _, _, n in events)
                )
            with open(os.environ["ORA_RL_STATS"], "a") as file:
                print(json.dumps(item), file=file)
        return out

    return run
