"""DFLASH patches for ora SGLang serving (installed by sitecustomize.py).

1. ``install_eviction_with_dflash(session_controller)``: the attention-eviction patch refuses to open a session
   when any speculative algorithm is set. DFLASH is compatible (its draft KV shares the target's req_to_token rows,
   so eviction truncates both; draft positions are the kept-row index, the training contract; spec-v2 overshoot is
   trimmed by StreamingSession._trim_overshoot), so allow it. Every other runtime check stays.

2. ``install_spec_eviction_commit(streaming_session)``: a finished DFLASH turn's last token is the verify's bonus,
   sampled but never forwarded (not in KV, not in the recurrent state), yet spec-v2 counts it in
   kv_allocated_len, so ``kv_committed_len = min(target, allocated)`` claims it consumed (non-spec allocates it
   only on the next forward). For attention-eviction requests that ran a verify, commit ``target - 1``: the
   overlay's "exactly one unconsumed final token" holds and the bonus row (stale KV of a rejected draft) is freed.
   Assumes the request's stop token is never accepted as a draft (true for the forced terminal token, which is
   outside the draft vocabulary).

3. ``install_verify_explicit_mrope(forward_batch_info)``: the attention-eviction patch gives decode and extend
   forwards the session's explicit M-RoPE positions (``eviction_request.position_slice``), but a DFLASH target
   verify goes through ``compute_spec_mrope_positions`` = row index + mrope delta, which is wrong once a session
   has images / evicted turns: the target then decodes garbage. Use ``position_slice`` for verify rows too.

4. ``install_greedy_drafts(dflash_worker_v2)`` (DFLASH_GREEDY_DRAFTS=0 disables): serve.py samples through the
   logit processor (request temperature 1, top_k -1; the processor applies T=0.1 / top-10), so upstream's DFlash2
   selector would *sample* its draft path at temperature 1. Walk the selector's argmax path instead, as the TRT
   drafter does; q is then one-hot and the verify's rejection sampling (accept with p(d), resample from p without
   d) stays exactly lossless.

5. ``install_custom_logit_chain(dflash_worker_v2)``: position-aware custom logit processors for DFLASH verify.

Upstream applies a request's custom logit processor to all B verify rows with the SAME ``__req__``, so a
processor that reads ``__req__.output_ids`` (ora's Qwen35ProtocolLogitProcessor) masks row j as if the
drafted tokens 1..j were not there. For reasoning rows that support is constant (harmless), but in an action
turn row j belongs to slot count+j and the row after the last slot must be the forced stop: without this patch
the verify can emit a 6th action token instead of <|im_end|>.

Here row j sees ``output_ids + drafts[1..j]``. Once a draft is masked out by the previous row, or is a stop
token, later rows can never be committed; they reuse the last valid prefix (their mask is irrelevant).
"""
import os
import time

import torch

_debug = {}
_dbg = {}
_TIMING = bool(os.environ.get("DFLASH_PATCH_TIMING"))
_times = {}
_EVERY = int(os.environ.get("DFLASH_PATCH_TIMING_EVERY", "500"))


def _tick(name, dt):
    v = _times.setdefault(name, [])
    v.append(dt)
    if len(v) % _EVERY == 0:  # count, p50 and p90 in ms over the last 2000 rounds (warm-up captures drop out)
        out = {}
        for k, xs in _times.items():
            w = sorted(xs[-2000:])
            out[k] = (len(xs), round(1e3 * w[len(w) // 2], 2), round(1e3 * w[int(len(w) * 0.9)], 2))
        print("[dflash-patch] timing", out, flush=True)


_PROF = os.environ.get("DFLASH_PROFILE")  # <path>: torch-profile decode rounds [_P0, _P0 + 40) into <path>.<pid>.*
_PROF_ALL = os.environ.get("DFLASH_PROFILE_ALL") == "1"  # include extend (prefill) batches
_P0, _pn, _prof = int(os.environ.get("DFLASH_PROFILE_START", "150")), [0], [None]


def _profile_step(tag):
    """Profile 40 consecutive decode rounds; write a kernel table and a chrome trace."""
    n = _pn[0] = _pn[0] + 1
    if n == _P0:
        from torch.profiler import ProfilerActivity, profile
        _prof[0] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        _prof[0].__enter__()
    elif n == _P0 + 40 and _prof[0] is not None:
        torch.cuda.synchronize()
        pr, _prof[0] = _prof[0], None
        pr.__exit__(None, None, None)
        base = f"{_PROF}.{os.getpid()}"
        pr.export_chrome_trace(base + ".json")
        with open(base + ".txt", "w") as f:
            f.write(pr.key_averages().table(sort_by="self_cuda_time_total", row_limit=60))


_worker = None  # the process's DFlashWorkerV2 (set around forward_batch_generation)


class _PrefixReq:
    """``Req`` view whose ``output_ids`` carry the drafted prefix."""

    def __init__(self, req, extra):
        self._req, self.output_ids = req, list(req.output_ids) + extra

    def __getattr__(self, name):
        return getattr(self._req, name)


_OPTIMISTIC = os.environ.get("DFLASH_CHAIN_MODE", "sequential") == "optimistic"


_GPU = os.environ.get("DFLASH_GPU_CHAIN", "1") == "1"


def _chain(logits, info, drafts, block):
    bs = len(info)
    view = logits.view(bs, block, -1)
    dev_drafts, drafts = drafts.view(bs, block), None
    for entry in info.custom_logit_processor.values():
        rows, idx = list(entry.rows), entry.indices
        if not rows:
            continue
        base = [info.custom_params[i] for i in rows]
        if _GPU:
            import dflash_gpu_chain

            if dflash_gpu_chain.chain(logits, entry, base, dev_drafts, rows, idx, block):
                continue
        if drafts is None:
            drafts = dev_drafts.tolist()
        if _OPTIMISTIC:
            _chain_optimistic(logits, entry, base, drafts, rows, idx, block)
        else:
            _chain_sequential(view, entry, base, drafts, rows, idx, block, logits.dtype)


def _chain_optimistic(logits, entry, base, drafts, rows, idx, block):
    """DFLASH_CHAIN_MODE=optimistic: ONE processor call over all verify rows, row j with output_ids + drafts[1..j]
    (cut after a stop token), without checking that each draft passes the previous row's mask. Rows after such a
    draft can never be committed, so their mask is irrelevant -- but the processor must tolerate any prefix (no
    raising, no out-of-range table index). ~0.5 ms per verify instead of ~4.5 ms (16 calls + 15 host syncs)."""
    params, dead = [], []
    for k, (i, p) in enumerate(zip(rows, base)):
        req = p.get("__req__") if isinstance(p, dict) else None
        stops = req.get_stop_token_ids() if req is not None else ()
        cap = _cap(req)
        prefix = []
        for j in range(block):
            params.append(p if not prefix else {**p, "__req__": _PrefixReq(req, prefix)})
            if j + 1 < block and ((prefix and prefix[-1] in stops) or (req is not None and len(req.output_ids) + j >= cap)):
                dead.append((k * block + j, drafts[i][j + 1]))
            if req is not None and j + 1 < block and (not prefix or prefix[-1] not in stops):
                prefix = prefix + [drafts[i][j + 1]]
    flat = (idx[:, None] * block + torch.arange(block, device=logits.device)).flatten()
    flat_logits = logits.view(-1, logits.shape[-1])
    out = entry.processor(flat_logits.index_select(0, flat), params).to(logits.dtype)
    _reject_after_stop(out, dead)
    flat_logits.index_copy_(0, flat, out)


def _cap(req):
    """max_new_tokens of a request (FINISH_LENGTH ends the turn like a stop token); no request -> no cap."""
    cap = getattr(getattr(req, "sampling_params", None), "max_new_tokens", None) if req is not None else None
    return cap if cap else 1 << 30


def _reject_after_stop(rows_logits, dead):
    """A verify row whose prefix already ends in a stop token must reject its draft: an accepted draft past the stop
    is forwarded (KV + GDN recurrent state) beyond the finished turn, which attention-eviction sessions cannot trim
    ("Recurrent state consumed tokens beyond the completed request"). One-hot on a token != the draft."""
    if not dead:
        return
    pos = torch.tensor([r for r, _ in dead], device=rows_logits.device)
    d = torch.tensor([t for _, t in dead], device=rows_logits.device)
    alt = torch.where(d == 0, 1, 0)
    rows_logits[pos] = float("-inf")
    rows_logits[pos, alt] = 0.0


def _chain_sequential(view, entry, base, drafts, rows, idx, block, dtype):
    """Row j sees output_ids + drafts[1..j]. Once a draft is masked out by the previous row, or is a stop token,
    later rows can never be committed and reuse the last valid prefix (processors may assume valid prefixes)."""
    reqs = [p.get("__req__") if isinstance(p, dict) else None for p in base]
    stops = [r.get_stop_token_ids() if r is not None else set() for r in reqs]
    prefix, live = [[] for _ in rows], [r is not None for r in reqs]
    for j in range(block):
        params = [p if not pre else {**p, "__req__": _PrefixReq(r, pre)} for p, r, pre in zip(base, reqs, prefix)]
        view[idx, j] = entry.processor(view[idx, j], params).to(dtype)
        if j + 1 == block:
            continue
        dead = [(k, drafts[i][j + 1]) for k, (i, pre, r) in enumerate(zip(rows, prefix, reqs))
                if (pre and pre[-1] in stops[k]) or (r is not None and len(r.output_ids) + j >= _cap(r))]
        if dead:
            row = view[idx, j]
            _reject_after_stop(row, dead)
            view[idx, j] = row
        if not any(live):
            continue
        nxt = [drafts[i][j + 1] for i in rows]
        ok = (view[idx, j].gather(1, torch.tensor(nxt, device=view.device)[:, None])[:, 0] > float("-inf")).tolist()
        for k, (token, good) in enumerate(zip(nxt, ok)):
            if live[k] and good:
                prefix[k].append(token)
                live[k] = token not in stops[k]
            else:
                live[k] = False


def _resource(module, cls_name, method, old, new):
    """Re-define ``module.cls_name.method`` with one exact source substitution (fails loudly if upstream moved)."""
    import __future__, inspect, textwrap

    cls = getattr(module, cls_name)
    src = textwrap.dedent(inspect.getsource(getattr(cls, method)))
    if src.count(old) != 1:
        raise RuntimeError(f"{cls_name}.{method} changed upstream; patch not applied")
    code = compile(src.replace(old, new), inspect.getsourcefile(cls), "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    ns = {}
    exec(code, module.__dict__, ns)
    setattr(cls, method, ns[method])


def install_eviction_with_dflash(module):
    _resource(module, "SessionController", "open", "and get_spec().speculative_algorithm is None",
              "and str(get_spec().speculative_algorithm or 'DFLASH').upper().endswith('DFLASH')")


def install_spec_eviction_commit(module):
    _resource(module, "StreamingSession", "try_cache_finished_req",
              "slot.kv.kv_committed_len = min(target, slot.kv.kv_allocated_len)",
              "slot.kv.kv_committed_len = min(target - int(req.eviction_request is not None and req.spec_verify_ct > 0), "
              "slot.kv.kv_allocated_len)")


def install_verify_explicit_mrope(module):
    cls = module.ForwardBatch
    orig = cls.compute_spec_mrope_positions

    def compute_spec_mrope_positions(self, model_runner, batch, seq_positions=None):
        for mm in batch.multimodal_inputs:  # text-only turn of a session that saw media: upstream derefs a None delta
            if mm is not None and getattr(mm, "mrope_position_delta", 0) is None:
                mm.mrope_position_delta = torch.zeros((1, 1), dtype=torch.int64)
        orig(self, model_runner, batch, seq_positions)
        reqs = batch.reqs
        if not self.forward_mode.is_target_verify() or all(r.eviction_request is None for r in reqs):
            return
        rows = (seq_positions if seq_positions is not None else batch.spec_info.positions).view(len(reqs), -1)
        n, starts = rows.shape[1], rows[:, 0].tolist()
        cols = [torch.tensor(r.eviction_request.position_slice(int(s), n), dtype=torch.int64) if r.eviction_request
                is not None else self.mrope_positions[:, i * n:(i + 1) * n].cpu() for i, (r, s) in enumerate(zip(reqs, starts))]  # fmt: skip
        new = torch.cat(cols, 1)
        if os.environ.get("DFLASH_PATCH_DEBUG") and not torch.equal(new, self.mrope_positions.cpu()) and _debug.setdefault("mrope", 0) < 5:
            _debug["mrope"] += 1
            print("[dflash-patch] verify mrope rows", starts, "upstream", self.mrope_positions[:, :n].tolist(),
                  "explicit", new[:, :n].tolist(), flush=True)
        self.mrope_positions = new.to(model_runner.device, non_blocking=True)

    cls.compute_spec_mrope_positions = compute_spec_mrope_positions


def install_greedy_drafts(module):
    cls = module._SelectorDraftSampler
    orig = cls.stage_sampling_params

    def stage_sampling_params(self, *, bs, sampling_info):
        orig(self, bs=bs, sampling_info=sampling_info)
        self.greedy_mask[:bs].fill_(True)

    cls.stage_sampling_params = stage_sampling_params


_ACTION_ONLY_SKIP = os.environ.get("DFLASH_ACTION_SKIP", "1") == "1"
_LIGHT_ACCEPT = os.environ.get("DFLASH_LIGHT_ACCEPT", "1") == "1"
_KEEP_ROUTES = {int(t) for t in os.environ.get("OMNI_KEEP_ROUTES", "").split(",") if t}


def _action_only(batch) -> bool:
    """Decode round whose requests are all in an action turn (first output token is not a kept text route).
    A request whose route token is not on the host yet (overlap: first round after the prefill) counts as text."""
    if batch is None or not _KEEP_ROUTES or batch.forward_mode.is_extend() or batch.is_extend_in_batch:
        return False
    reqs = batch.reqs
    return bool(reqs) and all(r.output_ids and r.output_ids[0] not in _KEEP_ROUTES for r in reqs)


def _skip_draft(worker, batch=None):
    """This round's drafter forward becomes a no-op whose block is the bonus token repeated. Any draft is exact
    under the verify's acceptance (the verify forwards the drafts it scores); repeating the bonus costs nothing and
    keeps every buffer, graph and the scheduler's bookkeeping unchanged."""
    from types import SimpleNamespace

    sampler, block = worker._draft_sampler, int(worker.block_size)
    if sampler is None:
        raise RuntimeError("DFLASH_ACTION_SKIP needs the folded draft sampler")

    forced = _forced_suffix(batch, block) if _FORCED_DRAFTS else None

    def forward(forward_batch, *a, **k):
        bs = forward_batch.batch_size
        bonus = forward_batch.input_ids.view(bs, block)[:, :1]
        out = sampler.out[: bs * (block - 1)].view(bs, block - 1)
        if forced is None:
            out.copy_(bonus.expand(bs, block - 1))
        else:  # protocol-forced slots (<|im_end|>, newline, terminal) drafted exactly: the suffix commits in one round
            f = forced.to(out.device, non_blocking=True)
            out.copy_(torch.where(f >= 0, f, bonus.expand(bs, block - 1)))
        return SimpleNamespace(logits_output=None, can_run_graph=True)

    worker.draft_model_runner.forward = forward


_FORCED_DRAFTS = os.environ.get("DFLASH_FORCED_DRAFTS", "1") == "1"


def _forced_suffix(batch, block):
    """[bs, block - 1] pinned int64: draft j (slot len(out) + j) is the forced suffix token where the protocol forces
    it (slots n, n+1, n+2 of an action turn: <|im_end|>, newline, terminal), else -1 (bonus repeat). Drafts never
    change the law (the verify scores them exactly); forced ones are always accepted."""
    import builtins

    info = getattr(batch, "sampling_info", None)
    params = getattr(info, "custom_params", None) if info is not None else None
    if not params or len(params) != len(batch.reqs):
        return None
    cache = builtins.__dict__.get("_omni_protocol_cache", {})
    keys, rows = {}, []
    for req, p in zip(batch.reqs, params):
        if not isinstance(p, dict) or "suffix" not in p or "one_model_protocol" not in p:
            return None
        k = p["one_model_protocol"]
        if k not in keys:
            e = next((v for (kk, _, _), v in cache.items() if kk == k), None)
            if e is None:
                return None
            keys[k] = e[2], e[3]  # stop, n
        stop, n = keys[k]
        nl, term, _ = p["suffix"]
        rows.append((len(req.output_ids), n, stop, nl, term))
    t = torch.tensor(rows, dtype=torch.int64)
    slot = t[:, :1] + torch.arange(block - 1)[None, :]
    f = torch.full_like(slot, -1)
    for off, col in ((0, 2), (1, 3), (2, 4)):
        f = torch.where(slot == t[:, 1:2] + off, t[:, col : col + 1], f)
    return f.pin_memory()


def _unskip_draft(worker):
    worker.draft_model_runner.__dict__.pop("forward", None)


def _plain_sampling(info) -> bool:
    """Request sampling is temperature 1, no top-k/top-p/min-p, no penalties or bias: the chain's logits are the law
    (serve.py puts the protocol's temperature and top-k in the processor)."""
    pen = getattr(info, "penalizer_orchestrator", None)
    if getattr(info, "acc_linear_penalties", None) is not None or getattr(info, "logit_bias", None) is not None:
        return False
    if getattr(info, "grammar_mask", None) is not None or (pen is not None and pen.is_required):
        return False
    if getattr(info, "need_top_p_sampling", False) or getattr(info, "need_min_p_sampling", False):
        return False
    if getattr(info, "need_top_k_sampling", False) or getattr(info, "is_all_greedy", False):
        return False
    if getattr(info, "sampling_seed", None) is not None or getattr(info, "has_watermark_candidates", False):
        return False
    if any(getattr(info, "return_sampling_masks", None) or ()) or any(
            getattr(info, "return_sampling_support_logprobs", None) or ()):
        return False
    return True  # request temperatures: checked on the host by the caller (serve.py sends 1.0)


def _graph_append(cls):
    """Decode-round drafter KV append (target hidden -> per-layer K/V into the draft pool, ~80 launches) as one
    CUDA graph per batch size. Prefill appends (no commit_lens) stay eager."""
    from graph_call import GraphedCall

    orig = cls._append_target_hidden_to_draft_kv_by_loc
    calls = {}

    def append(self, *, target_hidden, cache_loc, positions, cache_loc_2d=None, commit_lens=None, extend_lens=None):
        if commit_lens is None or cache_loc_2d is None or getattr(self, "lilicorr", None) is not None:
            return orig(self, target_hidden=target_hidden, cache_loc=cache_loc, positions=positions,
                        cache_loc_2d=cache_loc_2d, commit_lens=commit_lens, extend_lens=extend_lens)  # fmt: skip
        gc_ = calls.get(id(self))
        if gc_ is None:
            def fn(target_hidden, cache_loc, positions, commit_lens, rows):
                orig(self, target_hidden=target_hidden, cache_loc=cache_loc, positions=positions,
                     cache_loc_2d=cache_loc.view(rows, -1), commit_lens=commit_lens)  # fmt: skip

            gc_ = calls[id(self)] = GraphedCall(fn, stable=("target_hidden",), name="dflash_append")
        gc_(dict(target_hidden=target_hidden, cache_loc=cache_loc, positions=positions,
                 commit_lens=commit_lens.to(torch.int32)), dict(rows=int(cache_loc_2d.shape[0])))  # fmt: skip

    cls._append_target_hidden_to_draft_kv_by_loc = append


def _host_t1(p) -> bool:
    """Request temperature 1 (host value: no device read, no sync)."""
    req = p.get("__req__") if isinstance(p, dict) else None
    sp = getattr(req, "sampling_params", None)
    return sp is not None and float(getattr(sp, "temperature", 1.0)) == 1.0


_CPROF = os.environ.get("DFLASH_CPROFILE")  # <path>: cProfile action-short rounds [100, 300) -> <path>.<pid>.txt
_cp = [0, None]


def _cprof_round(start):
    if start:
        _cp[0] += 1
        if _cp[0] == 100:
            import cProfile
            _cp[1] = cProfile.Profile()
        if _cp[1] is not None:
            _cp[1].enable()
        return
    if _cp[1] is None:
        return
    _cp[1].disable()
    if _cp[0] == 300:
        import io, pstats
        out = io.StringIO()
        st = pstats.Stats(_cp[1], stream=out); st.sort_stats("cumulative").print_stats(70)
        st.sort_stats("tottime").print_stats(40)
        open(f"{_CPROF}.{os.getpid()}.txt", "w").write(out.getvalue()); _cp[1] = None


_MODE = [""]  # round tag for the section timers ("_action", "_action_short", "")


def _time_wrap(cls, names):
    """DFLASH_PATCH_TIMING: synchronized wall time of round sections (decode rounds only), tagged by round kind."""
    for n in names:
        f = getattr(cls, n)

        def w(*a, __f=f, __n=n, **k):
            if _MODE[0] is None:
                return __f(*a, **k)
            torch.cuda.synchronize(); t = time.perf_counter()
            out = __f(*a, **k)
            torch.cuda.synchronize(); _tick("s." + __n + _MODE[0], time.perf_counter() - t)
            return out

        setattr(cls, n, w)


def _rf_wrap(cls, names):
    from torch.profiler import record_function

    for n in names:
        f = getattr(cls, n)

        def w(*a, __f=f, __n=n, **k):
            with record_function("rf." + __n):
                return __f(*a, **k)

        setattr(cls, n, w)


def install_custom_logit_chain(module):
    """Patch ``sglang.srt.speculative.dflash_worker_v2`` in place."""
    orig_apply = module.apply_dflash_verify_logits_adjustments
    import dflash_short_verify as _short

    cls = module.DFlashWorkerV2
    orig_fbg = cls.forward_batch_generation
    _short.install(module)

    def forward_batch_generation(self, *args, **kwargs):
        global _worker
        _worker = self
        batch = args[0] if args else kwargs.get("batch")
        skip = _ACTION_ONLY_SKIP and _action_only(batch)
        self._omni_tail = None
        self._omni_tail_ok = batch is not None and not batch.return_logprob and not batch.has_grammar
        short = skip and _short.eligible(self)
        if short:  # action round: verify the short block (only the sampled token + forced suffix can be accepted)
            _short.enter(self)
        if skip:  # every request is in an action turn: no drafter forward (TRT: DFlash drafts text turns only)
            _skip_draft(self, batch)
        if _CPROF and short:
            _cprof_round(True)
        try:
            if _PROF and batch is not None and (_PROF_ALL or not batch.forward_mode.is_extend()):
                _profile_step(skip)
            if not _TIMING:
                return orig_fbg(self, *args, **kwargs)
            _MODE[0] = None if batch is None or batch.forward_mode.is_extend() else (
                ("_action" if skip else "") + ("_short" if short else ""))
            torch.cuda.synchronize(); t = time.perf_counter()
            out = orig_fbg(self, *args, **kwargs)
            mode = getattr(getattr(batch, "forward_mode", None), "name", "?") + ("_action" if skip else "") + (
                "_short" if short else "")
            _MODE[0] = None
            torch.cuda.synchronize(); _tick("round_" + str(mode), time.perf_counter() - t)
            return out
        finally:
            if skip:
                _unskip_draft(self)
            if short:
                _short.leave(self)
            if _CPROF and short:
                _cprof_round(False)

    def apply(*, next_token_logits, sampling_info, draft_token_num):
        if sampling_info is None or not sampling_info.has_custom_logit_processor or _worker is None:
            return orig_apply(next_token_logits=next_token_logits, sampling_info=sampling_info,
                              draft_token_num=draft_token_num)  # fmt: skip
        drafts = _worker._draft_block_tokens_buf[: len(sampling_info)]
        if _TIMING:
            torch.cuda.synchronize(); t = time.perf_counter()
        if _worker._omni_tail_ok and _plain_sampling(sampling_info) and len(sampling_info.custom_logit_processor) == 1:
            import dflash_tail_graph

            entry = next(iter(sampling_info.custom_logit_processor.values()))
            base = [sampling_info.custom_params[i] for i in entry.rows]
            if not all(_host_t1(p) for p in base):
                base = None
            res = None if base is None else dflash_tail_graph.run(next_token_logits, entry, base, drafts,
                                                                    int(draft_token_num))
            if res is not None:  # chain + sample + accept done: _accept_block returns it
                _worker._omni_tail = res
                if _TIMING:
                    torch.cuda.synchronize(); _tick("tail_graph", time.perf_counter() - t)
                return
        _chain(next_token_logits, sampling_info, drafts, int(draft_token_num))
        if _TIMING:
            torch.cuda.synchronize(); _tick("chain", time.perf_counter() - t)
        sampling_info.has_custom_logit_processor = False  # the rest (penalties, bias, masks) as upstream
        try:
            orig_apply(next_token_logits=next_token_logits, sampling_info=sampling_info,
                       draft_token_num=draft_token_num)  # fmt: skip
        finally:
            sampling_info.has_custom_logit_processor = True

    orig_accept = cls._accept_block

    def _accept_block(self, **kw):
        res, self._omni_tail = getattr(self, "_omni_tail", None), None
        if res is not None:
            return (*res, None)
        if _LIGHT_ACCEPT and os.environ.get("DFLASH_GREEDY_DRAFTS", "1") == "1":
            # greedy (one-hot q) drafts: speculative sampling == "sample x ~ p, accept while x == draft" (accept
            # with p(d), else x ~ p without d), without the selector path's dense [bs, B-1, vocab] q per round
            self._selector_sample = None
        return orig_accept(self, **kw)

    cls._accept_block = _accept_block
    if os.environ.get("ORA_RL_STATS"):
        from ora.rl.online.audit import observe
        forward_batch_generation = observe(forward_batch_generation, _action_only, _short, module)
    cls.forward_batch_generation = forward_batch_generation
    if os.environ.get("DFLASH_APPEND_GRAPH", "1") == "1":
        _graph_append(cls)
    if _TIMING:  # synchronized section timers
        _time_wrap(cls, ("_accept_block", "_update_target_mamba_state_after_verify",
                         "_append_target_hidden_to_draft_kv_by_loc", "_make_next_draft_input_decode"))
        _time_wrap(module.DFlashVerifyInput, ("prepare_for_verify",))
        from sglang.srt.managers import tp_worker as _tpw
        _time_wrap(_tpw.TpModelWorker, ("forward_batch_generation",))
    if _PROF:  # named ranges for the round profile
        _rf_wrap(cls, ("_accept_block", "_update_target_mamba_state_after_verify",
                       "_append_target_hidden_to_draft_kv_by_loc", "_make_next_draft_input_decode"))
        _rf_wrap(module.DFlashVerifyInput, ("prepare_for_verify",))
    if _PROF:
        from torch.profiler import record_function
        _apply = apply

        def apply(**k):
            with record_function("rf.apply"):
                return _apply(**k)

        from sglang.srt.managers import tp_worker
        _rf_wrap(tp_worker.TpModelWorker, ("forward_batch_generation",))
    module.apply_dflash_verify_logits_adjustments = apply
