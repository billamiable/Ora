"""DFLASH verify logit chain for serve.FastProtocolProcessor on the GPU (no host sync, no per-row Python).

Verify row j of request i predicts slot len(out) + j with prefix out + drafts[i, 1..j]. The Python chain had to
pull the drafts to the host (`.tolist()`: blocks on the verify forward) and call the processor once per row, ~7-9 ms
per round with the GPU idle. Here the per-request host facts (protocol state of the committed prefix, sampling,
repeat guard) go up in one pinned copy and every row's support row, temperature, top-k, repeat guard, terminal side
channel and post-stop rejection are computed from the drafts on the device, with the processor's own supports table
(builtins._omni_protocol_cache, built by its first call on the route token). Requests it does not cover (no
`__req__`, unknown params, empty output) return False and the caller keeps the Python chain for the whole batch.
"""
import builtins
import os

import torch

# TRT parity (with serve.py's processor fix): a non-fired guard row is p conditioned on token != prev
_GUARD_V2 = os.environ.get("DFLASH_GUARD_V2", "1") == "1"

_KNOWN = {"one_model_protocol", "sampling", "suffix", "force", "chat", "guard", "sample_route", "__req__"}
_state = {}  # device -> bool tensor [pool slots]: repeat guard fired on the committed path of the current turn


def _fired_state(device, need):
    t = _state.get(device)
    if t is None or t.numel() < need:
        n = max(_SLOTS, 1 << (need - 1).bit_length())
        new = torch.zeros(n, dtype=torch.bool, device=device)
        if t is not None:
            new[: t.numel()] = t
        _state[device] = t = new
    return t


_onehots = {}


def _onehot(L, tok):
    """Cached [1, V] row: 0 at tok, -inf elsewhere (no host->device copy inside a graph capture)."""
    k = (L.device, L.dtype, L.shape[-1], tok)
    t = _onehots.get(k)
    if t is None:
        t = _onehots[k] = torch.full((1, L.shape[-1]), -torch.inf, dtype=L.dtype, device=L.device)
        t[0, tok] = 0.0
    return t


_next_slot = [0]
_SLOTS = 4096


def _slot(req):
    """Stable per-request index into the fired-guard state (reset at each turn's first verify)."""
    b = getattr(req, "_req", req)
    s = getattr(b, "_omni_gslot", None)
    if s is None:
        s = b._omni_gslot = _next_slot[0] % _SLOTS
        _next_slot[0] += 1
    return s


class Prep:
    """Host facts of one verify round (one processor entry): flat numbers for the pinned copy + shape keys."""
    __slots__ = ("vals", "R", "P", "NS", "kmax", "kmin", "any_guard", "proto", "maxslot")


def prepare(base, device, V):
    """Per-request host facts, or None when the Python chain must run (unknown params, no ``__req__``, ...)."""
    cache = builtins.__dict__.get("_omni_protocol_cache", {})
    proto = None
    host = []  # per request: 20 numbers + guard previous tokens
    reqs, stop_rows = [], []
    for p in base:
        if not isinstance(p, dict) or not set(p) <= _KNOWN or p.get("__req__") is None:
            return None
        key = p["one_model_protocol"]
        e = cache.get((key, device, V))
        if e is None or (proto is not None and e is not proto):
            return None
        proto = e
        req = p["__req__"]
        out = list(req.output_ids)
        if not out:
            return None
        table, think, stop, n, terminal_b = e
        text_t, text_k, action_t, action_k = p["sampling"]
        force, guard = p.get("force"), p.get("guard")
        action = out[0] != think and out[0] != force
        s0 = len(out)
        t_inv = lambda t: 1.0 / t if t > 0 else 1.0
        tk = lambda t, k: (k if k > 0 else 0) if t > 0 else 1
        g, hm, term_host = -1, 0, 0
        prev = []
        if action and guard is not None:
            g, prev = int(guard[0]), list(guard[1:])
            hm = int(s0 <= g and out == prev[:s0])
            if g == 0:  # route-level guard ran on the host (processor) at the prefill: its memo is the truth
                b = getattr(req, "_req", req)
                term_host = int(bool(getattr(b, "_omni_guard", {}).get((), False)))
        stops = list(req.get_stop_token_ids() or ())
        cap = getattr(getattr(req, "sampling_params", None), "max_new_tokens", None)
        host.append([int(action), s0, out[-1], out[-2] if s0 > 1 else -1, (n + 4) if p.get("chat") else 1,
                     t_inv(text_t), tk(text_t, text_k), t_inv(action_t), tk(action_t, action_k), g, hm, term_host,
                     _slot(req), int(s0 == 1), 0, 0, 0, 0, cap if cap else 1 << 30, 0])  # fmt: skip
        reqs.append(prev)
        stop_rows.append(stops)
    table, think, stop, n, terminal_b = proto
    R, P = len(host), n + 4
    gp = [prev[:P] + [-2] * (P - len(prev[:P])) for prev in reqs]
    kmax = max(max(h[6], h[8]) for h in host)
    any_guard = any(h[0] and h[9] > 0 for h in host)
    NS = max(1, max(len(r) for r in stop_rows))
    sp = [r + [-1] * (NS - len(r)) for r in stop_rows]
    r = Prep()
    r.vals = [v for h in host for v in h] + [v for g_ in gp for v in g_] + [v for s_ in sp for v in s_]
    r.R, r.P, r.NS, r.kmax, r.any_guard, r.proto = R, P, NS, kmax, any_guard, proto
    r.maxslot = max(int(h[12]) for h in host)
    r.kmin = min(min(h[6], h[8]) for h in host)
    return r


def chain(logits, entry, base, drafts, rows, idx, block, rand=torch.rand):
    """In place on logits [bs*block, V]; returns False (logits untouched) when the Python chain must run."""
    prep = prepare(base, logits.device, logits.shape[-1])
    if prep is None:
        return False
    dev = torch.tensor(prep.vals, dtype=torch.float64).pin_memory().to(logits.device, non_blocking=True)
    L, flat = compute(logits, drafts, idx, dev, prep, block, rand)
    logits.index_copy_(0, flat, L.to(logits.dtype))
    return True


def _rows(drafts, idx, dev, prep, block):
    """Per verify row (request i, row j): support row, temperature, top-k and the repeat-guard / stop facts."""
    device = drafts.device
    R, P, NS = prep.R, prep.P, prep.NS
    table, think, stop, n, terminal_b = prep.proto
    B = block
    H = dev[: R * 20].view(R, 20)
    prevs = dev[R * 20 : R * (20 + P)].view(R, P).long()
    stops = dev[R * (20 + P) :].view(R, NS).long()
    cap = H[:, 18].long()  # max_new_tokens
    act = H[:, 0] > 0
    s0, l1, l2, trow = H[:, 1].long(), H[:, 2].long(), H[:, 3].long(), H[:, 4].long()
    g, hm, term_host, pool, reset = H[:, 9].long(), H[:, 10] > 0, H[:, 11] > 0, H[:, 12].long(), H[:, 13] > 0

    D = drafts.index_select(0, idx).long()  # [R, B], D[:, 0] = bonus = out[-1]
    j = torch.arange(B, device=device)
    # the prefix stops growing after a request stop token (as the Python chain): those rows are rejected anyway
    isstop = (D[:, 1:, None] == stops[:, None, :]).any(-1)  # draft m (1..B-1) is a stop
    first = torch.where(isstop.any(1), isstop.long().argmax(1) + 1, B)  # first stop draft index, B if none
    jf = torch.minimum(j[None, :], first[:, None])  # prefix length beyond out
    s = s0[:, None] + jf  # slot predicted by row j
    row_a = (1 + s).clamp(max=n + 3)
    e = torch.cat([l2[:, None], l1[:, None], D[:, 1:]], 1)  # e[m + 1] = prefix token m (m = 0: out[-1])
    pl = jf + 1
    last, last2 = e.gather(1, pl), e.gather(1, pl - 1)
    row_t = torch.where(last == stop, n + 2, torch.where(last2 == stop, n + 3, trow[:, None]))
    forced_t = (row_t == n + 2) | (row_t == n + 3)
    row = torch.where(act[:, None], row_a, row_t)
    inv_t = torch.where(act[:, None], H[:, 7:8], torch.where(forced_t, 1.0, H[:, 5:6])).float()
    k = torch.where(act[:, None], H[:, 8:9], torch.where(forced_t, 1.0, H[:, 6:7])).long()
    flat = (idx.long()[:, None] * B + j).flatten()

    # repeat guard (TRT): at slot g with prefix == previous action prefix, resample when the candidate equals the
    # previous token, with probability p(previous token) under the tempered, masked distribution
    gi = (g >= 0) & act
    eq = D[:, 1:] == prevs.gather(1, (s0[:, None] + j[: B - 1]).clamp(max=P - 1))  # draft m+1 vs prev[s0 + m]
    eq = eq & (j[None, 1:] <= first[:, None])  # a frozen prefix (after a stop) stops matching
    dm = torch.cat([torch.ones_like(eq[:, :1]), eq.long().cumprod(1).bool()], 1)  # drafts[1..j] match
    grow = gi[:, None] & (s == g[:, None]) & hm[:, None] & dm  # [R, B]
    ptok = prevs.gather(1, g.clamp(min=0, max=P - 1)[:, None]).expand(R, B)  # guard[1 + g]
    return locals()


def _ends(r, fired, prep):
    """Commit the fired-guard memo (once per round) and return the rows forced to the terminal_b side channel and
    the rows whose draft must be rejected (prefix already ends the request), as [R, B] masks."""
    R, B, g, s0, gi, s, j = r["R"], r["B"], r["g"], r["s0"], r["gi"], r["s"], r["j"]
    n = r["n"]
    st = _fired_state(s0.device, 1 + prep.maxslot)
    jg = g - s0
    in_blk = gi & (jg >= 0) & (jg < B)
    fired_g = fired.gather(1, jg.clamp(min=0, max=B - 1)[:, None])[:, 0] & in_blk
    prior = torch.where(r["reset"], torch.zeros_like(r["reset"]), st.index_select(0, r["pool"]))
    committed = torch.where(in_blk, fired_g, prior)
    st.index_copy_(0, r["pool"], torch.where(gi & (g > 0), committed, prior))
    path_fired = torch.where(g[:, None] == 0, r["term_host"][:, None],
                             torch.where(in_blk[:, None], fired_g[:, None] & (j > jg[:, None]), prior[:, None]))
    # terminal side channel: a fired guard ends the turn on terminal_b instead of the terminal token
    term = gi[:, None] & (s == n + 2) & path_fired
    # post-stop / post-length rejection: a row whose prefix already ends the request must reject its draft (see
    # dflash_serving_patches._reject_after_stop); max_new_tokens outputs end it too (FINISH_LENGTH)
    isstop = r["isstop"]
    dead = torch.cat([torch.zeros_like(isstop[:, :1]), isstop.long().cumsum(1).bool()], 1)  # [R, B]
    dead |= (s0[:, None] + j[None, :]) >= r["cap"][:, None]
    dead[:, B - 1] = False  # the last row has no draft (its sample is the unforwarded bonus)
    D = r["D"]
    nxt = torch.cat([D[:, 1:], D[:, :1]], 1)
    return term, dead, torch.where(nxt == 0, 1, 0)  # dead rows sample a token != their draft


def compute(logits, drafts, idx, dev, prep, block, rand=torch.rand):
    """Device part of the chain: final verify logits L [R*block, V] of rows ``flat`` (graph-capturable: no host
    reads, shapes fixed by ``prep``'s keys)."""
    r = _rows(drafts, idx, dev, prep, block)
    R, B, kmax, any_guard = prep.R, block, prep.kmax, prep.any_guard
    table, terminal_b = prep.proto[0], prep.proto[4]
    row, inv_t, k, flat, grow, ptok = r["row"], r["inv_t"], r["k"], r["flat"], r["grow"], r["ptok"]
    L = logits.index_select(0, flat)
    L.masked_fill_(table.index_select(0, row.flatten()), -torch.inf).mul_(inv_t.flatten()[:, None].to(L.dtype))

    def topk_rows(X):
        if kmax <= 0:
            return X
        thr = X.topk(kmax, dim=-1).values.gather(1, (k.flatten().clamp(min=1) - 1)[:, None])
        thr = torch.where(k.flatten()[:, None] > 0, thr, torch.full_like(thr, -torch.inf))
        return X.masked_fill(X < thr, -torch.inf)

    Lk = topk_rows(L)
    fired = torch.zeros_like(grow)
    if any_guard:  # p(previous token) after top-k (the processor's `sub`); replacement = top-k of pre minus that token
        p_prev = Lk.float().softmax(-1).gather(1, ptok.reshape(-1, 1).clamp(min=0)).view(R, B)
        fired = grow & (rand(R, B, device=logits.device) < p_prev)
        pt = ptok.reshape(-1, 1).clamp(min=0)
        alt = L.scatter(1, pt, -torch.inf)
        if _GUARD_V2:
            Lk = torch.where((grow & ~fired).flatten()[:, None], Lk.scatter(1, pt, -torch.inf), Lk)
        Lk = torch.where(fired.flatten()[:, None], topk_rows(alt), Lk)
    L = Lk
    term, dead, dtok = _ends(r, fired, prep)
    L = torch.where(term.flatten()[:, None], _onehot(L, terminal_b), L)
    one = torch.full_like(L, -torch.inf).scatter_(1, dtok.reshape(-1, 1), 0.0)
    return torch.where(dead.flatten()[:, None], one, L), flat


# ---- candidate sampler: one fused pass over the vocabulary instead of ~8 full-vocab torch passes ----------------
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

_SHIFT = 20  # vocab index bits in a packed (order-preserving value key << _SHIFT | index) candidate
_TILE = 4096


_SEG = 64  # vocabulary segment width of the max prefilter


@triton.jit
def _masked(L, l_stride, tab, t_stride, sel, inv_t, r, offs, V):
    m = offs < V
    x = tl.load(L + r.to(tl.int64) * l_stride + offs, mask=m, other=0.0).to(tl.float32)
    ban = tl.load(tab + tl.load(sel + r).to(tl.int64) * t_stride + offs, mask=m, other=1).to(tl.int32)
    return tl.where((ban != 0) | (offs >= V), float("-inf"), x * tl.load(inv_t + r))


@triton.jit
def _seg_max_kernel(L, l_stride, tab, t_stride, sel, inv_t, out, V, NSEG, BLOCK: tl.constexpr, SEG: tl.constexpr):
    """Max of every SEG-wide vocabulary segment of row r's support-masked tempered logits -> out[r, :NSEG]."""
    r = tl.program_id(0)
    t = tl.program_id(1)
    x = _masked(L, l_stride, tab, t_stride, sel, inv_t, r, t * BLOCK + tl.arange(0, BLOCK), V)
    mx = tl.max(tl.reshape(x, (BLOCK // SEG, SEG)), axis=1)
    so = t * (BLOCK // SEG) + tl.arange(0, BLOCK // SEG)
    tl.store(out + r.to(tl.int64) * NSEG + so, mx, mask=so < NSEG)


@triton.jit
def _seg_topk_kernel(L, l_stride, tab, t_stride, sel, inv_t, segs, out, V, C: tl.constexpr, SEG: tl.constexpr,
                     SHIFT: tl.constexpr):  # fmt: skip
    """Row r: top C (packed order-preserving value key << SHIFT | index) of the elements of its C chosen segments."""
    r = tl.program_id(0)
    sid = tl.load(segs + r.to(tl.int64) * C + tl.arange(0, C)).to(tl.int64)
    offs = tl.reshape(sid[:, None] * SEG + tl.arange(0, SEG)[None, :], (C * SEG,))
    x = _masked(L, l_stride, tab, t_stride, sel, inv_t, r, offs, V)
    b = x.to(tl.int32, bitcast=True).to(tl.int64)
    key = tl.where(b >= 0, b + 2147483648, -1 - b)  # monotone in x, in [0, 2^32)
    top = tl.topk((key << SHIFT) | offs, C)
    tl.store(out + r.to(tl.int64) * C + tl.arange(0, C), top)


def _candidates(logits, flat, sel, inv_t, table, C):
    """Top C (value desc) of every row's support-masked tempered logits: values [N, C] fp32, indices [N, C].
    Exact: the top C elements lie in the C segments with the largest maxima (each holds one of them, ties aside),
    so one streaming max pass + one C*SEG-element top-k per row replaces a full-vocabulary top-k."""
    N, V = flat.numel(), logits.shape[-1]
    rows = logits if N == logits.shape[0] else logits.index_select(0, flat)  # tail graph: flat = all rows
    nseg = triton.cdiv(V, _SEG)
    segmax = torch.empty(N, nseg, dtype=torch.float32, device=logits.device)
    args = (rows, rows.stride(0), table, table.stride(0), sel, inv_t)
    _seg_max_kernel[(N, triton.cdiv(V, _TILE))](*args, segmax, V, nseg, BLOCK=_TILE, SEG=_SEG, num_warps=8)
    segs = segmax.topk(min(C, nseg), dim=1).indices
    if segs.shape[1] < C:  # tiny vocabularies (tests): pad with segment 0 duplicates' -inf twins
        segs = torch.cat([segs, torch.full((N, C - segs.shape[1]), nseg, device=segs.device, dtype=segs.dtype)], 1)
    out = torch.empty(N, C, dtype=torch.int64, device=logits.device)
    _seg_topk_kernel[(N,)](*args, segs.contiguous(), out, V, C=C, SEG=_SEG, SHIFT=_SHIFT, num_warps=8)
    key = out >> _SHIFT
    b = torch.where(key >= 2147483648, key - 2147483648, -1 - key).to(torch.int32)
    return b.view(torch.float32), out & ((1 << _SHIFT) - 1)


def sample_ok(prep, V):
    """The candidate sampler covers this round: every row has a top-k (k > 0) that fits the candidate width."""
    return prep.kmin > 0 and prep.kmax + 16 <= 256 and V < (1 << _SHIFT)


def sample(logits, drafts, idx, dev, prep, block):
    """Sampled token of every verify row [R, B] with the law of ``compute``'s final logits (support mask,
    temperature, top-k with ties at the threshold, repeat guard, terminal side channel, dead rows), from the top
    candidates of one fused vocabulary pass. Graph-capturable."""
    r = _rows(drafts, idx, dev, prep, block)
    R, B = prep.R, block
    table, terminal_b = prep.proto[0], prep.proto[4]
    k = r["k"].flatten()
    C = max(32, 1 << (prep.kmax + 15).bit_length())  # >= kmax + 16: the guard's (k+1)-th and threshold ties
    v, ci = _candidates(logits, r["flat"], r["row"].flatten().to(torch.int32).contiguous(),
                        r["inv_t"].flatten().contiguous(), table.view(torch.uint8), C)  # fmt: skip
    fin = torch.isfinite(v)
    keep = (v >= v.gather(1, (k - 1).clamp(min=0)[:, None])) & fin  # top-k incl. ties at the k-th value
    fired = torch.zeros_like(r["grow"])
    if prep.any_guard:
        grow = r["grow"].flatten()
        isp = ci == r["ptok"].reshape(-1, 1)
        w = torch.where(keep, (v - v[:, :1]).exp(), torch.zeros_like(v))
        p_prev = ((w * isp).sum(1) / w.sum(1)).view(R, B)
        fired = r["grow"] & (torch.rand(R, B, device=v.device) < p_prev)
        npv = ~isp & fin
        rank = npv.long().cumsum(1)  # among candidates without the previous token
        pos = torch.where(rank >= k[:, None], 0, 1).sum(1).clamp(max=v.shape[1] - 1)  # first rank == k
        keep_f = npv & (v >= v.gather(1, pos[:, None]))
        f = fired.flatten()[:, None]
        keep = torch.where(f, keep_f, keep)
        if _GUARD_V2:
            keep = torch.where((grow[:, None] & ~f), keep & ~isp, keep)
    term, dead, dtok = _ends(r, fired, prep)
    z = torch.where(keep, v - torch.empty_like(v).exponential_().log_(), torch.full_like(v, -torch.inf))
    x = ci.gather(1, z.argmax(1, keepdim=True))[:, 0].view(R, B)
    x = torch.where(term, terminal_b, x)
    return torch.where(dead, dtok, x)
