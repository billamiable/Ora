"""Action-only verify rounds project only the tokens an action row can emit (lm_head sub-vocabulary).

In an action turn every verify row samples from an action slot's codes or the forced suffix (<|im_end|>, "\n",
terminal, guard terminal): serve.py exports that union as OMNI_ACTION_VOCAB. The full bf16 lm_head (252k x 4096,
~2 GB read per round, ~0.45 ms) is replaced in the short-block verify graph by `hidden @ W[U].T` scattered into a
-inf row: the protocol mask sets every other column to -inf anyway, so the masked logits the chain, sampler and
accept see are the same values (same dot products; at most last-bit differences from the GEMM kernel choice, as
between batch sizes). Text and mixed rounds keep the full head. Disable with OMNI_ACTION_HEAD=0.
"""
import os
import types

import torch



def enabled():  # read when the graphs are captured (serve.py sets the vocabulary before the engine starts)
    return os.environ.get("OMNI_ACTION_HEAD", "1") == "1" and bool(os.environ.get("OMNI_ACTION_VOCAB"))

_active = [None]  # ids tensor while the short verify graph is captured
_sub = {}  # (weight data_ptr, device) -> (ids, W[ids])
_ids = {}  # device -> ids: the captured graph's index_copy_ reads this storage on every replay, so it lives forever
# (a capture-scoped tensor was freed after capture; replays then read reused memory: wrong columns, then the
# "index_copy_(): index out of bounds" device assert that killed DFLASH engines under load)


def ids(device):
    key = str(torch.device(device))
    if key not in _ids:
        _ids[key] = torch.tensor(sorted({int(t) for t in os.environ["OMNI_ACTION_VOCAB"].split(",") if t}), device=device)
    return _ids[key]


class capture:
    """Context: lm_head calls inside compute the action sub-vocabulary."""

    def __init__(self, device):
        self.ids = ids(device) if enabled() else None

    def __enter__(self):
        _active[0] = self.ids

    def __exit__(self, *exc):
        _active[0] = None


def install(module):
    """sglang.srt.layers.logits_processor: restricted lm_head while `capture` is active."""
    cls = module.LogitsProcessor
    orig = cls._compute_lm_head

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        sel = _active[0]
        w = getattr(lm_head, "weight", None)
        if (sel is None or embedding_bias is not None or w is None or hasattr(lm_head, "set_lora")
                or getattr(lm_head, "quant_method", None) is not None and module.should_apply_lm_head_quant_method(
                    lm_head, lm_head.quant_method)):
            return orig(self, hidden_states, lm_head, embedding_bias, out=out)
        key = (w.data_ptr(), w.device)
        if key not in _sub:
            _sub[key] = w.index_select(0, sel.to(w.device)).contiguous()
        head = types.SimpleNamespace(weight=_sub[key])  # same dtype path as the full head
        part = orig(self, hidden_states, head, None, out=None)
        full = out if out is not None and out.dtype == part.dtype and out.shape == (part.shape[0], w.shape[0]) else \
            torch.empty((part.shape[0], w.shape[0]), dtype=part.dtype, device=part.device)
        full.fill_(-torch.inf)
        full.index_copy_(1, sel.to(part.device), part)
        return full

    cls._compute_lm_head = _compute_lm_head
    if os.environ.get("ORA_SCORE_TAP"):
        from ora.rl.online.tap import install
        install(cls)
