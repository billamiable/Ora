"""Opt-in diagnostics for an isolated, single-client forced replay."""

import os
from pathlib import Path

import torch

_buffer = None


def install(cls):
    original = cls._compute_lm_head

    def lm(self, hidden_states, lm_head, *a, **kw):
        global _buffer
        if _buffer is None:
            _buffer = hidden_states.new_empty((16, hidden_states.size(-1)))
        n = min(len(hidden_states), 16)
        _buffer[:n].copy_(hidden_states[:n])
        return original(self, hidden_states, lm_head, *a, **kw)

    cls._compute_lm_head = lm


def dump(req, rows, offset, ids):
    if not ids:
        return
    folder = Path(os.environ["ORA_SCORE_TAP"])
    folder.mkdir(exist_ok=True)
    name = f"{req.rid.split('-')[1]}-{req.rid.rsplit(':', 1)[1]}-{offset}.pt"
    x = rows[: len(ids)].float()
    target = torch.as_tensor(ids, device=x.device)
    legal = torch.isfinite(x)
    out = dict(
        hidden=_buffer[: len(ids)].cpu(),
        logp=x.log_softmax(-1).gather(-1, target[:, None])[:, 0].cpu(),
        cardinality=legal.sum(-1).cpu(),
        support=torch.nonzero(legal[0]).flatten().cpu() if legal[0].sum().item() < 10000 else None,
        prefix=list(req.output_ids),
    )
    torch.save(out, folder / name)
