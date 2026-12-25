"""Single-TP exact-match sampling for deterministic DFlash proposals.

Only used in the isolated RL scheduler. RNG keys do not include the worker id,
scheduler batch index or the random UUID used for SGLang session ownership.
"""

import os

import torch


def draw(logits, requests):
    rows = logits.float().reshape(len(requests), -1, logits.shape[-1])
    noise = torch.empty_like(rows)
    for row, req in zip(noise, requests, strict=True):
        seed = int(req.rid.split("-")[1])
        turn = int(req.rid.rsplit(":", 1)[1])
        position = len(req.output_ids)
        if not 0 <= seed < 2**32 or not 0 <= turn < 65536 or position >= 65536:
            raise ValueError("Invalid policy RNG coordinates")
        # Seed each speculative round separately. A rejected suffix consumes no
        # random numbers from the next round or any other trajectory.
        import hashlib

        key = hashlib.blake2b(f"{seed}/{turn}/{position}".encode(), digest_size=8).digest()
        gen = torch.Generator(device=logits.device).manual_seed(int.from_bytes(key, "little"))
        row.exponential_(generator=gen)
    choices = (rows - noise.log_()).argmax(-1)
    if os.environ.get("ORA_FORCE_TOKENS"):
        # Change the chosen ids only, never the logits used by compute_spec_logprobs.
        import json
        from pathlib import Path

        if not hasattr(draw, "forced"):
            draw.forced = json.loads(Path(os.environ["ORA_FORCE_TOKENS"]).read_text())
        for req, out in zip(requests, choices, strict=True):
            seq = draw.forced[req.rid.split("-")[1]][int(req.rid.rsplit(":", 1)[1])]
            offset = len(req.output_ids)
            ids = seq[offset : offset + out.numel()]
            if not ids:
                raise RuntimeError("Beyond recorded token stream")
            if os.getenv("ORA_SCORE_TAP"):
                from .tap import dump

                if len(requests) != 1:
                    raise ValueError("Only single-session replay can collect taps")
                dump(req, rows[0], offset, ids)
            out[: len(ids)] = torch.as_tensor(ids, device=out.device)
    return choices


def install(module):
    if os.environ.get("DFLASH_GREEDY_DRAFTS") != "1" or os.environ.get("DFLASH_LIGHT_ACCEPT") != "1":
        raise RuntimeError("Independent sampling requires greedy draft proposals")
    cls = module.DFlashWorkerV2
    accept = cls._accept_block

    def sampled(self, **kw):
        reqs = getattr(self, "_rl_requests", None)
        if reqs:
            if kw.get("target_predict") is not None or kw["bs"] != len(reqs):
                raise RuntimeError("Unexpected deferred projection or padding")
            kw["target_predict"] = draw(kw["next_token_logits"], reqs)
            # Greedy proposals are a point mass. Accept if a target draw
            # matches the proposal, otherwise emit that draw as the bonus.
            self._selector_sample = None
        return accept(self, **kw)

    cls._accept_block = sampled
