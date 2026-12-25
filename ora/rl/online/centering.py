"""Bypass REINFORCE with a sampler-head control variate.

Implements the top-k score centering rule described in Fast-RUA's verl patch
0011. Unlike the PEAR default, use token-level truncated IS for both terms.
"""

from argparse import Namespace

import torch
from miles.backends.training_utils.loss.hub.corrections import truncated_importance_sampling

CAP = 2.0


def correction(train, sampler, cap=CAP):
    """Use full-support log probs, never a softmax over just the k entries."""
    if train.ndim != 2 or sampler.shape != train.shape:
        raise ValueError("Expected matching [decisions, k] heads")
    train = train.float()
    with torch.no_grad():
        p, q = train.exp(), sampler.float().exp()
        pm, qm = p.sum(1), q.sum(1)
        rho = (1 - qm).clamp_min(1e-6) / (1 - pm).clamp_min(1e-6)
        if cap is None:
            alpha, weighted_q = rho, q
        else:
            alpha = rho * rho.reciprocal().clamp_max(cap)
            weighted_q = q * (train - sampler.float()).exp().clamp_max(cap)
        residual = weighted_q - alpha[:, None] * p
    return (residual * train).sum(1), qm, pm, alpha


def reinforce(current, behavior, train_head, sampler_head, advantage, denominator):
    # The ratio is a coefficient. Differentiating it would introduce an
    # extra score term. Only the sampled log p and the head log p carry grad.
    centered, q, p, alpha = correction(train_head, sampler_head)
    if current.shape != behavior.shape or centered.shape != current.shape:
        raise ValueError("Decision length mismatch")
    if not torch.isfinite(centered).all() or torch.maximum(q, p).max() > 1.0001:
        raise ValueError("Invalid head or probability mass")
    sampled, diag = truncated_importance_sampling(
        Namespace(tis_clip_low=0.0, tis_clip=CAP), pg_loss=-advantage * current, log_ratio=(current - behavior).detach()
    )
    return (sampled + advantage * centered).sum() / denominator, dict(
        tis_clip=diag["tis_clipfrac"].mean().item(),
        sc_correction=centered.detach().mean().item(),
        q_mass=q.mean().item(),
        p_mass=p.mean().item(),
        alpha=alpha.mean().item(),
    )
