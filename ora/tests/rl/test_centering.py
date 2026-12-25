"""Head transport, full-normalization, tail and detached gradient contracts."""

from types import SimpleNamespace

import pytest
import torch

from ora.rl.online import centering, heads, replay


@pytest.mark.parametrize("cap", [None, 2.0])
@pytest.mark.parametrize("k", [3, 7])
def test_centered_gradient_including_tail(cap, k):
    # With only a head, the reference uses a tail proportional to p.
    z = torch.tensor([[3.0, 1.0, 0.0, -1.0, 1.0, 0.0, -2.0]], requires_grad=True)
    logp = z.log_softmax(-1)
    logq = torch.tensor([[0.0, 1.0, 3.0, 0.0, -1.0, 2.0, -1.0]]).log_softmax(-1).requires_grad_()
    qh, idx = logq.topk(k)
    ph = logp.gather(1, idx)
    term, qm, pm, alpha = centering.correction(ph, qh, cap)
    with torch.no_grad():
        p = logp.exp()
        ratio = (1 - qm).clamp_min(1e-6) / (1 - pm).clamp_min(1e-6)
        q = (ratio[:, None] * p).scatter(1, idx, qh.exp())
        weighted = q if cap is None else torch.minimum(p, q * cap)
    expected = (weighted * logp).sum()
    actual, grad_q = torch.autograd.grad(term.sum(), (z, logq), retain_graph=True, allow_unused=True)
    assert grad_q is None and not alpha.requires_grad
    torch.testing.assert_close(actual, torch.autograd.grad(expected, z)[0], atol=1e-6, rtol=1e-5)
    if k == 3:
        assert abs(alpha.item() - 1) > 0.01


def test_tis_sign_and_sample_outside_head():
    # Sample id 2 falls outside the top 2. Both sample and head ratios clip.
    p = torch.tensor([[0.8, 0.01, 0.19]]).log().requires_grad_()
    q = torch.tensor([[0.32, 0.62, 0.06]]).log().requires_grad_()
    loss, _ = centering.reinforce(p[:, 2], q[:, 2], p[:, :2], q[:, :2], -0.5, 4)
    alpha = 2 * 0.06 / 0.19
    expected = -0.5 / 4 * torch.tensor([[0.64 - alpha * 0.8, 0.01 - alpha * 0.01, -2.0]])
    torch.testing.assert_close(loss, (expected * p).sum())
    loss.backward()
    torch.testing.assert_close(p.grad, expected)
    assert q.grad is None
    x = p.detach()[:, :2]
    torch.testing.assert_close(centering.correction(x, x)[0], torch.zeros(1))


def test_native_response():
    logp = torch.arange(35, dtype=torch.float32).neg().log_softmax(0)
    entries = [(logp[i].item(), i, None) for i in range(heads.K)]
    m = dict(output_top_logprobs=[entries])
    h = heads.decode(m, [33], [logp[33].item()])
    assert h["ids"][0, -1] == 31 and h["width"].item() == heads.K
    with pytest.raises(ValueError):
        heads.decode(m, [3], [0.0])
    with pytest.raises(ValueError):
        heads.decode({}, [3], [0.0])
    with pytest.raises(ValueError):
        heads.decode(dict(output_top_logprobs=[entries[:4]]), [3], [0.0])


def test_projection_matches_full_support():
    start = 248080
    stop = start + 40
    protocol = dict(
        action_schedule=[list(range(start, stop))] * 5,
        think_token_id=12,
        text_vocabulary_size=start,
        done_token_id=stop,
    )
    b = SimpleNamespace(
        types=["text", "route", "action", "route"],
        protocol=protocol,
        targets=torch.tensor([stop, 12, start + 36, stop]),
        config=dict(text_temperature=0.65, temperature=0.25),
        head_ids=torch.tensor(
            [
                list(range(32)),
                [12, stop] + list(range(start, start + 30)),
                list(range(start, start + 32)),
                list(range(start, start + 32)),
            ]
        ),
    )
    torch.manual_seed(51)
    head = torch.nn.Linear(2, stop + 1, bias=False)
    h = torch.randn(4, 2, requires_grad=True)
    sampled, head_p = replay.project(head, h, b)
    scores = torch.cat((sampled[:, None], head_p), 1)
    logits = head(h)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[0, :start] = True
    mask[0, 248055] = False
    mask[0, stop] = True
    mask[1:, start:stop] = True
    mask[[1, 3], 12] = mask[[1, 3], stop] = True
    full = (logits.masked_fill(~mask, -torch.inf) / torch.tensor([0.65, 0.25, 0.25, 0.25])[:, None]).log_softmax(-1)
    ref = full.gather(1, torch.cat((b.targets[:, None], b.head_ids), 1))
    torch.testing.assert_close(scores, ref, atol=1e-5, rtol=1e-5)
    coeff = torch.randn_like(ref)
    (scores * coeff).sum().backward()
    grad = h.grad.clone()
    h.grad = None
    (ref * coeff).sum().backward()
    torch.testing.assert_close(h.grad, grad, atol=1e-4, rtol=1e-4)
    b.head_ids[2, 0] = 12
    with pytest.raises(ValueError):
        replay.project(head, h, b)
