"""Capture SGLang target heads without top-k filtering the policy."""

import torch

K = 32


def install(routes, events):
    # Both DFlash verify and prefill request SGLang's native output_top_logprobs.
    # For prefill, the stock sampler may compute log(softmax(x)) and underflow.
    # Use the FP32 log_softmax of the actual Gumbel draw logits just like draw's
    # sampled-token score. The processor already applied the protocol and T.
    from sglang.srt.layers import logprob_processor

    original = logprob_processor.get_top_logprobs_raw

    def measured(logprobs, top_logprobs_nums, *args, **kwargs):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        if routes:
            logprobs = routes[0].log_softmax(-1)
        result = original(logprobs, top_logprobs_nums, *args, **kwargs)
        end.record()
        events.append((begin, end, logprobs.shape[0]))
        return result

    logprob_processor.get_top_logprobs_raw = measured


def check_logits(x, output):
    # Check the actual top-k payload against the masked draw logits before
    # DFlash trims rejected draft slots. Singleton supports have -inf padding.
    indices = torch.stack(output.next_token_top_logprobs_idx).long()
    values = torch.stack(output.next_token_top_logprobs_val).float()
    x = x.reshape(-1, x.shape[-1])
    if indices.shape != (len(x), K) or values.shape != indices.shape:
        raise RuntimeError("Wrong SGLang top-k shape")
    y = x.gather(1, indices)
    expected = y - x.logsumexp(-1, keepdim=True)
    valid = torch.isfinite(expected)
    err = torch.where(valid, (values - expected).abs(), (values > -1e20).float())
    return err.max()


def decode(meta, ids, chosen):
    rows = meta.get("output_top_logprobs")
    if rows is None or len(rows) != len(ids) or any(len(row) != K for row in rows):
        raise ValueError("Missing or misaligned sampler top-k")
    idx = torch.tensor([[entry[1] for entry in row] for row in rows], dtype=torch.long)
    q = torch.tensor([[entry[0] for entry in row] for row in rows], dtype=torch.float32)
    # SGLang clamps -inf to the finite dtype minimum in speculative verification.
    valid = q > -1e20
    if (
        q.isnan().any()
        or (q > 1e-5).any()
        or (q[:, 1:] > q[:, :-1]).any()
        or (idx.sort(1).values.diff(dim=1) == 0).any()
        or (q.exp().sum(1) > 1.0001).any()
    ):
        raise ValueError("Invalid sampler head")
    match = idx == torch.as_tensor(ids)[:, None]
    delta = q - torch.as_tensor(chosen)[:, None]
    if (match & (delta.abs() > 1e-4)).any() or ((~match.any(1)) & (delta[:, -1] < -1e-4)).any():
        raise ValueError("Head and actual sample disagree")
    return dict(ids=idx, logp=q, width=valid.sum(1))
