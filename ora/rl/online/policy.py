"""Chronological replay of the Qwen3.5 language policy. No LM hidden states are reused."""

import json

import torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextConfig,
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
    apply_rotary_pos_emb,
)


class W8A8(torch.autograd.Function):
    """SGLang per-row W8A8 forward, BF16 straight-through derivatives."""

    @staticmethod
    def forward(ctx, x, w):
        from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
        from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

        ctx.save_for_backward(x, w)
        packed, scale = per_token_group_quant_fp8(w.contiguous(), w.size(1))
        return apply_fp8_linear(x.contiguous(), packed.t(), scale, use_per_token_if_dynamic=True)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        return g @ w, g.flatten(0, -2).T @ x.flatten(0, -2)


def linear(module, x):
    if getattr(module, "use_bf16", False):
        return F.linear(x, module.weight)
    return W8A8.apply(x, module.weight)


def attend(attn, x, rot, segments):
    d = attn.head_dim
    shape = (1, x.size(1), -1, d)
    q, gate = linear(attn.q_proj, x).view(1, x.size(1), -1, d * 2).chunk(2, -1)
    q = attn.q_norm(q).transpose(1, 2)
    k = attn.k_norm(linear(attn.k_proj, x).view(shape)).transpose(1, 2)
    v = linear(attn.v_proj, x).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rot)
    outputs = []
    kept_k = []
    kept_v = []
    for lo, hi, keep in segments:
        current_k = k[:, :, lo:hi]
        current_v = v[:, :, lo:hi]
        keys = torch.cat([*kept_k, current_k], 2)
        values = torch.cat([*kept_v, current_v], 2)
        # Lower-right causal means every query sees the entire persistent prefix
        # and only earlier tokens within its own observation + response.
        bias = causal_lower_right(hi - lo, keys.size(2))
        out = F.scaled_dot_product_attention(q[:, :, lo:hi], keys, values, attn_mask=bias, enable_gqa=True)
        outputs.append(out)
        if keep:
            kept_k.append(current_k)
            kept_v.append(current_v)
    value = torch.cat(outputs, 2).transpose(1, 2)
    return linear(attn.o_proj, (value * gate.sigmoid()).flatten(2))


def recurrent(m, x):
    # One unbroken convolution and GDN recurrence, including every evicted turn.
    b, n, _ = x.shape
    y = linear(m.in_proj_qkv, x)
    # A depthwise convolution with four taps. Avoid a large contiguous NCHW copy.
    y = F.silu(F.conv1d(y.transpose(1, 2), m.conv1d.weight, padding=3, groups=y.size(-1))[:, :, :n]).transpose(1, 2)
    q, k, v = y.split((m.key_dim, m.key_dim, m.value_dim), -1)
    q = q.view(b, n, -1, m.head_k_dim).repeat_interleave(2, 2)
    k = k.view(b, n, -1, m.head_k_dim).repeat_interleave(2, 2)
    v = v.reshape(b, n, -1, m.head_v_dim)
    beta = linear(m.in_proj_b, x).sigmoid()
    g = -m.A_log.float().exp() * F.softplus(linear(m.in_proj_a, x).float() + m.dt_bias)
    out, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    z = linear(m.in_proj_z, x).reshape(-1, m.head_v_dim)
    value = m.norm(out.reshape(-1, m.head_v_dim), z).reshape(b, n, -1)
    return linear(m.out_proj, value)


class LanguagePolicy(nn.Module):
    def __init__(self, model_dir, device="cuda", *, bf16=False):
        super().__init__()
        config = Qwen3_5TextConfig(**json.loads((model_dir / "config.json").read_text())["text_config"])
        with torch.device("meta"):
            self.net = Qwen3_5TextModel(config)
            self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.net.rotary_emb = Qwen3_5TextRotaryEmbedding(config, device=device)
        with safe_open(model_dir / "model.safetensors", framework="pt") as f:
            prefix = "model.language_model."
            state = {k[len(prefix) :]: f.get_tensor(k).to(device) for k in f.keys() if k.startswith(prefix)}
            self.net.load_state_dict(state, strict=True, assign=True)
            self.head.weight = nn.Parameter(f.get_tensor("lm_head.weight").to(device))
        if bf16:
            for layer in self.net.modules():
                if isinstance(layer, nn.Linear):
                    layer.use_bf16 = True
        self.count = sum(p.numel() for p in self.parameters())
        print("language policy", self.count, "parameters", flush=True)

    def forward(self, ids, positions, visual, segments, decision):
        x = self.net.embed_tokens(ids)
        if visual is not None:
            indices, features = visual
            x = x.index_copy(1, indices, features.unsqueeze(0))
        rot = self.net.rotary_emb(x, positions)

        def run(x, layers):
            for block in layers:
                h = block.input_layernorm(x)
                if block.block_type == "linear_attention":
                    x = x + recurrent(block.linear_attn, h)
                else:
                    x = x + attend(block.self_attn, h, rot, segments)
                h = block.post_attention_layernorm(x)
                m = block.mlp
                x = x + linear(m.down_proj, F.silu(linear(m.gate_proj, h)) * linear(m.up_proj, h))
            return x

        for i in range(0, len(self.net.layers)):
            layers = self.net.layers[i : i + 1]
            if torch.is_grad_enabled():
                with torch.autograd.graph.save_on_cpu(pin_memory=True):
                    x = checkpoint(run, x, layers, use_reentrant=True, preserve_rng_state=False)
            else:
                x = run(x, layers)
        return self.net.norm(x.index_select(1, decision))[0]
