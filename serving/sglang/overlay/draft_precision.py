"""Use SGLang's native per-channel W8A8 on DFlash2's six attention/MLP blocks and auxiliary projections."""

import os
import sys


def register(hooks):
    mode = os.environ.get("PLAYGROUND_PRECISION")
    if mode not in ("fp8", "bf16"):
        return

    def install(module, hook):
        if module in sys.modules:
            hook(sys.modules[module])
            return
        old = hooks.get(module)
        if old:

            def both(mod):
                old(mod)
                hook(mod)

            hooks[module] = both
        else:
            hooks[module] = hook

    def packed_fp8(cls):
        from ora.inference.packed_weights import expand_row_weights

        initialize = cls.__init__
        load_weights = cls.load_weights

        def init(self, config, *args, **kwargs):
            initialize(self, config, *args, **kwargs)
            self.ora_precision = getattr(config, "ora_precision", None)
            if os.getenv("ORA_RL_STATS") and cls.__name__ == "Qwen3_5ForConditionalGeneration":
                # A shared dynamic scale can couple logits to rejected drafts.
                from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

                for layer in self.modules():
                    method = getattr(layer, "quant_method", None)
                    if isinstance(method, Fp8LinearMethod):
                        method.use_per_token_if_dynamic = True

        def load(self, weights):
            if self.ora_precision == "fp8":
                tensors = dict(weights)
                expand_row_weights(tensors, w8a8=True)
                weights = tensors.items()
            return load_weights(self, weights)

        cls.__init__ = init
        cls.load_weights = load

    def patch_dflash(mod):
        if mode != "fp8":
            return
        import torch
        from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
        from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

        cls = mod.DFlash2DraftModel
        packed_fp8(cls)
        cls.supports_quantization = True

        class NativeFP8(torch.nn.Module):
            def __init__(self, source):
                super().__init__()
                # Per-output-channel E4M3 weights and dynamic per-token E4M3 inputs match SGLang's online FP8 path.
                packed, scales = per_token_group_quant_fp8(source.contiguous(), source.shape[1])
                self.register_buffer("weight", packed.T)
                self.register_buffer("weight_scale", scales.T.contiguous())

            def forward(self, hidden):
                return apply_fp8_linear(hidden.contiguous(), self.weight, self.weight_scale)

        # The target verifier keeps its own BF16 head. Only the draft proposal projection uses the FP8 copy.
        original = cls.__setattr__

        def assign(self, name, value):
            if name == "lm_head" and value is not None and getattr(self, "draft_proposal", None) is None:
                self.draft_proposal = NativeFP8(value.weight.detach())
                print(
                    f"B200_DRAFT_PROPOSAL weight={self.draft_proposal.weight.dtype} "
                    f"target_head={value.weight.dtype} full_vocab={value.org_vocab_size}",
                    flush=True,
                )
            return original(self, name, value)

        cls.__setattr__ = assign

        def compute(self, hidden):
            logits = self.draft_proposal(hidden)[..., : self.lm_head.org_vocab_size].contiguous()
            vals, ids = mod._radix_topk(logits, self.candidate_selector.top_k)
            return ids.long(), self._transform_unary_logits(vals)

        cls.compute_candidates = compute
        cls._b200_quantize_selector = staticmethod(NativeFP8)

    def patch_loader(mod):
        import torch

        orig = mod.DefaultModelLoader.load_model

        def load(self, **kwargs):
            model = orig(self, **kwargs)
            if type(model).__name__ == "DFlash2DraftModel":
                names = ["fc"] + [
                    f"layers.{i}.{suffix}"
                    for i in range(6)
                    for suffix in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
                ]
                selector = model.candidate_selector
                if mode == "fp8":
                    selector.hidden_projection = model._b200_quantize_selector(
                        selector.hidden_projection.weight.detach()
                    )
                names.append("candidate_selector.hidden_projection")
                weights = {n: str(model.get_submodule(n).weight.dtype) for n in names}
                expected = str(torch.float8_e4m3fn if mode == "fp8" else torch.bfloat16)
                if set(weights.values()) != {expected}:
                    raise RuntimeError(f"DFlash precision check failed: {weights}")
                print("B200_DRAFT_PRECISION", mode, len(weights), weights, flush=True)
            return model

        mod.DefaultModelLoader.load_model = load

    if mode == "fp8":
        install("sglang.srt.models.qwen3_5", lambda mod: packed_fp8(mod.Qwen3_5ForConditionalGeneration))
    install("sglang.srt.models.dflash", patch_dflash)
    install("sglang.srt.model_loader.loader", patch_loader)
