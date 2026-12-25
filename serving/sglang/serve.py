"""Concurrent robot-policy server: one SGLang engine, one isolated streaming session per WebSocket client.

Speaks the same WebSocket protocol as scripts/serve_qwen35_trt_streaming.py (ora.robot streaming clients work
unchanged). Unlike the TRT server (one session per process), every connection here gets its own SGLang streaming
session with its own recurrent (GDN) state and evicted attention history, so many robots/evaluators run in
parallel on one GPU without sharing context.

The server encodes cameras and state using the policy checkpoint configuration, then executes
Qwen35SglangSession turns (reasoning -> text, action -> fixed action schedule), FSQ decode to physical actions.

Usage (from the ora repo root, in the envs/sglang environment):
  python serving/sglang/serve.py --checkpoint <hf or trt-bf16 checkpoint dir> --port 18060 --max-clients 8
"""

import argparse
import asyncio
import contextlib
import os
import hashlib
import json
import logging
import sys
import threading
import time
import uuid
from pathlib import Path
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch

logger = logging.getLogger("sglang-streaming")
EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
_GROUNDING_KEYS = ("bbox_2d", "point_2d", "path_2d")


def canonical_groundings(text: str, cameras=CAMERAS) -> str:
    """Re-render user-authored groundings (e.g. a box drawn on a camera) in the model's trained reasoning syntax.

    The model grounds with inline, backtick-wrapped JSON in [0, 1000] coordinates relative to the camera image it
    receives (x over width, y over height), e.g. `{"bbox_2d": [x1, y1, x2, y2], "label": "cup", "camera":
    "base_0_rgb"}` (ora.models.qwen3_5.adapter_utils.convert_spatial_content). Any such object in the text,
    with or without backticks, is validated, rounded, clamped and re-serialized byte-identically to training.
    """
    import re

    def clip(v) -> int:
        if type(v) not in (int, float) or v != v:
            raise ValueError("grounding coordinates must be numbers in [0, 1000]")
        return min(1000, max(0, round(v)))

    def render(match):
        try:
            obj = json.loads(match.group(1))
        except ValueError:
            return match.group(0)
        key = next((k for k in _GROUNDING_KEYS if isinstance(obj, dict) and k in obj), None)
        if key is None:
            return match.group(0)
        value = obj[key]
        if key == "bbox_2d":
            if not isinstance(value, list) or len(value) != 4:
                raise ValueError("bbox_2d must be [x1, y1, x2, y2]")
            x1, y1, x2, y2 = map(clip, value)
            value = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        elif key == "point_2d":
            if not isinstance(value, list) or len(value) != 2:
                raise ValueError("point_2d must be [x, y]")
            value = [clip(v) for v in value]
        else:
            if not isinstance(value, list) or not all(isinstance(q, list) and len(q) == 2 for q in value):
                raise ValueError("path_2d must be [[x, y], ...]")
            value = [[clip(x), clip(y)] for x, y in value]
        out = {key: value}
        if obj.get("label") is not None:
            out["label"] = str(obj["label"])
        if obj.get("camera") is not None:
            if obj["camera"] not in cameras:
                raise ValueError(f"grounding camera {obj['camera']!r} is not one of {list(cameras)}")
            out["camera"] = obj["camera"]
        return "`" + json.dumps(out, ensure_ascii=False) + "`"

    return re.sub(r"`?(\{[^{}]*\})`?", render, text)


def _install_exact_cuda_resize(image_processor) -> None:
    """TRT's exact CUDA bicubic resize hook, accepting both the old (image) and new (images, factor) signatures."""
    from types import MethodType

    from torchvision.transforms.v2 import functional as tvF
    from transformers.image_utils import PILImageResampling

    from ora.inference.streaming.image_resize import resize_bicubic_antialias_uint8

    if getattr(image_processor, "_one_model_exact_cuda_resize", False):
        return
    original = image_processor.resize

    def resize(self, image=None, size=None, resample=None, antialias=True, *, images=None, **kwargs):
        x = image if image is not None else images
        bicubic = resample in (PILImageResampling.BICUBIC, tvF.InterpolationMode.BICUBIC)
        h, w = getattr(size, "height", None), getattr(size, "width", None)
        if "factor" in kwargs and getattr(size, "shortest_edge", None):  # 5.19: the processor's smart resize target
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

            h, w = smart_resize(*x.shape[-2:], factor=kwargs["factor"], min_pixels=size.shortest_edge,
                                max_pixels=size.longest_edge)  # fmt: skip
        if x.is_cuda and x.dtype == torch.uint8 and bicubic and antialias and h and w:
            return resize_bicubic_antialias_uint8(x, (h, w))
        if image is not None:
            return original(x, size, resample=resample, antialias=antialias, **kwargs)
        return original(images=x, size=size, resample=resample, **kwargs)

    image_processor.resize = MethodType(resize, image_processor)
    image_processor._one_model_exact_cuda_resize = True


@dataclass
class PreparedTurn:
    """One turn's prompt tokens (host), relative M-RoPE positions (host) and normalized media (GPU)."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor | None
    video: dict | None = None
    reply_start_token_id: int | None = None
    prefix: tuple = ()  # media chat: the earlier K/V lifetime segments, each (PreparedTurn, kept), fed before this one


class Policy:
    """Checkpoint-side processing shared by every session: preprocessing, protocol, action decoding."""

    def __init__(self, checkpoint: Path, *, max_input_tokens: int) -> None:
        from ora.data.norm_stats import NormStatsRegistry
        from ora.inference.qwen3_5_trt_chat import _load_chat_cfg
        from ora.models.qwen3_vl_action.action_content import ROBOT_TASK_DONE_TOKEN
        from ora.rl.rollout.sglang_protocol import Qwen35SglangProtocolCfg

        self.checkpoint = checkpoint
        model_cfg = _load_chat_cfg(checkpoint).model_copy(update={"max_token_len": max_input_tokens})
        self.model_cfg = model_cfg
        self.adapter = model_cfg.adapter_cls(model_cfg)
        self.adapter._action_tokenizer.configure_decode_device("cpu")
        self.norm_stats = NormStatsRegistry.from_json(str(checkpoint / "norm_stats.json")).get(EMBODIMENT)
        self._anchor = torch.nn.Linear(1, 1, bias=False)
        tok = self.adapter.processor.tokenizer

        def single(text: str) -> int:
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"{text!r} must be one token")
            return ids[0]

        schedule = self.adapter._action_tokenizer.generation_schedule(
            self.adapter._base_tokenizer_len, single("<|im_end|>"), model_cfg.max_action_steps
        )
        if schedule.cyclic or schedule.emits_stop:
            raise ValueError("SGLang serving requires a fixed action schedule with a forced suffix")
        self.protocol = Qwen35SglangProtocolCfg(
            vocabulary_size=len(tok),
            text_vocabulary_size=self.adapter.text_vocabulary_size,
            think_token_id=single("<think>"),
            stop_token_id=single("<|im_end|>"),
            done_token_id=single(ROBOT_TASK_DONE_TOKEN) if ROBOT_TASK_DONE_TOKEN in model_cfg.control_tokens else None,
            action_schedule=tuple(tuple(slot) for slot in schedule.allowed_ids_per_slot),
        )
        self.newline_token_id = single("\n")
        self.image_token_id = single("<|image_pad|>")
        self.video_token_id = single("<|video_pad|>")
        used = {self.protocol.think_token_id, self.protocol.stop_token_id, self.protocol.done_token_id,
                *(t for slot in self.protocol.action_schedule for t in slot)}  # fmt: skip
        self.terminal_id = next(t for t in range(self.protocol.text_vocabulary_size, len(tok)) if t not in used)
        # ends an action turn whose repeat guard fired (FastProtocolProcessor); never allowed in text rows
        self.terminal_b_id = single("<|vision_pad|>")
        self.reply_start_id = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)[-1]
        self.hidden_size = self.adapter._hf_config.text_config.hidden_size
        self.tokenizer = tok
        from ora.inference.streaming.trt_backend import Qwen35AdapterActionDecoder, Qwen35AdapterObservationEncoder
        import ora.inference.streaming.trt_backend as trt

        trt.install_exact_cuda_resize = _install_exact_cuda_resize  # transformers>=5.19 calls resize(images=...)

        # TRT serving path: cached token layout + CUDA resize/patchify per camera, FSQ decode on the GPU.
        class HostLayoutEncoder(Qwen35AdapterObservationEncoder):
            """TRT encoder whose output keeps token ids, M-RoPE positions and grids on the host (positions cached
            per modality layout): no device upload + blocking download round trips; only pixels live on the GPU."""

            _positions: dict = {}

            def _finalize_prepared(self, *, input_ids_cpu, mm_token_type_ids, pixel_values, image_grid_thw_cpu):
                key = (mm_token_type_ids.numpy().tobytes(), tuple(image_grid_thw_cpu.reshape(-1).tolist()))
                pos = self._positions.get(key)
                if pos is None:
                    pos = compute_mrope_positions(input_ids_cpu, mm_token_type_ids, image_grid_thw_cpu,
                                                  spatial_merge_size=self._adapter._hf_config.vision_config.spatial_merge_size)
                    pos = (pos - pos.min()).reshape(3, -1).long()
                    self._positions[key] = pos
                mean, std = self._adapter._image_stats
                pixels = None if not image_grid_thw_cpu.numel() else normalize_uint8_pixels(
                    pixel_values.to(self._device, non_blocking=True), torch.bfloat16, mean, std)
                if not image_grid_thw_cpu.numel():  # text-only chat follow-up
                    return PreparedTurn(input_ids_cpu.long(), pos, None, None)
                return PreparedTurn(input_ids_cpu.long(), pos, pixels, image_grid_thw_cpu.long())

        from ora.models.qwen3_5.mrope import compute_mrope_positions
        from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels

        self.encoder = HostLayoutEncoder(self.adapter, self.norm_stats, camera_keys=CAMERAS,
                                                       embodiment_id=EMBODIMENT, device="cuda",
                                                       enable_promptless_fast_path=True)  # fmt: skip
        self.decoder = Qwen35AdapterActionDecoder(self.adapter, self.norm_stats, device="cuda")

    def prepare_gpu(self, observation, prompt: str | None) -> SimpleNamespace:
        return self.encoder.prepare(observation, prompt=prompt)

    def prepare_chat(self, chat, prompt: str | None, include_observation: bool) -> "PreparedTurn":
        """Operator text grounded by a robot snapshot (first chat after robot turns) or text-only (follow-ups)."""
        return self.encoder.prepare_chat(chat, prompt=prompt, include_observation=include_observation)

    def prepare_media(self, chat, prompt: str | None, token_budget: int) -> "PreparedTurn":
        """Uploaded image/video (ICL demo, VQA) with an optional robot snapshot: the TRT media-chat lowering, with the
        open assistant scaffold cut so the forced route token (<think> or the direct-reply boundary) opens the reply."""
        from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels

        prepared = self.encoder.prepare_media_chat(chat, prompt=prompt, token_budget=token_budget)
        ids = prepared["input_ids"].reshape(-1).long()
        if chat.enable_thinking:
            scaffold = self.tokenizer.encode("<think>\n", add_special_tokens=False)
            if ids[-len(scaffold):].tolist() != scaffold:
                raise ValueError("language chat prefix must end with the open thinking scaffold")
            end, force = ids.numel() - len(scaffold), None
        else:
            end, force = ids.numel() - 1, int(ids[-1])
            if force != self.reply_start_id:
                raise ValueError("direct reply prefix must end with the native empty reasoning block")
        from ora.inference.qwen3_5_video_chat import eviction_step_ranges

        # training K/V lifetimes (TRT media prefix): a video's temporal patches but the last leave attention after
        # their own step. Adjacent kept steps are one segment; the last (kept) segment is the generation request.
        segments = []
        for begin, stop, kept in eviction_step_ranges(prepared["eviction_step_ids"][:end], prepared["eviction_preserved"][:end]):
            if kept and segments and segments[-1][2]:
                segments[-1][1] = stop
            else:
                segments.append([begin, stop, kept])
        if not segments[-1][2]:
            raise ValueError("the open assistant prefix must have preserved K/V lifetime")
        pos = prepared["position_ids"].reshape(3, -1)[:, :end].long()
        pos, ids = pos - pos.min(), ids[:end]
        mean, std = self.adapter._image_stats
        norm = lambda x: None if x is None else normalize_uint8_pixels(x.to("cuda"), torch.bfloat16, mean, std)  # noqa: E731
        pixels, grid = norm(prepared.get("pixel_values")), prepared.get("image_grid_thw")
        frames, vgrid = norm(prepared.get("pixel_values_videos")), prepared.get("video_grid_thw")
        if len(segments) == 1:
            video = None if frames is None else {"pixel_values_videos": frames, "video_grid_thw": vgrid.long()}
            return PreparedTurn(ids, pos, pixels, None if grid is None else grid.long(), video, force)

        def items(rows, grids, token_id):  # one media kind as [pixel rows, grid] per item, in prompt order
            if rows is None:
                return iter(()), 1
            grids = [g for g in grids.long().tolist()]
            if token_id == self.video_token_id:  # a temporal patch is its own vision item (encoded alone)
                grids = [[1, h, w] for t, h, w in grids for _ in range(t)]
            per = rows.shape[0] // int((ids == token_id).sum())  # pixel rows per placeholder token (merge**2)
            cuts = torch.tensor([0, *(t * h * w for t, h, w in grids)]).cumsum(0).tolist()
            return iter([(rows[a:b], g) for a, b, g in zip(cuts[:-1], cuts[1:], grids, strict=True)]), per

        (images, per_i), (videos, per_v) = items(pixels, grid, self.image_token_id), items(frames, vgrid, self.video_token_id)

        def take(source, per, n):  # the items whose placeholders are the next n tokens
            rows, grids = [], []
            while n > 0:
                r, g = next(source)
                rows.append(r); grids.append(g); n -= r.shape[0] // per  # noqa: E702
            if n:
                raise ValueError("an eviction step splits a media item")
            return (torch.cat(rows), torch.tensor(grids)) if rows else (None, None)

        turns = []
        for begin, stop, kept in segments:
            part = ids[begin:stop]
            px, g = take(images, per_i, int((part == self.image_token_id).sum()))
            fr, vg = take(videos, per_v, int((part == self.video_token_id).sum()))
            video = None if fr is None else {"pixel_values_videos": fr, "video_grid_thw": vg}
            turns.append((PreparedTurn(part, pos[:, begin:stop], px, g, video, force), kept))
        return replace(turns[-1][0], prefix=tuple(turns[:-1]))

    def authored_suffix(self, reasoning: str, max_text_tokens: int) -> list[int]:
        """An externally authored plan as the checkpoint's native complete assistant turn (TRT assistant prefill):
        <think> ... </think> ... <|im_end|> \n, literal text only."""
        from ora.data.types import Message, ReasoningContent, TextContent
        from ora.models.qwen3_5.adapter_utils import convert_messages_for_template
        from ora.models.qwen3_vl_action.action_content import ROBOT_TASK_DONE_TOKEN

        tok, render = self.tokenizer, self.adapter.render_kwargs
        payload = tok.encode(reasoning, add_special_tokens=False)
        special = set(tok.all_special_ids)
        for marker in ("<think>", "</think>", "<|im_start|>", "<|im_end|>", ROBOT_TASK_DONE_TOKEN):
            ids = tok.encode(marker, add_special_tokens=False)
            special.update(ids if len(ids) == 1 else ())
        if any(t in special or t >= self.adapter.text_vocabulary_size for t in payload):
            raise ValueError("authored reasoning must contain literal text without special or action tokens")
        messages = convert_messages_for_template([
            Message(role="user", content=[TextContent(type="text", text="observation")]),
            Message(role="assistant", content=[ReasoningContent(type="reasoning", text=reasoning)])])  # fmt: skip
        bare = tok.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                       is_action_generation=True, **render)  # fmt: skip
        full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=True,
                                       **render)  # fmt: skip
        bare_ids, full_ids = tok.encode(bare, add_special_tokens=False), tok.encode(full, add_special_tokens=False)
        if not full.startswith(bare) or full_ids[: len(bare_ids)] != bare_ids:
            raise ValueError("authored assistant template must extend the bare assistant header")
        suffix = full_ids[len(bare_ids):]
        if not suffix or suffix[0] != self.protocol.think_token_id or suffix[-2:] != [self.protocol.stop_token_id,
                                                                                       self.newline_token_id]:
            raise ValueError("authored assistant must have the canonical thinking and turn closure")
        if len(suffix) - 1 > max_text_tokens:
            raise ValueError("authored assistant exceeds max_text_tokens")
        return suffix

    def decode(self, token_ids) -> np.ndarray:
        result = self.adapter._finalize_action(list(token_ids), self.norm_stats.action, False)
        return result.actions.float().cpu().numpy().astype(np.float32, copy=False)


class FastProtocolProcessor:
    """Hard token supports per decoding slot (route, reasoning text, action slots, forced stop) as one GPU mask table.

    Same supports as ora.rl.rollout.sglang_protocol.Qwen35ProtocolLogitProcessor, without pydantic validation
    or per-row mask construction on the decode path: the table is built once per protocol in the scheduler process
    and each step is one index_select + masked_fill. Per-request custom params add the TRT streaming controls:
    ``force`` (route token forced: <think> for opening/chat turns, the direct-reply boundary), ``chat`` (operator
    text cannot emit task completion) and ``guard`` ([slot, *previous action tokens]: the TRT repeat guard; a fired
    guard ends the turn on the second terminal token so the host learns it without a side channel).
    """

    def __call__(self, logits, custom_param_list):
        import builtins
        import json
        import random

        import torch

        cache = builtins.__dict__.setdefault("_omni_protocol_cache", {})
        rows, scale, topk, forced, guards, terminals = [], [], [], [], [], []
        for i, params in enumerate(custom_param_list):
            key = params["one_model_protocol"]
            entry = cache.get((key, logits.device, logits.shape[-1]))
            if entry is None:
                p = json.loads(key)
                slots = p["action_schedule"]
                vocab, text_vocab, think, stop, done = (p["vocabulary_size"], p["text_vocabulary_size"],
                                                        p["think_token_id"], p["stop_token_id"], p["done_token_id"])  # fmt: skip
                route = [think, *slots[0]] + ([done] if done is not None else [])
                newline, terminal, terminal_b = params["suffix"]
                text = [t for t in range(text_vocab) if t != terminal_b]
                text_done = text + ([done] if done is not None and done >= text_vocab else [])
                # rows: 0 route, 1 text, 1+k action slot k, then forced <|im_end|>, "\n", terminal; n+4 chat text
                # (no task completion), n+5 action slot 0 alone (route-level repeat replacement)
                supports = [route, text_done, *slots[1:], [stop], [newline], [terminal], text, slots[0]]
                table = torch.ones(len(supports), logits.shape[-1], dtype=torch.bool, device=logits.device)
                for r, ids in enumerate(supports):
                    table[r, torch.tensor(ids, device=logits.device)] = False
                entry = (table, think, stop, len(slots), terminal_b)
                cache[(key, logits.device, logits.shape[-1])] = entry
            table, think, stop, n, terminal_b = entry
            req = params["__req__"]
            out = list(req.output_ids)
            text_t, text_k, action_t, action_k = params["sampling"]  # request temperature is 1: scaling lives here
            force, guard = params.get("force"), params.get("guard")
            if not out:
                row, t, k = 0, 1.0, 1  # route token: greedy over the allowed first tokens (TRT runner rule)
                if params.get("sample_route", False):
                    row, t, k = 0, action_t, action_k
                if force is not None:
                    forced.append((i, force))
                elif guard is not None and guard[0] == 0:
                    guards.append((i, 0, guard[1], req, ()))
            elif out[0] != think and out[0] != force:  # action: after k tokens the next support is row 1 + k
                s = len(out)
                row, t, k = min(1 + s, n + 3), action_t, action_k  # DFLASH drafts can overrun
                if guard is not None and 0 < s == guard[0] and out == list(guard[1 : 1 + s]):
                    guards.append((i, s, guard[1 + s], req, tuple(out)))
                elif guard is not None and s == n + 2:
                    terminals.append((i, req, tuple(out[: guard[0]])))
            elif out[-1] == stop:
                row, t, k = n + 2, 1.0, 1
            elif len(out) > 1 and out[-2] == stop:
                row, t, k = n + 3, 1.0, 1
            else:
                row, t, k = (n + 4 if params.get("chat") else 1), text_t, text_k
            if t <= 0:
                t, k = 1.0, 1
            rows.append(row); scale.append(1.0 / t); topk.append(k if k > 0 else 0)
        m = len(rows)
        host = torch.tensor([*rows, *scale, *topk], dtype=torch.float32, pin_memory=True)
        dev = host.to(logits.device, non_blocking=True)  # one H2D copy, no host sync
        index, inv_t, k = dev[:m].long(), dev[m : 2 * m], dev[2 * m :].long()
        logits.masked_fill_(table.index_select(0, index), -torch.inf).mul_(inv_t[:, None])
        if guards:
            gidx = torch.tensor([g[0] for g in guards], device=logits.device)
            pre = logits.index_select(0, gidx)  # tempered, before top-k: the replacement's own top-k pool
        kmax = max(topk)
        if kmax > 0:  # per-row top-k: keep logits >= the row's k-th largest (k=0 rows keep everything)
            top = logits.topk(kmax, dim=-1).values
            thr = top.gather(1, (k.clamp(min=1) - 1)[:, None])
            thr = torch.where(k[:, None] > 0, thr, torch.full_like(thr, -torch.inf))
            logits.masked_fill_(logits < thr, -torch.inf)
        if guards:  # TRT repeat guard: a candidate equal to the previous turn's token at the guard slot is resampled
            prev = torch.tensor([g[2] for g in guards], device=logits.device)
            sub = logits.index_select(0, gidx)
            p_prev = sub.float().softmax(-1).gather(1, prev[:, None])[:, 0].tolist()
            greedy = sub.argmax(-1).tolist()
            for j, ((i, s, token, req, prefix), p, a) in enumerate(zip(guards, p_prev, greedy)):
                fired = a == token if s == 0 else random.random() < p
                base = getattr(req, "_req", req)
                memo = getattr(base, "_omni_guard", None)
                if memo is None:
                    memo = base._omni_guard = {}
                memo[prefix] = fired
                if not fired:  # TRT: the kept candidate is p conditioned on != previous token (no top-k recompute)
                    logits[i, token] = -torch.inf
                    continue
                r = pre[j].clone()
                if s == 0:  # greedy replacement among first action codes (route stays action)
                    r.masked_fill_(table[n + 5], -torch.inf)
                r[token] = -torch.inf
                kk = 1 if s == 0 else topk[i]
                if kk > 0:
                    r.masked_fill_(r < r.topk(kk).values[-1], -torch.inf)
                logits[i] = r
        for i, req, prefix in terminals:
            base = getattr(req, "_req", req)
            if getattr(base, "_omni_guard", {}).get(prefix, False):
                logits[i].fill_(-torch.inf)
                logits[i, terminal_b] = 0.0
        for i, token in forced:
            logits[i].fill_(-torch.inf)
            logits[i, token] = 0.0
        return logits

    @classmethod
    def to_str(cls) -> str:
        import dill

        return json.dumps({"callable": dill.dumps(cls, recurse=True, byref=False).hex()})


class EngineSession:
    """One episode's private SGLang streaming session: recurrent (GDN) state plus evicted attention history.

    One request per turn. The turn ends with forced `<|im_end|> \\n D`: the decode steps (CUDA graphs) consume
    `<|im_end|>` and `\\n` into the recurrent state and attention, the terminal D stops the request unconsumed and
    is dropped, and the same request commits the eviction (an action turn leaves attention; reasoning stays).
    Needs overlay/sitecustomize.py in the scheduler process. No token trace, logprobs or pixel copies are kept.
    """

    def __init__(self, engine, cfg, protocol, processor: str, terminals: tuple[int, int], session_id: str,
                 seed: int) -> None:  # fmt: skip
        self.engine, self.cfg, self.protocol, self.processor = engine, cfg, protocol, processor
        self.session_id, self.seed, self.n_slots = session_id, seed, len(protocol.action_schedule)
        self.terminal_id, self.terminal_b_id = terminals
        self.stop_ids = [*terminals] + ([protocol.done_token_id] if protocol.done_token_id is not None else [])
        self.action_first = set(protocol.action_schedule[0])
        self.custom_params = {"one_model_protocol": protocol.model_dump_json(),
                              "suffix": [cfg.newline_token_id, *terminals]}  # fmt: skip
        self.resident_tokens = self.next_position = self.turn = 0
        # exact session token counts (len of what each request fed / generated; the engine's meta_info agrees):
        # input = tokens fed to the model (vision placeholders + state + text; the resident prefix is not re-fed),
        # output = the turn's generated tokens (action codes, or reasoning / reply text incl. <|im_end|>; not the
        # forced newline + terminal, not an authored prefill)
        self.tokens = {"in": 0, "out": 0, "turn_in": 0, "turn_out": 0, "engine_prompt": 0, "engine_completion": 0}

    async def open(self) -> None:
        from sglang.srt.managers.io_struct import OpenSessionReqInput

        await self.engine.tokenizer_manager.open_session(OpenSessionReqInput(
            session_id=self.session_id, capacity_of_str_len=1 << 30, streaming=True, attention_eviction=True), None)  # fmt: skip

    async def generate(self, prepared, sampling_rule, *, force: int | None = None, chat: bool = False,
                       guard: list[int] | None = None, prefill: bool = False, base: int | None = None,
                       evict: bool = False) -> tuple[str, list[int], bool]:
        """One turn. ``force``: route token forced (reasoning/direct reply); ``chat``: operator reply (no task
        completion); ``guard``: [slot, *previous action tokens]; ``prefill``: feed only (the one forced token is dropped);
        ``base``: position origin (media chat segments share one); ``evict``: a prefill whose tokens leave attention.
        Returns (kind, tokens, repeat guard fired)."""
        ids = prepared.input_ids.tolist()
        positions = prepared.position_ids.reshape(3, -1) + (self.next_position if base is None else base)
        available = self.cfg.max_context_tokens - self.resident_tokens - len(ids)
        if available < self.n_slots + 3:
            raise RuntimeError("context budget exhausted: the episode must be reset")
        sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": -1,
                    "max_new_tokens": 1 if prefill else min(self.cfg.max_text_tokens + 2, available),
                    "stop_token_ids": [force] if prefill else self.stop_ids,
                    "stop_token_ids_only": True, "custom_params": {**self.custom_params, "sampling": sampling_rule,
                                                                   "force": force, "chat": chat, "guard": guard}}  # fmt: skip
        if self.engine.server_args.enable_deterministic_inference:
            digest = hashlib.sha256(f"{self.seed}:{self.turn}".encode()).digest()
            sampling["sampling_seed"] = int.from_bytes(digest[:8], "little") % (1 << 63)
        # evict_attention_to=-1-R: committed by this request (overlay): reasoning keeps everything, an action -> R
        # one processor_output item carries every modality; the engine's loader also wants a list for each placeholder
        # kind it meets: with camera images the item rides image_data (video_data: an empty item), else video_data
        item = lambda **media: [{"format": "processor_output", "input_ids": ids, **media}]  # noqa: E731
        images, video = None, prepared.video and item(**prepared.video)
        if prepared.pixel_values is not None:
            images = item(pixel_values=prepared.pixel_values, image_grid_thw=prepared.image_grid_thw, **(prepared.video or {}))
            video = prepared.video and item()
        out = await self.engine.async_generate(
            rid=f"{self.session_id}:{self.turn}", input_ids=ids, sampling_params=sampling,
            image_data=images, video_data=video or None,
            session_params={"id": self.session_id, "mrope_positions": positions.tolist(), "capture_visual_features": False,
                            "evict_attention_to": -1 - self.resident_tokens},
            custom_logit_processor=self.processor,
        )  # fmt: skip
        generated = list(out["output_ids"])
        if out["meta_info"]["finish_reason"]["type"] not in ("stop", "length") or not generated:
            raise RuntimeError(f"generation failed: {out['meta_info']['finish_reason']}")
        fired = False
        if force is None and generated[0] in self.action_first:
            if len(generated) != self.n_slots + 3 or generated[-1] not in (self.terminal_id, self.terminal_b_id):
                raise RuntimeError("action turn did not finish its slots and forced suffix")
            kind, tokens, fired = "action", generated[: self.n_slots], generated[-1] == self.terminal_b_id
        elif prefill:  # the forced <think> is the one unconsumed token: the whole input stays resident
            kind, tokens = "text", generated
        elif generated[-1] == self.protocol.done_token_id:
            kind, tokens = "done", generated
        elif generated[-1] == self.terminal_id:
            kind, tokens = "text", generated[:-2]  # reasoning incl. <|im_end|>
        else:
            kind, tokens = "truncated", generated
        meta, n_out = out["meta_info"], 0 if prefill else len(tokens)
        self.tokens["turn_in"], self.tokens["turn_out"] = len(ids), n_out
        self.tokens["in"] += len(ids)
        self.tokens["out"] += n_out
        self.tokens["engine_prompt"] += int(meta.get("prompt_tokens", -1))
        self.tokens["engine_completion"] += int(meta.get("completion_tokens", -1))
        if kind != "action" and not evict:  # consumed: observation + all generated tokens but the unconsumed last one
            self.resident_tokens += len(ids) + len(generated) - 1
            self.next_position = int(positions.max()) + len(generated)
        self.turn += 1
        return kind, tokens, fired

    async def close(self) -> None:
        from sglang.srt.managers.io_struct import CloseSessionReqInput

        await self.engine.tokenizer_manager.close_session(CloseSessionReqInput(session_id=self.session_id))


_FSQ = None


def _fsq_worker_init(checkpoint: str, threads: int) -> None:
    """Worker process: the checkpoint's FSQ codec + action norm stats on CPU (FP32), nothing else."""
    global _FSQ
    torch.set_num_threads(threads)
    from ora.data.norm_stats import NormStatsRegistry
    from ora.inference.qwen3_5_trt_chat import _load_chat_cfg

    cfg = _load_chat_cfg(Path(checkpoint))
    adapter = cfg.adapter_cls(cfg)
    adapter._action_tokenizer.configure_decode_device("cpu")
    _FSQ = adapter, NormStatsRegistry.from_json(str(Path(checkpoint) / "norm_stats.json")).get(EMBODIMENT).action


def _fsq_worker_decode(token_ids) -> np.ndarray:
    adapter, stats = _FSQ
    with torch.inference_mode():
        return adapter._finalize_action(list(token_ids), stats, False).actions.float().numpy()


class FsqDecodePool:
    """FSQ action decode in dedicated CPU worker processes (exact FP32 codec, ~3 ms with 4 threads).

    Off the GPU the decode never waits for time slices behind the SGLang scheduler's kernels, and off the server
    process it never waits for the GIL behind other sessions' request handling.
    """

    def __init__(self, checkpoint: Path, workers: int = 2, threads: int = 4) -> None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_fsq_worker_init,
                                        initargs=(str(checkpoint), threads))  # fmt: skip

    async def decode(self, token_ids) -> np.ndarray:
        return await asyncio.get_running_loop().run_in_executor(self.pool, _fsq_worker_decode, list(token_ids))


class SglangSession:
    """Streaming backend session for one client episode (one WebSocket connection or YAM robot).

    Matches the TRT streaming session's turn policy: the opening turn and every operator chat are forced through
    the reasoning route; the repeat guard and adaptive action temperature (TRT server defaults) run per session.
    """

    def __init__(self, backend: "SglangBackend", context) -> None:
        p = backend.policy
        self.backend, self.context = backend, context
        self.prompt = canonical_groundings(context.prompt) if context.prompt else context.prompt
        self.session = EngineSession(backend.engine, backend.session_cfg, p.protocol, backend.processor,
                                     (p.terminal_id, p.terminal_b_id), f"{context.session_id}:{uuid.uuid4().hex[:8]}",
                                     context.seed or 0)  # fmt: skip
        self.turns = 0
        self.opened = False
        self.chat_active = False  # an operator chat already grounded this snapshot: follow-ups are text-only
        n = len(p.protocol.action_schedule)
        self.prev_action, self.repeat_slot = None, n - 1  # repeat guard (TRT prevent_repeated_action_turns)
        self.next_temperature = self.last_base_temperature = None  # adaptive action temperature

    def _rule(self, observation, chat=None) -> list:
        """[text_T, text_k, action_T, action_k]: observation (or observation-free chat) values, else server defaults."""
        d = self.backend.default_sampling
        if observation is None:
            text_t = chat.text_temperature if chat.text_temperature is not None else d[0]
            text_k = chat.text_top_k if chat.text_top_k is not None else d[1]
            return [text_t, text_k, d[2], d[3]]
        o = observation
        first = lambda *v: next(x for x in v if x is not None)  # noqa: E731
        return [first(o.text_temperature, o.temperature, d[0]), first(o.text_top_k, o.top_k, d[1]),
                first(o.action_temperature, o.temperature, d[2]), first(o.action_top_k, o.top_k, d[3])]  # fmt: skip

    async def _open(self) -> None:
        if not self.opened:
            await self.session.open()
            self.opened = True

    def _text_events(self, ids, force):
        from ora.inference.streaming.backend import BackendRouteEvent, BackendTextDeltaEvent, Route

        p = self.backend.policy
        yield BackendRouteEvent(route=Route.TEXT, token_id=ids[0])
        hidden = {p.protocol.think_token_id, p.protocol.stop_token_id, force}  # TRT display-control tokens
        shown = tuple(t for t in ids[1:] if t not in hidden)
        if shown:
            yield BackendTextDeltaEvent(token_ids=shown, text=p.tokenizer.decode(list(shown), skip_special_tokens=False))

    async def infer(self, observation):
        from ora.inference.streaming.backend import (BackendActionResult, BackendDebugEvent, BackendRouteEvent,
                                                           BackendTaskDoneEvent, Route)  # fmt: skip
        from ora.inference.streaming.proprioception import apply_training_state_noise

        b, p = self.backend, self.backend.policy
        await self._open()
        t0 = time.perf_counter()
        model_obs = apply_training_state_noise(observation, self.context)
        prepared = await asyncio.to_thread(p.prepare_gpu, model_obs, self.prompt if self.turns == 0 else None)
        t1 = time.perf_counter()
        rule = self._rule(observation)
        base_t = rule[2]
        if b.adaptive_action_temperature and self.last_base_temperature == base_t:
            rule[2] = self.next_temperature
        guard = [self.repeat_slot, *self.prev_action] if b.prevent_repeats and self.prev_action is not None else None
        force = p.protocol.think_token_id if self.turns == 0 and b.force_opening_reasoning else None
        kind, ids, fired = await self.session.generate(prepared, rule, force=force, guard=guard)
        t2 = time.perf_counter()
        self.turns += 1
        if kind == "done":
            yield BackendTaskDoneEvent(token_id=p.protocol.done_token_id)
            return
        if kind == "action":
            yield BackendRouteEvent(route=Route.ACTION, token_id=ids[0])
            actions = await b.fsq.decode(ids)
            t3 = time.perf_counter()
            yield BackendActionResult(token_ids=tuple(ids), actions=actions, timing={
                "prepare_ms": (t1 - t0) * 1e3, "generate_ms": (t2 - t1) * 1e3, "decode_ms": (t3 - t2) * 1e3,
                "total_ms": (t3 - t0) * 1e3})  # fmt: skip
            if self.context.debug_fields:  # the engine call's effective per-session settings, echoed to the client
                yield BackendDebugEvent(fields={
                    "sampling.text_temperature": float(rule[0]), "sampling.text_top_k": int(rule[1]),
                    "sampling.action_temperature": float(rule[2]), "sampling.action_top_k": int(rule[3]),
                    "sampling.action_temperature_base": float(base_t),  # the observation's value, before the adaptive rule
                    "sampling.adaptive_action_temperature": bool(b.adaptive_action_temperature),
                    "anti_stall.guard_position": None if guard is None else int(guard[0]) + 1,
                    "anti_stall.repeat_attempted": bool(fired), "server.turn": self.turns,
                    "server.resident_tokens": self.session.resident_tokens, "server.prepare_ms": (t1 - t0) * 1e3,
                    "server.generate_ms": (t2 - t1) * 1e3, "server.decode_ms": (t3 - t2) * 1e3,
                    "server.turn_ms": (t3 - t0) * 1e3, "server.action_tokens": len(ids),
                    "server.session": self.session.session_id[-8:],
                    **{f"tokens.{k}": int(v) for k, v in self.session.tokens.items()}})  # fmt: skip
            repeated = fired if guard is not None else (self.prev_action is not None and list(ids) == self.prev_action)
            if b.prevent_repeats:
                n = len(ids)
                self.repeat_slot = max(self.repeat_slot - 1, 0) if fired else min(self.repeat_slot + 1, n - 1)
                self.prev_action = list(ids)
            if b.adaptive_action_temperature:
                self.next_temperature = min(rule[2] + 0.1, 1.0) if repeated else max(rule[2] - 0.1, base_t)
                self.last_base_temperature = base_t
            self.chat_active = False
            return
        # reasoning (or truncated) text: the client re-sends the same observation for the following action turn
        for event in self._text_events(ids, None):
            yield event

    async def infer_chat(self, chat):
        """Operator chat / VQA / in-context demo: forced reasoning (or direct reply), preserved in the session.

        With a robot snapshot and no upload, the first chat after robot turns grounds the snapshot, follow-ups are
        text-only (TRT contract). Uploaded images/videos (ICL demos, VQA) go through the checkpoint's media lowering.
        """
        from dataclasses import replace as dc_replace

        from ora.inference.streaming.proprioception import apply_training_state_noise

        b, p = self.backend, self.backend.policy
        await self._open()
        chat = dc_replace(chat, text=canonical_groundings(chat.text))  # user-drawn boxes/points, trained syntax
        if chat.observation is not None:
            chat = dc_replace(chat, observation=apply_training_state_noise(chat.observation, self.context))
        prompt = self.prompt if self.turns == 0 else None
        if chat.observation is None or chat.attachment is not None:
            budget = b.session_cfg.max_context_tokens - self.session.resident_tokens - b.session_cfg.max_text_tokens - 4
            prepared = await asyncio.to_thread(p.prepare_media, chat, prompt, budget)
        else:
            prepared = await asyncio.to_thread(p.prepare_chat, chat, prompt, not self.chat_active)
        force = prepared.reply_start_token_id or p.protocol.think_token_id
        logger.info("chat %s: %d prompt tokens, image=%s video=%s, %d earlier segments (%d leave attention)",
                    self.session.session_id, prepared.input_ids.numel(),
                    None if prepared.image_grid_thw is None else prepared.image_grid_thw.tolist(),
                    None if prepared.video is None else prepared.video["video_grid_thw"].tolist(),
                    len(prepared.prefix), sum(not kept for _, kept in prepared.prefix))  # fmt: skip
        rule, base, fed = self._rule(chat.observation, chat), self.session.next_position, 0
        for segment, kept in prepared.prefix:  # fed in order: a kept one stays resident, the others leave attention
            await self.session.generate(segment, rule, force=p.protocol.think_token_id if kept else self.session.terminal_id,
                                        prefill=True, base=base, evict=not kept)  # fmt: skip
            fed += segment.input_ids.numel()
        kind, ids, _ = await self.session.generate(prepared, rule, force=force, chat=True, base=base)
        self.session.tokens["turn_in"] += fed
        self.turns += 1
        self.chat_active = True
        for event in self._text_events(ids, force):
            yield event

    async def prefill_assistant(self, prefill) -> tuple[int, ...]:
        """Append an externally authored plan (observation + complete assistant reasoning turn) without decoding:
        one request whose single forced output token is dropped, everything else stays resident."""
        from ora.inference.streaming.proprioception import apply_training_state_noise

        b, p = self.backend, self.backend.policy
        await self._open()
        suffix = p.authored_suffix(prefill.reasoning, b.session_cfg.max_text_tokens)
        obs = apply_training_state_noise(prefill.observation, self.context)
        prepared = await asyncio.to_thread(p.prepare_gpu, obs, self.prompt if self.turns == 0 else None)
        span = int(prepared.position_ids.max()) + 1
        tail = torch.arange(span, span + len(suffix), dtype=prepared.position_ids.dtype).expand(3, -1)
        turn = replace(prepared, input_ids=torch.cat([prepared.input_ids, torch.tensor(suffix, dtype=torch.long)]),
                       position_ids=torch.cat([prepared.position_ids.reshape(3, -1), tail], 1))  # fmt: skip
        kind, _, _ = await self.session.generate(turn, self._rule(prefill.observation),
                                                 force=p.protocol.think_token_id, prefill=True)  # fmt: skip
        if kind != "text":
            raise RuntimeError(f"assistant prefill ended as {kind}")
        self.turns += 1
        self.chat_active = False
        return tuple(suffix)

    async def reset(self) -> None:
        await self.close()
        self.__init__(self.backend, self.context)

    async def close(self) -> None:
        if self.opened:
            self.opened = False
            await self.session.close()


class SglangBackend:
    supports_assistant_prefill = True
    supports_chat_attachments = True
    supports_chat_attachments_with_observation = True
    supports_chat_reasoning_override = True
    supports_chat_video_sampling = True
    supports_decode_options_override = True
    supports_proprioception_options = True

    def __init__(self, engine, policy: Policy, session_cfg, default_sampling, *, prevent_repeats: bool = True,
                 adaptive_action_temperature: bool = True, force_opening_reasoning: bool = True) -> None:  # fmt: skip
        self.engine, self.policy, self.session_cfg = engine, policy, session_cfg
        self.default_sampling = list(default_sampling)
        self.prevent_repeats, self.adaptive_action_temperature = prevent_repeats, adaptive_action_temperature
        self.force_opening_reasoning = force_opening_reasoning
        self.action_temperature_max = 1.0 if adaptive_action_temperature else None
        self.fsq = FsqDecodePool(policy.checkpoint)
        warm = [slot[0] for slot in policy.protocol.action_schedule]
        reference = policy.decoder.decode(warm)
        for f in [self.fsq.pool.submit(_fsq_worker_decode, warm) for _ in range(4)]:  # start + check both workers
            if np.abs(f.result() - reference).max() > 1e-5:
                raise RuntimeError("CPU FSQ decode disagrees with the CUDA decoder")
        self.processor = FastProtocolProcessor.to_str()

    def estimate_chat_video(self, query) -> dict[str, int]:
        """GET /video-estimate: attachment-only video cost at this server's context (TRT backend contract)."""
        import math

        from ora.inference.chat_video_sampling import DEFAULT_MAX_DECODED_BYTES, plan_chat_video

        cfg = self.policy.adapter.cfg
        estimator = cfg.video_token_estimator()
        budget = min(self.session_cfg.max_context_tokens - self.session_cfg.max_text_tokens - 4, cfg.max_token_len)
        plan = plan_chat_video(estimator, token_budget=budget, max_decoded_bytes=DEFAULT_MAX_DECODED_BYTES,
                               **query.plan_args())  # fmt: skip
        height, width = estimator.resized_size(plan.frames, *(plan.resize_to or (query.height, query.width)))
        padded = math.ceil(plan.frames / estimator.temporal_patch_size) * estimator.temporal_patch_size
        return dict(frames=plan.frames, padded_frames=padded, width=width, height=height, tokens=plan.tokens)

    async def open_session(self, context) -> SglangSession:
        return SglangSession(self, context)


async def warm_up(backend: "SglangBackend", shapes, state_dim: int) -> None:
    """One private episode before serving: forced opening reasoning, action turns (FSQ pool, repeat guard), an
    operator chat and a text-only follow-up, so the first real client pays no first-call costs."""
    from ora.inference.streaming.backend import EpisodeContext, StreamingChat, StreamingObservation

    rng = np.random.default_rng(0)
    session = await backend.open_session(EpisodeContext(session_id="warmup", prompt="pick up the cup", robot_id="warmup",
                                                        action_space_id=EMBODIMENT))  # fmt: skip
    try:
        for seq in range(4):
            obs = StreamingObservation(observation_seq=seq, capture_time_ns=0, deadline_budget_ms=1e3,
                                       images=tuple(rng.integers(0, 255, s, dtype=np.uint8) for s in shapes),
                                       state=np.zeros(state_dim, np.float32))  # fmt: skip
            async for _ in session.infer(obs):
                pass
        for chat in (StreamingChat(text="What do you see?", observation=obs), StreamingChat(text="And then?", observation=obs)):
            async for _ in session.infer_chat(chat):
                pass
    finally:
        await session.close()


DEFAULT_CAMERAS = ("base_0_rgb=540x960", "left_wrist_0_rgb=360x640", "right_wrist_0_rgb=360x640")


DFLASH_ROW_HEADROOM = 32  # 2 x speculative_num_draft_tokens (16): DFLASH's over-allocation per request


def graph_config(policy: Policy, shapes, max_clients: int, prefill: str) -> dict:
    """Decode graphs for 1..max_clients running sessions; prefill token buckets for 1..max_clients observations
    arriving in one scheduler step (asynchronous clients coalesce into whatever batch is waiting)."""
    from ora.inference.streaming.backend import StreamingObservation

    images = tuple(np.zeros(shape, np.uint8) for shape in shapes)
    st = policy.norm_stats.state
    state = np.zeros(len(st["q01"] if "q01" in st else st["mean"]), np.float32)
    obs = StreamingObservation(observation_seq=0, capture_time_ns=0, deadline_budget_ms=1e3, images=images, state=state)
    tokens = policy.prepare_gpu(obs, None).input_ids.numel() + 64  # + varying state text and the opening prompt
    up = lambda n: -(-n // 64) * 64  # noqa: E731
    cfg = {"decode": {"backend": "full", "bs": list(range(1, max_clients + 1))}}
    if prefill != "off":
        buckets = sorted({up(k * tokens) for k in range(1, max_clients + 1)} | {64, 256})
        cfg["prefill"] = {"backend": prefill, "bs": buckets}
        if prefill == "full":
            cfg["prefill"]["full_prefill_max_req"] = max_clients
    logger.info("cuda graphs: %s (observation ~%d tokens)", cfg, tokens)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18060)
    ap.add_argument("--max-clients", type=int, default=10, help="concurrent robot sessions (SGLang running requests)")
    ap.add_argument("--max-context-tokens", type=int, default=65536, help="per-session resident context (64k default)")
    ap.add_argument("--max-text-tokens", type=int, default=2048)
    ap.add_argument("--sampling", default="0.1,10,0.6,25", help="default text_T,text_k,action_T,action_k (route token is greedy)")
    ap.add_argument("--yam-ports", default="", help="YAM /act ports, one robot each: 8202-8211 or 8202,8203")
    ap.add_argument("--no-ws", action="store_true", help="serve only the YAM /act ports, not the streaming WebSocket")
    ap.add_argument("--backend-socket", default=None, help="Unix socket for omni_yam.front (no bridges spawned)")
    ap.add_argument("--camera", action="append", default=None, help="KEY=HxW, repeated (default robot sizes)")
    ap.add_argument("--mem-fraction", type=float, default=0.7)
    ap.add_argument("--prefill-graph", choices=("full", "breakable", "off"), default="full",
                    help="CUDA-graph the prefill: full = one graph per token bucket (no per-layer Python)")
    ap.add_argument("--engine-json", default="{}", help='extra SGLang Engine kwargs, e.g. {"disable_overlap_schedule": false}')
    ap.add_argument("--quantization", default=None, help="SGLang weight quantization, e.g. fp8 (online, from the BF16 checkpoint)")
    ap.add_argument("--deterministic", action="store_true", help="RL's batch-invariant kernels + per-turn seeds (slower)")
    ap.add_argument("--dflash", type=Path, default=None, help="DFlash2 drafter dir (SGLang DFLASH) for reasoning")
    ap.add_argument("--chunked-prefill", type=int, default=16384, help="RL uses 256 (bitwise determinism); serving wants one chunk per observation")
    ap.add_argument("--prevent-repeated-action-turns", action=argparse.BooleanOptionalAction, default=True,
                    help="TRT repeat guard: resample an action token that would repeat the previous turn's prefix")
    ap.add_argument("--adaptive-action-temperature", action=argparse.BooleanOptionalAction, default=True,
                    help="TRT rule: +0.1 action temperature after a repeat (max 1.0), -0.1 after a natural turn")
    ap.add_argument("--force-opening-reasoning", action=argparse.BooleanOptionalAction, default=True,
                    help="the episode's first turn is a reasoning turn (TRT streaming contract)")
    ap.add_argument("--max-image-tokens", type=int, default=4096,
                    help="clients may declare other camera shapes up to this many image tokens (0: exact --camera)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid>: dump every thread's stack
    checkpoint = args.checkpoint.resolve(strict=True)

    from ora.inference.checkpoint import stored_precision

    precision = stored_precision(checkpoint)
    if precision in ("fp8", "nvfp4"):
        quantization = {"fp8": "fp8", "nvfp4": "modelopt_fp4"}[precision]
        if args.quantization and args.quantization != quantization:
            ap.error(f"{precision} policy requires --quantization {quantization}")
        args.quantization = quantization
        mode = "mixed" if precision == "nvfp4" else "fp8"
        if os.environ.get("PLAYGROUND_PRECISION", mode) != mode:
            ap.error(f"{precision} policy requires playground precision {mode}")
        os.environ["PLAYGROUND_PRECISION"] = mode
        if precision == "nvfp4":
            os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "ora_sglang_mixed"
            os.environ.setdefault("SGLANG_DISABLE_SILU_FP4_QUANT_FUSION", "1")
            os.environ.setdefault("SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16", "0")
            os.environ.setdefault("SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION", "0")

    from sglang import Engine

    from ora.inference.streaming.server import StreamingInferenceServer, StreamingServerCfg
    from ora.rl.rollout.sglang_serving import _ENGINE_CONTEXT_HEADROOM, SglangServingCfg, validate_serving_runtime
    from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg

    validate_serving_runtime()
    os.environ.setdefault("PYTHONPATH", "")
    if "overlay" not in os.environ["PYTHONPATH"]:
        raise SystemExit("launch through run.sh: the scheduler needs overlay/sitecustomize.py on PYTHONPATH")
    policy = Policy(checkpoint, max_input_tokens=args.max_context_tokens)
    session_cfg = Qwen35SglangSessionCfg(
        protocol=policy.protocol, temperature=1.0, max_text_tokens=args.max_text_tokens,
        max_context_tokens=args.max_context_tokens, newline_token_id=policy.newline_token_id,
        image_token_id=policy.image_token_id, hidden_size=policy.hidden_size, capture_visual_features=False,
    )  # fmt: skip
    # OMNI_ATTENTION_BACKEND=flashinfer: FlashAttention-3 is built for SM80/SM90, later GPUs (SM100, SM120) can run the
    # FlashInfer backend instead (scripts/playground.sh PLAYGROUND_ENGINE_PROFILE=fast sets it there)
    backend = os.environ.get("OMNI_ATTENTION_BACKEND") or "fa3"
    serving = SglangServingCfg(max_context_tokens=args.max_context_tokens, max_running_requests=args.max_clients,
                               max_total_tokens=(args.max_context_tokens + _ENGINE_CONTEXT_HEADROOM + (DFLASH_ROW_HEADROOM if args.dflash else 0))
                               * args.max_clients,
                               mem_fraction_static=args.mem_fraction, attention_backend=backend)  # fmt: skip
    settings = serving.engine_settings(checkpoint)
    shapes = tuple((*map(int, c.split("=")[1].split("x")), 3) for c in (args.camera or DEFAULT_CAMERAS))
    settings["cuda_graph_config"] = graph_config(policy, shapes, args.max_clients, args.prefill_graph)
    if args.dflash:
        if args.prefill_graph == "full":
            raise SystemExit("--dflash: use --prefill-graph breakable (full was not validated with DFLASH)")
        settings.update(speculative_algorithm="DFLASH", speculative_draft_model_path=str(args.dflash.resolve(strict=True)),
                        speculative_num_draft_tokens=16)  # fmt: skip
        # DFLASH spec-v2 allocates committed + 2 blocks and verifies up to max_ctx + 15: without these rows a session
        # near its budget writes past its req_to_token row (into a neighbour's first slots, or past the tensor) and the
        # verify graph reads past its page table (the illegal memory access). Reproduced at 8192 ctx; 0 overruns with it.
        assert DFLASH_ROW_HEADROOM == 2 * settings["speculative_num_draft_tokens"]
        settings["context_length"] += DFLASH_ROW_HEADROOM
        os.environ.setdefault("DFLASH_CHAIN_MODE", "optimistic")  # needs the processor clamp above
    settings.update(chunked_prefill_size=args.chunked_prefill, enable_deterministic_inference=args.deterministic)
    settings["mm_feature_transport"] = "cuda_ipc"  # GPU pixels go to the scheduler by CUDA IPC, not pickle
    # exact (unpadded, same kernels) CUDA graphs of the ViT blocks + merger per camera layout: ~280 launches -> 1
    settings["one_model_vision_tail_graph"] = os.environ.get("OMNI_VISION_GRAPH", "1" if backend == "fa3" else "0") == "1"
    # OMNI_VISION_ATTENTION=fa4: the vision encoder's attention. SGLang takes FA3 on SM90 and FA4 on SM100 by itself and
    # a generic Triton kernel on anything newer, where FA4 runs as well (SM120: 12.7 -> ~2 ms of the encoder per
    # 3-camera observation; the fast profile sets it)
    if os.environ.get("OMNI_VISION_ATTENTION"):
        settings["mm_attention_backend"] = os.environ["OMNI_VISION_ATTENTION"]
    ej = args.engine_json
    settings.update(json.loads(open(ej[1:]).read() if ej.startswith("@") else ej))
    if args.quantization:
        settings["quantization"] = args.quantization
        if args.dflash and os.environ.get("PLAYGROUND_PRECISION") == "fp8":
            settings["speculative_draft_model_quantization"] = "fp8"
        if args.quantization == "modelopt_fp4":
            settings.update(speculative_draft_model_quantization="unquant", fp4_gemm_runner_backend="flashinfer_cutlass")
    # first tokens of turns the session keeps (read by the scheduler's overlay): reasoning and direct chat replies
    os.environ["OMNI_KEEP_ROUTES"] = f"{policy.protocol.think_token_id},{policy.reply_start_id}"
    # every token an action-turn verify row can emit (slots 1.., forced suffix, guard terminal): overlay/action_head.py
    pr = policy.protocol
    vocab = {t for slot in pr.action_schedule[1:] for t in slot} | {pr.stop_token_id, policy.newline_token_id,
                                                                     policy.terminal_id, policy.terminal_b_id}
    os.environ["OMNI_ACTION_VOCAB"] = ",".join(map(str, sorted(vocab)))
    engine = Engine(**settings)
    cfg = policy.model_cfg
    s = args.sampling.split(",")
    backend = SglangBackend(engine, policy, session_cfg, (float(s[0]), int(s[1]), float(s[2]), int(s[3])),
                            prevent_repeats=args.prevent_repeated_action_turns,
                            adaptive_action_temperature=args.adaptive_action_temperature,
                            force_opening_reasoning=args.force_opening_reasoning)  # fmt: skip
    image_processor = policy.adapter.processor.image_processor

    def image_tokens(shape) -> int:  # model tokens of one camera image (processor resize grid, merged)
        return image_processor.get_number_of_image_patches(shape[0], shape[1], {}) // image_processor.merge_size**2

    server = StreamingInferenceServer(
        backend,
        StreamingServerCfg(
            checkpoint_sha256="sglang", config_sha256="sglang", camera_keys=CAMERAS, camera_shapes=shapes,
            state_dim=len(policy.norm_stats.state["q01"] if "q01" in policy.norm_stats.state else policy.norm_stats.state["mean"]),
            action_space_id=EMBODIMENT, action_horizon=cfg.emitted_action_horizon, action_dim=20,
            replan_stride=cfg.trained_replan_stride, action_start_offset_steps=cfg.trained_action_start_offset_steps,
            max_context_tokens=args.max_context_tokens, host=args.host, port=args.port,
            max_image_tokens=args.max_image_tokens or None,
        ),
        image_tokens=image_tokens,
    )  # fmt: skip
    server._session_slot = asyncio.BoundedSemaphore(args.max_clients)  # the TRT server admits 1; SGLang has N sessions
    ports = [p for part in args.yam_ports.split(",") if part
             for p in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])]
    if len(ports) > args.max_clients:
        raise SystemExit(f"{len(ports)} YAM ports > --max-clients {args.max_clients}")
    loop = asyncio.new_event_loop()
    t0 = time.perf_counter()
    loop.run_until_complete(warm_up(backend, shapes, server.config.state_dim))
    print(f"warm-up episode done in {time.perf_counter() - t0:.1f} s", flush=True)
    bridges = []
    if ports or args.backend_socket:  # engine <- front (omni_yam.front) or per-robot bridges, over a Unix socket
        from omni_yam.remote import serve_backend

        sock = args.backend_socket or os.path.join(os.environ.get("TMPDIR", "/tmp"), f"omni-engine-{args.port}.sock")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(sock)
        unix_server = loop.run_until_complete(serve_backend(backend, sock))  # noqa: F841 (keep it listening)
    if ports:  # legacy: each robot its own bridge process (/health /reset /act, IK)
        import subprocess

        for port in ports:
            bridges.append(subprocess.Popen([sys.executable, "-m", "omni_yam.bridge", "--socket", sock,
                                             "--host", args.host, "--port", str(port)]))  # fmt: skip
        import socket

        probe = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        for port in ports:  # ready = every robot port accepts connections
            while True:
                try:
                    socket.create_connection((probe, port), 1).close()
                    break
                except OSError:
                    if any(b.poll() is not None for b in bridges):
                        raise SystemExit("a YAM bridge process exited during startup")
                    time.sleep(0.5)
    if not args.no_ws:
        logger.info("serving %s on ws://%s:%d with up to %d concurrent sessions", checkpoint, args.host, args.port, args.max_clients)
        async def bind():  # bind now, so a taken port fails startup instead of leaving a silently dead task
            return await server.serve().__aenter__()

        ws_server = loop.run_until_complete(bind())  # noqa: F841 (keep it listening)
    print("OMNI_READY", flush=True)
    loop.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
