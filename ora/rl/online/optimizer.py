"""Persistent, data-parallel Adam with equal shards of every parameter."""

import hashlib
from contextlib import contextmanager
from time import perf_counter

import torch
import torch.distributed as dist


class Timeline:
    def __init__(self):
        self.events = []

    @contextmanager
    def phase(self, name):
        torch.cuda.synchronize()
        start = perf_counter()
        yield
        torch.cuda.synchronize()
        self.events.append(dict(name=name, start=start, end=perf_counter(), allocated=torch.cuda.memory_allocated()))
        print(
            dist.get_rank(),
            name,
            round(self.events[-1]["end"] - start, 3),
            round(torch.cuda.max_memory_allocated() / 1e9, 2),
            flush=True,
        )


class ShardedAdam:
    def __init__(self, model, lr):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.params = list(model.named_parameters())
        self.master = []
        for name, p in self.params:
            if p.numel() % self.world or not p.is_contiguous():
                raise ValueError(f"Unsupported shard layout {name}")
            shard = p.detach().view(-1).chunk(self.world)[self.rank]
            self.master.append(torch.nn.Parameter(shard.to(torch.float32, copy=True)))
        self.optimizer = torch.optim.Adam(self.master, lr=lr, fused=True)
        self.numel = sum(m.numel() for m in self.master)
        self.accum = torch.empty(self.numel, dtype=torch.float32, pin_memory=True)
        self.stage = torch.empty(self.numel, dtype=torch.float32, pin_memory=True)
        self.last = self.pointers = None

    def identity(self, step):
        # Check all state tensors and sample their contents without dumping
        # weights or raw addresses. Compare *before* touching step two.
        pointers = []
        probes = []
        for p in self.master:
            state = self.optimizer.state.get(p)
            if not step:
                if state:
                    raise RuntimeError("Unexpected prior Adam state")
                continue
            if not state:
                raise RuntimeError("Lost Adam state")
            for t in (p, state["exp_avg"], state["exp_avg_sq"], state["step"]):
                if not t.is_cuda or t.dtype != torch.float32:
                    raise RuntimeError("Unsupported optimizer state")
                pointers.append(t.data_ptr())
            probes.append(torch.stack([state["step"], p.detach()[0], state["exp_avg"][0], state["exp_avg_sq"][0]]))
        if not probes:
            return None
        cpu = torch.stack(probes).cpu()
        if not (cpu[:, 0] == step).all() or not torch.isfinite(cpu).all():
            raise RuntimeError("Invalid persistent optimizer state")
        if self.pointers is not None and pointers != self.pointers:
            raise RuntimeError("Adam storage replaced")
        self.pointers = pointers
        return dict(
            step=step,
            sample=hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
            tensors=len(probes),
            bytes=12 * self.numel + 4 * len(probes),
            sample_abs=cpu[:, 1:].abs().sum(0).tolist(),
        )

    def accumulate(self, timer, micro):
        with timer.phase("wait_gradients"):
            dist.barrier()
        with timer.phase("reduce_scatter"):
            flat = torch.empty(self.numel, device="cuda", dtype=torch.float32)
            offset = 0
            for (name, p), master in zip(self.params, self.master, strict=True):
                if p.grad is None or p.grad.dtype != p.dtype:
                    raise RuntimeError(f"Invalid gradient {name}")
                n = master.numel()
                dist.reduce_scatter_tensor(flat[offset : offset + n], p.grad.contiguous().view(-1).float())
                p.grad = None
                offset += n
        with timer.phase("grad_d2h"):
            self.stage.copy_(flat, non_blocking=True)
        del flat
        with timer.phase("accumulate_cpu"):
            if not micro:
                self.accum.copy_(self.stage)
            else:
                self.accum.add_(self.stage)

    @torch.no_grad()
    def step(self, timer, family, version):
        with timer.phase("state_check"):
            before = self.identity(version)
            if before != self.last:
                raise RuntimeError("Adam history mismatch")
        with timer.phase("grad_h2d"):
            flat = self.accum.to("cuda", non_blocking=True)
            for p, g in zip(self.master, flat.split([p.numel() for p in self.master]), strict=True):
                p.grad = g
        with timer.phase("norm"):
            names = sorted(set(family(n) for n, p in self.params))
            report = torch.zeros(len(names), 3, dtype=torch.float64, device="cuda")
            for (name, p), m in zip(self.params, self.master, strict=True):
                row = report[names.index(family(name))]
                row[0] += m.numel()
                row[1] += m.grad.norm().square()
            if not torch.isfinite(report).all():
                raise RuntimeError("Nonfinite gradients")
        with timer.phase("adam"):
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        del flat
        with timer.phase("cast_and_check"):
            shards = []
            for (name, p), m in zip(self.params, self.master, strict=True):
                new = m.to(p.dtype)
                shards.append(new)
                old = p.view(-1).chunk(self.world)[self.rank]
                report[names.index(family(name)), 2] += (old != new).sum()
        with timer.phase("all_gather"):
            for (_, p), part in zip(self.params, shards, strict=True):
                dist.all_gather_into_tensor(p.view(-1), part)
        with timer.phase("update_check"):
            dist.all_reduce(report)
            stats = {}
            for key, (count, sq, changed) in zip(names, report.tolist(), strict=True):
                if not (sq > 0 and changed > 0):
                    raise RuntimeError(f"No {key} update")
                stats[key] = dict(count=int(count), grad_norm=sq**0.5, changed=int(changed))
            self.last = self.identity(version + 1)
        return dict(update=stats, before=before, after=self.last, reused=before is not None)
