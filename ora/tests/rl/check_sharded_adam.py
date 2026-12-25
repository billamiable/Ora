"""torchrun --standalone --nproc-per-node 4 -m ora.tests.rl.check_sharded_adam"""

import os

import torch
import torch.distributed as dist

from ora.rl.online.optimizer import ShardedAdam, Timeline


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", int(os.environ["LOCAL_RANK"])))
    try:
        m = torch.nn.Module()
        m.x = torch.nn.Parameter(torch.zeros(256, dtype=torch.bfloat16, device="cuda"))
        m.y = torch.nn.Parameter(torch.zeros(64, dtype=torch.float32, device="cuda"))
        opt = ShardedAdam(m, 0.01)
        ref = torch.nn.Parameter(torch.zeros(256, device="cuda"))
        dense = torch.optim.Adam([ref], lr=0.01, fused=True)
        timer = Timeline()
        for step in range(2):
            for micro in range(4):
                for p in m.parameters():
                    p.grad = torch.full_like(p, (4 * micro + dist.get_rank() + 1) * (-1) ** step)
                opt.accumulate(timer, micro)
            result = opt.step(timer, lambda name: name, step)
            ref.grad = torch.full_like(ref, 136 * (-1) ** step)
            dense.step()
            assert torch.equal(m.x, ref.bfloat16()) and torch.equal(m.y, ref[:64])
            for name in ("exp_avg", "exp_avg_sq", "step"):
                assert torch.all(dense.state[ref][name].flatten()[0] == opt.optimizer.state[opt.master[0]][name])
            assert result["reused"] == bool(step)
        print("persistent Adam matches dense", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
