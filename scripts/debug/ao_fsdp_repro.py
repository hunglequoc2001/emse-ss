import os, sys, torch, torch.distributed as dist
from torch.distributed.fsdp import fully_shard
if sys.argv[1] == "eager":
    import torch._dynamo
    torch._dynamo.config.disable = True
from torchao.optim import AdamW8bit
dist.init_process_group("nccl"); r = dist.get_rank(); torch.cuda.set_device(r)
torch.manual_seed(0)
m = torch.nn.Sequential(*[torch.nn.Linear(1024, 1024) for _ in range(4)]).cuda().to(torch.bfloat16)
for l in m: fully_shard(l)
fully_shard(m)
o = AdamW8bit(m.parameters(), lr=1e-4, bf16_stochastic_round=True)
x = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
for s in range(20):
    for g in o.param_groups: g["lr"].fill_(1e-4)
    loss = m(x).float().pow(2).mean(); loss.backward(); o.step(); o.zero_grad()
    if r == 0 and s % 5 == 0: print(sys.argv[1], s, round(loss.item(), 5), flush=True)
dist.destroy_process_group()
