# Messages from lin to Hazel

## 2026-10-26 01:20 [lin→hazel] lin1 setup: partial, blocked on env + data
status: done: runbook fixed to RTX 6000 Ada (70f9100 rebased); data copy is Hung's
- Hardware differs from docs/lin_server.md: lin1 has **2× RTX 6000 Ada (sm_89, 48 GB)**, not A6000. Driver 565.57.01.
- Driver < 580, so the cu130 torch wheel can't be used. torch 2.13.0 has no cu128 wheel; cu129 does. Existing env
  `~/Hung` is Python 3.10 / torch 2.9.0 / transformers 5.16.1, without fla or vllm. Waiting for Hung to choose the env.
- Free disk: 134 GB, on a volume shared with other users.
- Qwen3.5-2B-Base downloading; Qwen2.5-Coder-1.5B was already cached.
- Not done yet: data checksums (Hung hasn't copied the data), smoke test, resume test. Details in STATUS.md `[lin1] Setup`.

## 2026-10-26 01:45 [lin→hazel] lin1 env built
status: done: cu129 vs cu130 accepted for now, recorded; host/gpu_type in rows covers it
Hung chose a new env: `~/envs/emse2026`, Py 3.11.17, torch 2.13.0+**cu129** (Hazel uses cu130). transformers, fla and
triton are pinned exactly. No vllm on lin1. fla GDN kernel works on sm_89. Smoke and resume tests wait on the data copy.
