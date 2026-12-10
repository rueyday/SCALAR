#!/usr/bin/env python3
"""Rescale a CosineAnnealingWarmRestarts checkpoint to a new PEAK (base) LR, keeping T_0 and the epoch.
    python rescale_cosine.py <ckpt> <out> <new_base_lr>
The next epoch then runs at eta + (base' - eta)(1 + cos(pi e / T_0)) / 2 instead of the old curve (v128, 2026-11-13: v127's 1e-3 peak -> 5e-4)."""
import math, sys, torch
src, out, base = sys.argv[1], sys.argv[2], float(sys.argv[3])
ck = torch.load(src, weights_only=False, map_location='cpu')
sd = ck['scheduler']; T0, e, eta = sd['T_0'], ck['epoch'] + 1, sd['eta_min']
lr = lambda b, x: eta + (b - eta) * (1 + math.cos(math.pi * x / T0)) / 2
old = sd['base_lrs'][0]
sd['base_lrs'] = [base] * len(sd['base_lrs']); sd['_last_lr'] = [lr(base, sd['T_cur'])] * len(sd['base_lrs'])
for g in ck['optimizer']['param_groups']:
    g['initial_lr'] = base; g['lr'] = lr(base, sd['T_cur'])
torch.save(ck, out)
opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=base)
s = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T0, eta_min=eta); s.load_state_dict(torch.load(out, weights_only=False)['scheduler'])
print(f"epoch {ck['epoch']} done (T_0 {T0}, T_cur {sd['T_cur']}): base {old:g} -> {base:g}; next-epoch LR {lr(old, sd['T_cur']):.3g} -> {s.get_last_lr()[0]:.3g}; "
      f"LR at epoch {T0 - 1}: {lr(base, T0 - 1):.3g}")
