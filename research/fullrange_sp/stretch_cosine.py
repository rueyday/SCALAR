"""Stretch a finished CosineAnnealingWarmRestarts run to more epochs (v114-style, written again 2026-11-11 for v123 -> 300).
Patches a COPY of a trainer checkpoint so that `train.py --resume <out> --epochs N` continues at epoch ck['epoch']+1 with the LR of a
cosine over N+1 epochs (T_0 = N+1, eta_min 1e-6, base LR from the checkpoint), instead of the warm restart at T_0 (LR back to base).
    python stretch_cosine.py <checkpoint.pth> <out.pth> <N>"""
import math, sys, torch
src, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
ck = torch.load(src, map_location='cpu', weights_only=False)
sd = ck['scheduler']; T0 = N + 1; e = ck['epoch'] + 1          # next epoch to train = steps already taken
base, eta = sd['base_lrs'][0], sd['eta_min']
lr = eta + (base - eta) * (1 + math.cos(math.pi * e / T0)) / 2
print(f"{src}: epoch {ck['epoch']} done, old T_0 {sd['T_0']} T_cur {sd['T_cur']} last_lr {sd['_last_lr']} -> T_0 {T0}, T_cur {e}, lr {lr:.3e}")
sd.update(T_0=T0, T_i=T0, T_cur=e, last_epoch=e, _last_lr=[lr] * len(sd['base_lrs']))
for g in ck['optimizer']['param_groups']:
    g['lr'] = lr
torch.save(ck, out)
# check: a fresh scheduler as the trainer builds it, loaded from the patch, gives this LR and decays to eta at epoch N
m = torch.nn.Linear(1, 1); o = torch.optim.Adam(m.parameters(), lr=base)
s = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(o, T_0=T0, T_mult=1, eta_min=eta); s.load_state_dict(sd)
for g in o.param_groups: g['lr'] = lr
lrs = [s.get_last_lr()[0]]
for _ in range(e, N): o.step(); s.step(); lrs.append(s.get_last_lr()[0])
print(f"check: epoch {e} lr {lrs[0]:.3e}, epoch {(e + N) // 2} lr {lrs[(N - e) // 2]:.3e}, epoch {N} lr {lrs[-1]:.3e}")
