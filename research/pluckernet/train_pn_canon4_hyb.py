#!/usr/bin/env python3
"""HYBRID encoder in the invariant sign-candidate frame (2026-11-20; frame-review idea 4; fork frozen).
= train_pn_canon4.py (canonical T+s+R frames, 4 sign candidates, confidence selection) with PlueckerNet's encoder replaced by
  [PlueckerNet's DGCNN branch on the canonical coordinates (128)]  ++  [our invariant per-bin features (ordinal_f8gb, 384, from
  ~/spn-graffg/lib/model.py; no learned parameters) -> MLP 384-256-128]  -> 1x1 merge 256 -> 128.  Attention, Sinkhorn, loss: theirs.
Tests whether our invariant context adds to PlueckerNet once both maps share a frame (vs canon4_j30 at equal epochs)."""
import importlib.util
import sys
from pathlib import Path
import torch
import torch.nn as nn
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_pn_canon4 as C  # noqa: E402  (patches the dataset + validation, parses --jit)
M = C.pn_model._import_pn()
_spec = importlib.util.spec_from_file_location('spn_f8gb', str(Path.home() / 'spn-graffg/lib/model.py'))
OURS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(OURS)
PN_CONV = M.conv_in_seq_direction_moment_knn


class Hybrid(nn.Module):
    def __init__(self, out_channel: int):
        super().__init__()
        self.pn = PN_CONV(out_channel)
        self.ours = OURS.conv_in_ordinal(out_channel)                      # only _features is used (parameter-free)
        del self.ours.mlp_node
        nin = (3 + 2) * self.ours.K * len(self.ours.NUMS) + (1 + self.ours.NB) * len(self.ours.NUMS)
        self.mlp_ours = M.MLP([nin, 256, out_channel])
        self.merge = M.MLP([2 * out_channel, out_channel, out_channel])

    def forward(self, x):
        with torch.no_grad():
            f = self.ours._features(x.float())
        return self.merge(torch.cat([self.pn(x), self.mlp_ours(f)], dim=1))


M.conv_in_seq_direction_moment_knn = Hybrid
if __name__ == '__main__':
    print('HYBRID encoder (PN DGCNN + ordinal_f8gb invariants) in the 4-sign-candidate canonical frame', flush=True)
    C.T.main()
