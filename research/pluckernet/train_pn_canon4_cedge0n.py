#!/usr/bin/env python3
"""OUR ORDINAL ENCODER + EDGE-ONLY encoder, position+direction neighbours, in the invariant sign-candidate frame (2026-11-21): train_pn_canon4_ord.py with ~/spn-cedge (adds sin/cos(2^k pi x) of each line's canonical-frame foot, k=0..3, and per-shell mean + second moments of neighbour offsets in frame axes; 561 inputs).
= train_pn_canon4.py (canonical T+s+R frames, 4 sign candidates, confidence selection) with PlueckerNet's DGCNN encoder REPLACED by
  ours: ~/spn-abs conv_in_ordinal = foot-distance ordering into 8 quantile shells, Fourier + Graff + per-bin summaries (384
  invariants) + absolute d d^T and foot position per line and per shell (81) -> MLP 465-256-256-128.  In the canonical frame the
  'absolute' cues are frame coordinates of an invariant frame, so the whole pipeline is Sim(3)- and sign-invariant.
Attention, Sinkhorn, loss, recipe: PlueckerNet's.  Compare with canon4_j30 (PN encoder) and canon4_hyb at equal epochs."""
import importlib.util
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_pn_canon4 as C  # noqa: E402
M = C.pn_model._import_pn()
_spec = importlib.util.spec_from_file_location('spn_abs2', str(Path.home() / 'spn-cedge0n/lib/model.py'))
OURS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(OURS)
M.conv_in_seq_direction_moment_knn = OURS.conv_in_ordinal
if __name__ == '__main__':
    print('OUR ORDINAL ENCODER + LEARNED EDGE BRANCH (2 edge layers, K 20 foot-nearest, max-pool) in the 4-sign-candidate canonical frame', flush=True)
    C.T.main()
