#!/usr/bin/env python3
"""OUR ORDINAL ENCODER in the invariant sign-candidate frame (2026-11-20; Ruey: "I like the ordering idea").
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
_spec = importlib.util.spec_from_file_location('spn_abs', str(Path.home() / 'spn-abs/lib/model.py'))
OURS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(OURS)
M.conv_in_seq_direction_moment_knn = OURS.conv_in_ordinal
if __name__ == '__main__':
    print('OUR ORDINAL ENCODER (ordinal_f8gb + frame coordinates) in the 4-sign-candidate canonical frame', flush=True)
    C.T.main()
