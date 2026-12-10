#!/usr/bin/env python3
"""OUR ORDINAL ENCODER in the pair-level kernel-correlation frame (2026-11-21; Ruey: "I would prefer if we have a unique encoder").
= train_pn_kc.py (T+s coordinates, map 2 rotated into map 1's by the kernel-correlation estimate, map 1's PCA frame) with
PlueckerNet's DGCNN encoder replaced by ours (~/spn-abs conv_in_ordinal: ordinal shells + Graff + bin summaries + frame coordinates
per line and per shell).  Attention, Sinkhorn, loss, recipe: PlueckerNet's (the same pieces our model uses)."""
import importlib.util
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_pn_kc as K  # noqa: E402
M = K.pn_model._import_pn()
_spec = importlib.util.spec_from_file_location('spn_abs', str(Path.home() / 'spn-abs/lib/model.py'))
OURS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(OURS)
M.conv_in_seq_direction_moment_knn = OURS.conv_in_ordinal
if __name__ == '__main__':
    print('OUR ORDINAL ENCODER in the kernel-correlation pair frame', flush=True)
    K.T.main()
