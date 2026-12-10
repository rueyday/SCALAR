#!/usr/bin/env python3
"""eval_sem3d.py with the Graff neighbour order (graff_order.patch) for our spn: checkpoints.  Same arguments."""
import sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import eval_sem3d  # noqa: E402  (puts our lib on the path)
import graff_order  # noqa: E402
graff_order.patch()
print('neighbour order: affine Grassmannian (chordal), sigma =', __import__('os').environ.get('GRAFF_SIGMA', 'rms'), flush=True)
eval_sem3d.main()
