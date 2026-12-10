"""15% oracle per Spires reference variant on the GATED pairs (MAP_GATE 0.3): GT profile + strict/rot5/rot10 per config."""
import json, glob, os, numpy as np
R='/home/rueyday/scale-aware-cross-modal-registration'
Q=json.load(open(f'{R}/test_data/query_map_quality.json'))['spires']
rows=[]
for f in sorted(glob.glob(f'{R}/test_data/spires/variants/*/oracle15.json'), key=os.path.getmtime):
    v=f.split('/')[-2]; P=[r for r in json.load(open(f)) if Q[r['pid']]>=0.3]; g=np.array([r['gt'] for r in P])
    c={k:(sum(r['arms'].get(k) is not None and r['arms'][k][0]<5 and r['arms'][k][1]<10 for r in P),
          sum(r['arms'].get(k) is not None and r['arms'][k][0]<5 for r in P), sum(r['arms'].get(k) is not None and r['arms'][k][0]<10 for r in P)) for k in ('p1995','p19995')}
    print(f"{v:22s} n {len(P)} GT med {np.median(g):4.0f} <3 {int((g<3).sum()):2d} 3-9 {int(((g>=3)&(g<10)).sum()):2d} | p1995 {c['p1995']} | p19995 {c['p19995']}")
