"""Per-QUERY-MAP accuracy (Ruey 2026-11-22: a stricter filter, "independent per map, ignore the reference"): the share of the
SLAM map's lines lying on the TRUE surface under the map's GT pose -- space: mean distance of 5 samples per line to the CAD
mesh < 0.15 (the space GT-rule perp); Spires: distance to the TLS cloud < 0.25 (the Spires GT-rule perp). Reference line maps
are not used. One score per query map; the evaluator drops pairs whose query map scores below MAP_GATE.
Inputs: evaluation/oracle_diag/{space,spires}_surface.json (space_surface.py / spires_surface.py). Output: test_data/query_map_quality.json
{"space": {"<model>__<pass>": share}, "spires": {"<walk>__q<i>": share}}."""
import json, numpy as np
R = "/home/rueyday/scale-aware-cross-modal-registration"
out = {"space": {}, "spires": {}}
for x in json.load(open(f"{R}/evaluation/oracle_diag/space_surface.json")):
    m = "__".join(x["pid"].split("__")[:2]); v = float((np.array(x["q_surf"]) < 0.15).mean())
    assert out["space"].setdefault(m, v) == v           # the same map scores the same in every pair
for x in json.load(open(f"{R}/evaluation/oracle_diag/spires_surface.json")):
    out["spires"][x["pid"]] = float((np.array(x["dsurf"]) < 0.25).mean())
json.dump(out, open(f"{R}/test_data/query_map_quality.json", "w"), indent=0)
for k, d in out.items():
    a = np.array(list(d.values())); print(k, len(a), "maps; kept at 0.3 / 0.5:", int((a >= .3).sum()), int((a >= .5).sum()))
