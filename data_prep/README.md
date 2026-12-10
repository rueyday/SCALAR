# data_prep/ — building the three evaluation cells

Every cell is a set of **pairs**: a monocular SLAM line map (the *query*, unknown scale) and a metric reference line
map, with a ground-truth Sim(3) `x_ref = s R x_query + t` and the GT line correspondences. All three cells follow the
same rules:

- **Query** = Structure-PLP-SLAM's native monocular line map (`third_party/Structure-PLP-SLAM`, build notes in
  [structure_plp_slam_build.md](structure_plp_slam_build.md)). Never triangulated by us, never merged.
- **Inclusion = a valid GT pose only**, never map content: a map is kept when ≥ 10 keyframes match GT poses, the
  keyframe-orientation residual is ≤ 10° and the centre error ≤ 10% of the trajectory extent. Maps are tried in a
  FIXED fallback order (stock config first, then more tolerant initialisers) and the first valid one is used.
- **GT correspondences** = the benchmark rule (`common/space_common.gt_corr`): < 10° apart, both endpoints within
  `perp` of the reference line, overlap > 0.3.
- **Pair files** (`.npz`): `q1 q2` query segments (query frame), `r1 r2` reference segments, `s_gt R_gt t_gt`, `qi ri`
  GT correspondences, `perp`, `usable`. Every raw segment is kept; the evaluator draws a uniform 4000 per map.

Outputs go to `test_data/` and `evaluation/` (both git-ignored, ~180 GB together). All commands run from the repo root
in the `torch5090` conda env (Python 3.11). Heavy steps should run in a capped unit, e.g.
`systemd-run --user -p MemoryMax=16G -p OOMPolicy=continue --working-directory=$PWD bash <script>`.

```
data_prep/
├── common/    shared by all cells: space_common (GT rule, db reader, Umeyama), line_prep (segments -> Plücker),
│              build_lidar_maps_scannetpp_crease (edge points + segment grower), make_splp_variants (SLAM configs),
│              recap_pairs (raw "all segments" pair sets)
├── indoor/    ScanNet++  (rendered laser-mesh lines -> phone video)
├── outdoor/   Oxford Spires  (TLS lines + reference merge -> handheld camera)
└── space/     SISIFOS spacecraft  (CAD / simulated flash LiDAR -> rendered camera)
```

| cell | pairs | reference | final pair set |
|---|---|---|---|
| indoor | 948 | rendered-mesh lines | `evaluation/pairs_gt/scannetpp_render/` |
| outdoor | 77 submap + 20 full walk | TLS lines + reference-only merge (`ref_v1m`), submaps cropped to their quarter + 30 m | `test_data/spires/pairs_v1m_q30/` |
| space | being rebuilt (realistic render set, 2026-11-24) | CAD lines / flash-LiDAR lines | `test_data/space/pairs_best_cap4000_all/` |

## Indoor — ScanNet++

Needs ScanNet++ access (token from the dashboard; never commit it) and the DeepLSD weights in `weights/deeplsd_md.tar`.

```bash
bash data_prep/indoor/fetch_scannetpp.sh <data_download.zip>         # download (the zip comes from the dashboard)
python data_prep/indoor/prep_scannetpp.py --scenes 1018               # iPhone streams -> TUM (15 fps) + GT poses
python data_prep/indoor/make_splp_configs.py                          # Structure-PLP-SLAM configs per scene
bash data_prep/indoor/run_splp_maps.sh                                # stock mono line maps (SLAM build2/!) -> evaluation/mono_maps/SPLP
bash data_prep/indoor/splp_sweep.sh                                   # tolerant initialisers / 30 fps retries (fallback maps)
python data_prep/indoor/build_scannetpp_pairs_gt.py --procs 8         # GT-pose rule, fixed map fallback -> pairs_gt/scannetpp
python data_prep/indoor/scannetpp_render_lines.py --views virtual --n_views 240 \
    --scenes <scenes.txt> --out evaluation/lidar_maps_scannetpp_render  # one process per scene (DeepLSD leaks memory)
python data_prep/indoor/build_scannetpp_pairs_ref.py \
    --ref evaluation/lidar_maps_scannetpp_render --out evaluation/pairs_gt/scannetpp_render
```

Funnel: 1018 scenes downloaded → 956 with a laser mesh → 948 with a valid GT pose (8 fail under every SLAM config).
The rendered reference raycasts the laser mesh from 240 virtual cameras placed from the mesh alone, runs DeepLSD on
the shaded render, keeps segments on a depth jump or a > 25° crease, fits them in 3D and fuses them across views.
`pack_scannetpp.sh` and `_scannetpp_fill_config.py` are download helpers; `validate_splp_maps.py` holds the
map-validity helpers the pair builder imports.

## Outdoor — Oxford Spires

Needs the Oxford Spires release (Hugging Face `ori-drs/oxford_spires_dataset`, ~1.3 TB in full; the script fetches
only what the cell uses).

```bash
python data_prep/outdoor/download_spires.py --root ~/datasets/oxford_spires --cams cam0
python data_prep/outdoor/make_gt.py <walk>                  # walks without gt-tum.txt: register VILENS SLAM to the TLS map
python data_prep/outdoor/spires_to_tum.py <walk>            # images + GT -> TUM sequence
python data_prep/outdoor/pipeline.py quarters               # split each walk into four submap units
python data_prep/outdoor/pipeline.py slam --jobs 3          # stock Structure-PLP-SLAM maps
python data_prep/outdoor/pipeline.py refs                   # TLS reference lines per walk (2 cm site cache)
python data_prep/outdoor/pipeline.py pairs --frontend best --cap 4000
python data_prep/outdoor/pipeline.py tuned --jobs 3 --cap 4000   # tolerant SLAM on units without a valid map
python data_prep/outdoor/pipeline.py pairs --frontend best --cap 4000
python data_prep/common/recap_pairs.py --rule all --domains spires
python data_prep/outdoor/outdoor_refs.py refs               # + reference-only merge (10°, 1%, gap 2%) -> arm v1m
cp -r evaluation/spires_ref_arms/v1m test_data/spires/ref_v1m
python data_prep/outdoor/build_pairs_ref.py --ref test_data/spires/ref_v1m --out test_data/spires/pairs_v1m_q30 --crop 30
```

`rebuild_cell.sh` and `extend_extra.sh` run the first part end to end (resumable). The merge (`merge_study.Merger`)
is applied to the reference only; query maps are never merged. A submap pair keeps the reference segments whose
midpoint lies in its quarter's GT trajectory box + 30 m. Background: [spires_cell_rebuild.md](outdoor/spires_cell_rebuild.md).

## Space — SISIFOS (realistic render set, 2026-11-24)

Needs SISIFOS with its bundled Blender 4.5 (`~/SISIFOS`) and the NASA 3D Resources GLB models in `~/SISIFOS/assets/models_nasa`
(55 models). The old target-masked cell (2026-11-02) was deleted; the space cells are being rebuilt from a realistic render set.

**1. Render once and store** (the heavy GPU step; days on one job):
```bash
blender -b -P data_prep/space/build_sisifos_assets.py -- --glb_dir ~/SISIFOS/assets/models_nasa \
    --sisifos ~/SISIFOS --mesh_out test_data/space/models --size 10         # metric body-frame meshes
python data_prep/space/make_configs_real.py --models <m1,...> --passes A,B,C,D --tag real   # 10 Hz x 40 s, every effect on
systemd-run --user --unit space-render -p MemoryMax=12G -p OOMPolicy=continue -p WorkingDirectory=$PWD \
    bash data_prep/space/render_store.sh                                    # -> /mnt/crucial/space_real/<seq>.tar
```
`render_store.py`: passes A/C get an Earth-view trajectory (`earthview.py`: chaser raised 35-70 deg above the target, camera
looks down at the Earth; SISIFOS's own EARTH_BACKGROUND_ENABLE puts the chaser below the target), Earth + clouds + atmosphere,
stars, motion blur, glare, 32 spp, OptiX denoising (`blender_denoise.py`). Each sequence tar holds UNMASKED, noise-free
frames (lossless WebP), a 1-bit target mask per frame, `gt_tum.txt` (camera -> body G, self-checked), `K.txt`, `meta.json`;
`test_data/space/seq/<seq>/` keeps the metadata and thumbnails.

**2. Query and reference maps** (to be decided; the tools below are the 2026-11-02 pipeline): unpack a tar, convert frames
(`sisifos_to_tum.add_noise` = shot + read sensor noise; masking optional), then `run_mono_maps.py` / `run_mono_variants.py`
(Structure-PLP-SLAM, GT-pose rule), `build_references.py cad|flash`, `build_pairs.py --frontend best --cap 4000`,
`data_prep/common/recap_pairs.py --rule all --domains space`. Cases: `cad`, `flash_same`, `flash_cross`. The flash simulator's
surface classes are a stochastic model, not material-derived (the GLBs carry no usable reflectance) — say so wherever it is
reported.
