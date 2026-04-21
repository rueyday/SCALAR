"""
DBSCAN-based 3D line-segment merger.

DA3 back-projection produces many overlapping segments: the same scene edge
is re-detected in multiple frames and lifted to slightly different 3D
positions.  This module collapses near-duplicate segments into single
representative lines using density-based clustering.

Clustering feature
------------------
Each segment (p1, p2) is represented by a 6-D feature vector:

    f = [ d_canonical / angle_scale,   midpoint / dist_scale ]

where:
    d_canonical  — unsigned unit direction (largest component forced positive)
    angle_scale  = tan(angle_tol_rad) ≈ angle_tol_rad  for small angles
    dist_scale   = dist_tol_m

DBSCAN with eps = sqrt(2) in this normalised space therefore rejects pairs
where either the direction angle or the perpendicular inter-line distance
exceeds the respective tolerance.

Merge strategy: within each cluster the representative endpoints are the
mean of the projections of all segment midpoints onto the cluster direction,
± half the mean half-length.
"""

import numpy as np
from sklearn.cluster import DBSCAN


def _canonical_direction(d: np.ndarray) -> np.ndarray:
    """Return the unsigned canonical direction (flip so largest |component| > 0)."""
    d = d / (np.linalg.norm(d) + 1e-12)
    lead = np.argmax(np.abs(d))
    if d[lead] < 0:
        d = -d
    return d


def merge_lines(
    endpoints: list,
    angle_tol_deg: float = 5.0,
    dist_tol_m: float   = 0.05,
    min_samples: int    = 1,
) -> list:
    """
    Cluster and merge near-duplicate 3D line segments.

    Args:
        endpoints: list of (p1, p2) each being (3,) float arrays
        angle_tol_deg: max angular difference (degrees) to merge two lines
        dist_tol_m:    max perpendicular distance (metres) to merge two lines
        min_samples:   DBSCAN min_samples (1 = every point is a core point,
                       i.e. no noise rejection — useful when we want to merge
                       everything without discarding singletons)

    Returns:
        merged: list of (p1, p2) merged representative segments (fewer items)
    """
    if len(endpoints) == 0:
        return []

    angle_tol_rad = np.deg2rad(angle_tol_deg)
    angle_scale   = max(angle_tol_rad, 1e-6)
    dist_scale    = max(dist_tol_m, 1e-6)

    # ── Build feature matrix ─────────────────────────────────────────────────
    n = len(endpoints)
    features = np.zeros((n, 6), dtype=np.float32)

    midpoints  = np.zeros((n, 3), dtype=np.float32)
    directions = np.zeros((n, 3), dtype=np.float32)
    half_lens  = np.zeros(n,      dtype=np.float32)

    for i, (p1, p2) in enumerate(endpoints):
        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        mid = 0.5 * (p1 + p2)
        diff = p2 - p1
        hl   = 0.5 * np.linalg.norm(diff)
        d    = _canonical_direction(diff)

        midpoints[i]  = mid
        directions[i] = d
        half_lens[i]  = hl

        features[i, :3] = d       / angle_scale
        features[i, 3:] = mid     / dist_scale

    # ── DBSCAN ───────────────────────────────────────────────────────────────
    # eps = sqrt(2): both direction and distance components at their tolerance
    # give a combined feature distance of sqrt(1² + 1²) = sqrt(2).
    db = DBSCAN(eps=np.sqrt(2), min_samples=min_samples, algorithm='ball_tree')
    labels = db.fit_predict(features)

    unique_labels = set(labels)
    unique_labels.discard(-1)   # noise label (only present if min_samples > 1)

    merged = []

    # ── Merge each cluster ───────────────────────────────────────────────────
    for lbl in sorted(unique_labels):
        mask = labels == lbl
        dirs_c = directions[mask]      # (K, 3)
        mids_c = midpoints[mask]       # (K, 3)
        hls_c  = half_lens[mask]       # (K,)

        # Mean direction (re-canonicalise after averaging)
        d_mean = dirs_c.mean(axis=0)
        d_mean = _canonical_direction(d_mean)

        # Mean midpoint
        mid_mean = mids_c.mean(axis=0)

        # Mean half-length  (or use the span of projections for a tighter fit)
        projections = mids_c @ d_mean                 # scalar projection
        span_half   = 0.5 * (projections.max() - projections.min())
        hl_rep      = max(span_half, hls_c.mean(), 1e-4)

        p1_rep = mid_mean - hl_rep * d_mean
        p2_rep = mid_mean + hl_rep * d_mean
        merged.append((p1_rep.astype(np.float32), p2_rep.astype(np.float32)))

    # Append noise-labelled segments as-is (singleton singletons)
    if min_samples > 1:
        noise_mask = labels == -1
        for i in np.where(noise_mask)[0]:
            merged.append((
                endpoints[i][0].astype(np.float32),
                endpoints[i][1].astype(np.float32),
            ))

    return merged


def load_lineset_ply(path: str) -> list:
    """
    Load a PLY LineSet (ASCII or binary) and return a list of (p1, p2) pairs.

    Handles both the ASCII format written by line_slam.py and the
    binary_little_endian format written by Open3D (3DlineSeg.py / DA3).
    """
    import struct

    with open(path, 'rb') as f:
        # Read header as ASCII
        hdr_lines = []
        while True:
            line = f.readline().decode('ascii').strip()
            hdr_lines.append(line)
            if line == 'end_header':
                break

        fmt = next((l for l in hdr_lines if 'format' in l), 'format ascii')
        is_binary = 'binary' in fmt

        n_verts = int(next(l for l in hdr_lines if 'element vertex' in l).split()[-1])
        n_edges = int(next(l for l in hdr_lines if 'element edge'   in l).split()[-1])

        if is_binary:
            # Vertices: 3 doubles (24 bytes each)
            raw_v = f.read(n_verts * 24)
            verts = np.frombuffer(raw_v, dtype='<f8').reshape(n_verts, 3)
            # Edges: int32 + int32 + [optional RGB bytes] — detect from header
            has_color = any('red' in l or 'green' in l or 'blue' in l
                            for l in hdr_lines)
            edge_bytes = 11 if has_color else 8
            raw_e = f.read(n_edges * edge_bytes)
            edges = np.array(
                [struct.unpack_from('<ii', raw_e, i * edge_bytes)
                 for i in range(n_edges)],
                dtype=np.int32,
            )
        else:
            # ASCII — read remaining lines
            remaining = f.read().decode('ascii').splitlines()
            verts = np.array(
                [list(map(float, remaining[i].split()[:3]))
                 for i in range(n_verts)],
                dtype=np.float64,
            )
            edges = np.array(
                [list(map(int, remaining[n_verts + i].split()[:2]))
                 for i in range(n_edges)],
                dtype=np.int32,
            )

    return [(verts[e[0]].copy(), verts[e[1]].copy()) for e in edges]


def save_lineset_ply(path: str, endpoints: list) -> None:
    """Save a list of (p1, p2) pairs as an ASCII PLY LineSet."""
    n = len(endpoints)
    with open(path, 'w') as f:
        f.write(
            f"ply\nformat ascii 1.0\n"
            f"element vertex {2 * n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            f"element edge {n}\n"
            "property int vertex1\nproperty int vertex2\nend_header\n"
        )
        for p1, p2 in endpoints:
            f.write(f"{p1[0]:.7f} {p1[1]:.7f} {p1[2]:.7f}\n")
            f.write(f"{p2[0]:.7f} {p2[1]:.7f} {p2[2]:.7f}\n")
        for j in range(n):
            f.write(f"{2 * j} {2 * j + 1}\n")
