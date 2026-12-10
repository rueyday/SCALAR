"""TRADITIONAL target segmentation for the space query frames -- no GT information (Ruey 2026-11-27: "if [a better SLAM
configuration can't fix the stars / Earth] don't pass any gt information, use traditional segmentation method to mask it").

Cue = MOTION LAYERS.  The Earth and the star field are effectively at infinity, so between two frames they move under the pure
camera rotation H = K R K^-1, whatever the camera translation; the target is metres away and the camera translates around it,
so its pixels violate that motion.  Per frame t (partner t+GAP, or t-GAP at the end):
  1. dense optical flow (DIS, OpenCV) on the noisy grey frames;
  2. two motion layers by sequential RANSAC homographies on textured, non-dark pixels; the LARGER layer is the
     background (stars at infinity, low-orbit Earth far away) (Earth / stars cover far more textured pixels than the target); with no second layer the background is black space;
  3. EARTH PRESENT (the bright, star-free area moving with the background layer covers >= EARTH_MIN of the image or
     >= EARTH_BORDER of its border): foreground = bright
     pixels whose flow deviates from the background motion by > FG_PX; otherwise the background is BLACK SPACE and the
     foreground = every pixel above the sky level after a 5x5 median blur (removes the stars); formerly:
     foreground = bright pixels whose flow deviates from the background rotation flow by > FG_PX (or simply bright pixels
     when there is no background layer, Otsu threshold), OR-ed over both neighbours;
  4. cleanup: opening (removes stars and isolated flow outliers), closing, hole filling, components < MIN_AREA dropped;
  5. GrabCut (colour graph cut) seeded by that mask, at half resolution -- recovers textureless panels.
Only the images and the camera intrinsics K are used (no GT pose, no rendered mask).

    from segment_target import segment_sequence;  masks = segment_sequence(rgb_frames, K)
"""
import numpy as np
import cv2

GAP = 5            # frame gap for parallax (10 Hz)
DARK = 12          # grey level below which a pixel is space background
RANSAC_PX = 1.0
FG_PX = 2.0
MIN_AREA = 0.002   # share of the image
ITERS = 300
HOMOG_PX = 1.5
LAYER_MIN = 0.02
COVER_PX = 32
SKY = 2           # median-blurred grey level of empty space (noisy black sky is 0-1)
EARTH_MIN = 0.08     # Earth = bright, star-free, background-moving area >= this share of the image ...
EARTH_BORDER = 0.15  # ... or covering >= this share of the image border
GC_SCALE = 0.5    # GrabCut refinement at half resolution
GC_ITERS = 3  # second motion layer must hold >= this share of the samples


def _bearings(K, uv):
    x = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _proj(K, b):
    p = b @ K.T
    return p[:, :2] / p[:, 2:3]


def _kabsch(a, b):
    """R with b ~ R a."""
    U, _, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def _fit(K, b0, b1, uv1, rng):
    """RANSAC rotation b1 ~ R b0 -> (R, inlier mask) or (None, None)."""
    if len(b0) < 30:
        return None, None
    best, bestn = None, -1
    for _ in range(ITERS):
        i = rng.choice(len(b0), 2, replace=False)
        if abs(b0[i[0]] @ b0[i[1]]) > 0.9999:
            continue
        R = _kabsch(b0[i], b1[i])
        n = int((np.linalg.norm(_proj(K, b0 @ R.T) - uv1, axis=1) < RANSAC_PX).sum())
        if n > bestn:
            best, bestn = R, n
    inl = np.linalg.norm(_proj(K, b0 @ best.T) - uv1, axis=1) < RANSAC_PX
    if inl.sum() < 3:
        return None, None
    R = _kabsch(b0[inl], b1[inl])
    return R, np.linalg.norm(_proj(K, b0 @ R.T) - uv1, axis=1) < RANSAC_PX


def _homography(uv0, uv1):
    if len(uv0) < 30:
        return None, None
    Hm, inl = cv2.findHomography(uv0, uv1, cv2.RANSAC, HOMOG_PX, maxIters=2000, confidence=0.999)
    return (Hm, inl.ravel().astype(bool)) if Hm is not None else (None, None)


def background_motion(g0, flow, rng):
    """Two motion layers by sequential RANSAC homographies on textured, non-dark pixels (a homography covers both the star
    field at infinity and the low-orbit Earth, which is far but NOT at infinity: orbital motion gives it ~10 px of its own
    parallax per 0.5 s).  The layer SPREAD over more of the image (occupied COVER_PX cells) is the background: Earth / stars
    are spread out, the target is compact (a point COUNT fails on star-only frames: the target holds most textured pixels)
    (measured 2026-11-27: layer 1 is 96-100% background, layer 2 67-94% target; displacement does NOT separate them -- the
    camera does not track the target exactly, both move 1-12 px per 0.5 s).  None = no second layer holding >=
    LAYER_MIN of the samples (black-space background)."""
    gx, gy = cv2.Sobel(g0, cv2.CV_32F, 1, 0), cv2.Sobel(g0, cv2.CV_32F, 0, 1)
    tex = (np.hypot(gx, gy) > 20) & (g0 > DARK)
    ys, xs = np.nonzero(tex)                             # full resolution: a strided grid skips the point-like stars
    if len(xs) > 8000:
        k = rng.choice(len(xs), 8000, replace=False); ys, xs = ys[k], xs[k]
    uv0 = np.c_[xs, ys].astype(np.float32); uv1 = uv0 + flow[ys, xs]
    H1, in1 = _homography(uv0, uv1)
    if H1 is None:
        return None
    o = ~in1
    H2, in2 = _homography(uv0[o], uv1[o])
    if H2 is None or in2.sum() < LAYER_MIN * len(uv0):
        return None
    cover = lambda p: len(np.unique((p[:, 1] // COVER_PX).astype(int) * 1000 + (p[:, 0] // COVER_PX).astype(int)))
    return H1 if cover(uv0[in1]) >= cover(uv0[o][in2]) else H2   # the layer SPREAD over more of the image = background


def _space_mask(g0):
    """Black-space background: every pixel above the (median-blurred) sky level; the blur removes the point stars."""
    return cv2.medianBlur(g0, 5) > SKY


def _violation(g0, g1, K, dis, rng):
    """-> (candidate target mask, earth_present)."""
    flow = dis.calc(g0, g1, None)
    Hb = background_motion(g0, flow, rng)
    if Hb is None:
        return _space_mask(g0), False
    H, W = g0.shape
    ys, xs = np.mgrid[0:H, 0:W]
    uv = np.c_[xs.ravel(), ys.ravel()].astype(np.float32)
    pred = (cv2.perspectiveTransform(uv[None], Hb)[0] - uv).reshape(H, W, 2)
    res = np.linalg.norm(flow - pred, axis=2)
    bright = cv2.morphologyEx((g0 > DARK).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0   # stars removed
    e = bright & (res <= FG_PX)                                 # bright, star-free, moving with the background layer
    border = np.r_[e[0], e[-1], e[:, 0], e[:, -1]].mean()
    earth = e.mean() >= EARTH_MIN or border >= EARTH_BORDER     # Earth is large or runs along the frame edge (disc / limb)
    if not earth:
        return _space_mask(g0), False
    return (res > FG_PX) & (g0 > DARK), True


def clean(m):
    H, W = m.shape
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= MIN_AREA * H * W
    m = keep[lab].astype(np.uint8)
    ff = m.copy(); cv2.floodFill(ff, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 1)   # fill holes
    return (m | (1 - ff)).astype(bool) if not ff.all() else m.astype(bool)


def grabcut(rgb, m):
    """Colour graph-cut refinement seeded by the motion mask: eroded mask = sure target, outside the dilated mask = sure
    background, the band between (and the mask itself) = probable -- fills textureless target panels the flow smooths over."""
    if m.sum() == 0:
        return m
    H, W = m.shape
    small = cv2.resize(rgb, None, fx=GC_SCALE, fy=GC_SCALE, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    lab = np.full(ms.shape, cv2.GC_BGD, np.uint8)
    lab[cv2.dilate(ms, np.ones((41, 41), np.uint8)) > 0] = cv2.GC_PR_BGD
    lab[ms > 0] = cv2.GC_PR_FGD
    lab[cv2.erode(ms, np.ones((7, 7), np.uint8)) > 0] = cv2.GC_FGD
    if not (lab == cv2.GC_FGD).any() or not (lab == cv2.GC_BGD).any():
        return m
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(np.ascontiguousarray(small[..., ::-1]), lab, None, bg, fg, GC_ITERS, cv2.GC_INIT_WITH_MASK)
    out = ((lab == cv2.GC_FGD) | (lab == cv2.GC_PR_FGD)).astype(np.uint8)
    return clean(cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST) > 0)


def segment_sequence(rgbs, K, seed=0, refine=True):
    """rgbs: list of (H, W, 3) uint8 frames (as the camera delivers them, i.e. noisy) -> list of bool target masks."""
    rng = np.random.default_rng(seed)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grays = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in rgbs]
    n = len(grays); out = []
    for t in range(n):
        v = np.zeros(grays[t].shape, bool)
        for s in (t - GAP, t + GAP):
            if 0 <= s < n:
                v |= _violation(grays[t], grays[s], K, dis, rng)[0]
        v = clean(v)
        out.append(grabcut(rgbs[t], v) if refine else v)
    return out
