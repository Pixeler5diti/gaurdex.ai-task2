"""Classical-CV object finder: no training, no pre-trained detector. CPU only.

Pipeline
 1. Segment : model the background from the image border (Lab colour), threshold distance (Otsu).
 2. Split   : distance transform + local maxima -> marker-based watershed separates touching items.
 3. Describe: per-region mean Lab colour + shape (circularity, area).
 4. Match   : either
      - few-shot : --seed name:x,y  (point at one example of each class), nearest-colour match, or
      - zero-shot: k-means on colour (--k N) groups regions into N classes.
Usage:
  python find_objects.py photo.jpg --k 2
  python find_objects.py photo.jpg --seed apple:120,200 --seed orange:400,210
"""
import argparse, cv2, numpy as np

def segment(bgr):
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    b = 12
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    diff = lab - bg
    diff[..., 0] *= 0.25            # brightness changes (soft shadows) count little; colour counts
    d = np.linalg.norm(diff, axis=2)
    d8 = np.clip(d * 8, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, m = cv2.threshold(d8, max(t * 0.6, 25), 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, -1)          # fill holes (highlights)
    return out

def split_touching(bgr, mask):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    n, cc = cv2.connectedComponents(mask)
    maxes = [dist[cc == i].max() for i in range(1, n)]
    if not maxes:
        return np.ones_like(mask, np.int32)
    r = float(np.median(maxes))                       # typical object radius
    k = max(3, int(r) | 1)
    peaks = (dist == cv2.dilate(dist, np.ones((k, k), np.uint8))) & (dist > 0.5 * r)
    peaks = cv2.dilate(peaks.astype(np.uint8), np.ones((3, 3), np.uint8))
    npk, pk = cv2.connectedComponents(peaks)
    ys, xs = np.nonzero(mask)
    markers = np.ones(mask.shape, np.int32)               # 1 = background
    if npk > 1:
        cs, rs = [], []
        for i in range(1, npk):
            py, px = np.nonzero(pk == i)
            cs.append((px.mean(), py.mean())); rs.append(dist[py, px].max())
        cs = np.array(cs); rs = np.array(rs)
        # each foreground pixel goes to the nearest centre, scaled by that object's radius
        dd = np.hypot(xs[:, None] - cs[None, :, 0], ys[:, None] - cs[None, :, 1]) / rs[None, :]
        markers[ys, xs] = dd.argmin(1) + 2
    return markers                                    # labels >=2 are objects, -1 = borders

def describe(bgr, markers, min_area):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    regs = []
    for l in np.unique(markers):
        if l < 2: continue
        m = (markers == l).astype(np.uint8)
        area = int(m.sum())
        if area < min_area: continue
        core = cv2.erode(m, np.ones((5, 5), np.uint8))   # ignore edge pixels
        core = core if core.sum() > 20 else m
        cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        per = cv2.arcLength(cnt, True)
        circ = 4 * np.pi * cv2.contourArea(cnt) / (per * per + 1e-6)
        feat = lab[core > 0].mean(axis=0)                # L, a, b
        regs.append(dict(cnt=cnt, feat=feat, area=area, circ=circ,
                         c=tuple(int(v) for v in np.mean(cnt[:, 0], axis=0))))
    return regs

def classify(regs, seeds, markers, k):
    W = np.array([0.4, 1.0, 1.0])                        # colour (a,b) matters more than brightness
    if seeds:
        protos = {}
        for name, (x, y) in seeds:
            l = markers[y, x]
            r = next((r for r in regs if markers[r['c'][1], r['c'][0]] == l), None)
            if r is None: raise SystemExit(f"seed {name} not on an object")
            protos[name] = r['feat']
        names = list(protos)
        for r in regs:
            dists = [np.linalg.norm((r['feat'] - protos[n]) * W) for n in names]
            r['label'] = names[int(np.argmin(dists))]
    else:
        X = np.float32([r['feat'] * W for r in regs])
        _, lab, _ = cv2.kmeans(X, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1),
                               5, cv2.KMEANS_PP_CENTERS)
        for r, l in zip(regs, lab.ravel()):
            r['label'] = f"class{l}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--seed", action="append", default=[], help="name:x,y in ORIGINAL image coords")
    ap.add_argument("--out", default="result.jpg")
    a = ap.parse_args()
    orig = cv2.imread(a.image); s = 640 / max(orig.shape[:2])
    bgr = cv2.resize(orig, None, fx=s, fy=s) if s < 1 else orig.copy()
    s = min(s, 1.0)
    seeds = []
    for t in a.seed:
        n, xy = t.split(":"); x, y = map(float, xy.split(","))
        seeds.append((n, (int(x * s), int(y * s))))
    mask = segment(bgr)
    markers = split_touching(bgr, mask)
    regs = describe(bgr, markers, min_area=0.002 * bgr.shape[0] * bgr.shape[1])
    classify(regs, seeds, markers, a.k)
    palette = [(0, 0, 255), (0, 165, 255), (0, 255, 0), (255, 0, 0), (255, 0, 255)]
    names = sorted({r['label'] for r in regs}); counts = {}
    for r in regs:
        col = palette[names.index(r['label']) % len(palette)]
        cv2.drawContours(bgr, [r['cnt']], -1, col, 2)
        cv2.putText(bgr, r['label'], (r['c'][0] - 25, r['c'][1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(bgr, r['label'], (r['c'][0] - 25, r['c'][1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        counts[r['label']] = counts.get(r['label'], 0) + 1
    cv2.imwrite(a.out, bgr)
    print(f"{len(regs)} objects:", counts)

if __name__ == "__main__":
    main()