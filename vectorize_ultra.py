#!/usr/bin/env python3
"""Automatic cel and continuous-tone SVG vectorizer.

Photo mode uses affine RGB merge costs, a shared curve mesh, gradient
fitting and Chromium feedback. Cel mode preserves the alpha silhouette
and dark underpainting. Both modes emit only native SVG geometry.
"""

import os
import sys
import math
import time
import heapq
import itertools
from collections import defaultdict

import numpy as np
import cv2
from PIL import Image
from skimage.segmentation import slic
from skimage import data, feature


# ============================================================================
# Common Utilities (Color, Formatting, Fast Lab, K-Means++, Curve Fitting)
# ============================================================================

def hex_color(rgb):
    r, g, b = (int(round(float(x))) for x in np.clip(rgb, 0, 255))
    if (r >> 4) == (r & 15) and (g >> 4) == (g & 15) and (b >> 4) == (b & 15):
        return f"#{r & 15:x}{g & 15:x}{b & 15:x}"
    return f"#{r:02x}{g:02x}{b:02x}"


def fmt(v, dec=1):
    r = round(float(v), dec)
    if abs(r) < 10 ** (-dec - 1):
        return "0"
    if dec == 1:
        s = f"{r:.1f}"
    elif dec == 2:
        s = f"{r:.2f}"
    else:
        s = f"{r:.0f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def rgb_to_lab_f32(rgb_u8):
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2Lab).astype(np.float32)
    out = np.empty_like(lab)
    out[..., 0] = lab[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab[..., 1] - 128.0
    out[..., 2] = lab[..., 2] - 128.0
    return out


def rgb_list_to_lab(rgb_arr):
    arr = np.clip(rgb_arr, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    return rgb_to_lab_f32(arr).reshape(-1, 3)


def rgb1_to_lab_fast(r, g, b):
    sr = r / 255.0
    sg = g / 255.0
    sb = b / 255.0
    lr = sr / 12.92 if sr <= 0.04045 else ((sr + 0.055) / 1.055) ** 2.4
    lg = sg / 12.92 if sg <= 0.04045 else ((sg + 0.055) / 1.055) ** 2.4
    lb = sb / 12.92 if sb <= 0.04045 else ((sb + 0.055) / 1.055) ** 2.4
    x = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047
    y = (0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb)
    z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883
    fx = x ** (1.0 / 3.0) if x > 0.008856 else 7.787 * x + 16.0 / 116.0
    fy = y ** (1.0 / 3.0) if y > 0.008856 else 7.787 * y + 16.0 / 116.0
    fz = z ** (1.0 / 3.0) if z > 0.008856 else 7.787 * z + 16.0 / 116.0
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def compute_lab_gradient(rgb_u8):
    lab = rgb_to_lab_f32(rgb_u8)
    g2 = np.zeros(lab.shape[:2], dtype=np.float32)
    for c in range(3):
        gx = cv2.Scharr(lab[..., c], cv2.CV_32F, 1, 0) / 32.0
        gy = cv2.Scharr(lab[..., c], cv2.CV_32F, 0, 1) / 32.0
        w = 1.15 if c == 0 else 1.0
        g2 += w * (gx * gx + gy * gy)
    return np.sqrt(g2)


def fast_kmeans_pp(X, K, n_iter=30, seed=42):
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    if N == 0:
        return np.zeros((1, 3), dtype=np.float32)
    K = min(K, N)
    centers = [X[rng.integers(0, N)].copy()]
    min_d2 = np.sum((X - centers[0]) ** 2, axis=1)
    for _ in range(1, K):
        tot = float(min_d2.sum())
        if not math.isfinite(tot) or tot <= 1e-10:
            break
        probs = min_d2 / tot
        probs /= float(probs.sum())
        idx = int(rng.choice(N, p=probs))
        c_new = X[idx].copy()
        centers.append(c_new)
        d2 = np.sum((X - c_new) ** 2, axis=1)
        np.minimum(min_d2, d2, out=min_d2)
    centers = np.asarray(centers, dtype=np.float32)
    K_eff = len(centers)
    if K_eff <= 1:
        return centers

    X2 = np.sum(X * X, axis=1, keepdims=True)
    for _ in range(n_iter):
        C2 = np.sum(centers * centers, axis=1)[None, :]
        dists = X2 + C2 - 2.0 * (X @ centers.T)
        lbl = np.argmin(dists, axis=1)
        counts = np.bincount(lbl, minlength=K_eff).astype(np.float32)
        new_c = np.zeros_like(centers)
        for j in range(3):
            new_c[:, j] = np.bincount(lbl, weights=X[:, j], minlength=K_eff)
        valid = counts > 0
        new_c[valid] /= counts[valid, None]
        new_c[~valid] = centers[~valid]
        shift = float(np.max(np.sum((new_c - centers) ** 2, axis=1)))
        centers = new_c
        if shift < 0.05:
            break
    return centers


# ============================================================================
# Automatic Domain Classifier (Cel/Lineart vs Photorealistic/Continuous-Tone)
# ============================================================================

def detect_image_domain(src_path):
    rgba = np.array(Image.open(src_path).convert("RGBA"))
    rgb = rgba[..., :3]
    a = rgba[..., 3]
    fg = a >= 128
    has_transparency = float((~fg).mean()) > 0.01
    if not fg.any():
        return "cel", {
            "mode": "cel",
            "has_transparency": True,
            "flat_frac": 1.0,
            "sharp_dark": 0.0,
            "bins_90": 0,
            "size": (rgb.shape[1], rgb.shape[0]),
        }

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    gx = cv2.Scharr(L, cv2.CV_32F, 1, 0) / 32.0
    gy = cv2.Scharr(L, cv2.CV_32F, 0, 1) / 32.0
    g = np.hypot(gx, gy)

    flat_frac = float((g[fg] < 1.2).mean())
    sharp_dark = float(((L[fg] < 32.0) & (g[fg] > 12.0)).mean())

    # Quantized Lab histogram bins (16x16x16) covering 90% of fg pixels
    q = (lab[fg] // 16).astype(np.int32)
    hidx = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    _, cnts = np.unique(hidx, return_counts=True)
    cnts = np.sort(cnts)[::-1]
    bins_90 = int(np.searchsorted(np.cumsum(cnts) / max(1, cnts.sum()), 0.90)) + 1

    # Cel/lineart: strong crisp dark outlines + compact color histogram, OR ultra-flat graphic
    is_cel = (sharp_dark >= 0.018 and bins_90 <= 22) or (bins_90 <= 10 and flat_frac >= 0.68)
    mode = "cel" if is_cel else "photo"
    info = {
        "mode": mode,
        "has_transparency": has_transparency,
        "flat_frac": round(flat_frac, 3),
        "sharp_dark": round(sharp_dark, 4),
        "bins_90": bins_90,
        "size": (rgb.shape[1], rgb.shape[0]),
    }
    return mode, info


# ============================================================================
# Shared Planar Crack Graph + Smoothing + Bounded Free-Tangent Bezier Engine
# ============================================================================

def extract_planar_graph(lmap):
    H, W = lmap.shape
    pad = np.pad(lmap, 1, mode="constant", constant_values=0)
    stride = W + 1

    top = pad[:-1, 1:-1]
    bot = pad[1:, 1:-1]
    hy, hx = np.nonzero(top != bot)
    h_v0 = hy * stride + hx
    h_v1 = hy * stride + (hx + 1)
    h_left = top[hy, hx]
    h_right = bot[hy, hx]

    lft = pad[1:-1, :-1]
    rgt = pad[1:-1, 1:]
    vy, vx = np.nonzero(lft != rgt)
    v_v0 = vy * stride + vx
    v_v1 = (vy + 1) * stride + vx
    v_left = rgt[vy, vx]
    v_right = lft[vy, vx]

    e_v0 = np.concatenate([h_v0, v_v0])
    e_v1 = np.concatenate([h_v1, v_v1])
    e_left = np.concatenate([h_left, v_left])
    e_right = np.concatenate([h_right, v_right])

    flip = e_left > e_right
    u0 = np.where(flip, e_v1, e_v0)
    u1 = np.where(flip, e_v0, e_v1)
    l_lo = np.where(flip, e_right, e_left)
    l_hi = np.where(flip, e_left, e_right)

    n_edges = len(u0)
    vert_edges = defaultdict(list)
    u0_l, u1_l = u0.tolist(), u1.tolist()
    for ei in range(n_edges):
        a = u0_l[ei]
        b = u1_l[ei]
        vert_edges[a].append((ei, b, True))
        vert_edges[b].append((ei, a, False))

    visited = [False] * n_edges
    l_lo_l, l_hi_l = l_lo.tolist(), l_hi.tolist()
    chains = []

    junctions = [v for v, elist in vert_edges.items() if len(elist) != 2]
    for jv in junctions:
        for ei, nb, fwd in vert_edges[jv]:
            if visited[ei]:
                continue
            lo = l_lo_l[ei]
            hi = l_hi_l[ei]
            path_v = [jv, nb]
            visited[ei] = True
            cur = nb
            prev_e = ei
            while len(vert_edges[cur]) == 2:
                e_a, nb_a, _ = vert_edges[cur][0]
                e_b, nb_b, _ = vert_edges[cur][1]
                nxt_e, nxt_v = (e_b, nb_b) if e_a == prev_e else (e_a, nb_a)
                if visited[nxt_e]:
                    break
                visited[nxt_e] = True
                path_v.append(nxt_v)
                prev_e = nxt_e
                cur = nxt_v
            if not fwd:
                path_v.reverse()
            pv_arr = np.array(path_v, dtype=np.int64)
            pts = np.stack([pv_arr % stride, pv_arr // stride], axis=1).astype(np.float64)
            chains.append({
                "pts": pts, "lo": lo, "hi": hi, "closed": False,
                "v_start": path_v[0], "v_end": path_v[-1],
            })

    for ei in range(n_edges):
        if visited[ei]:
            continue
        lo = l_lo_l[ei]
        hi = l_hi_l[ei]
        start_v = u0_l[ei]
        nb = u1_l[ei]
        path_v = [start_v, nb]
        visited[ei] = True
        cur = nb
        prev_e = ei
        while cur != start_v:
            e_a, nb_a, _ = vert_edges[cur][0]
            e_b, nb_b, _ = vert_edges[cur][1]
            nxt_e, nxt_v = (e_b, nb_b) if e_a == prev_e else (e_a, nb_a)
            if visited[nxt_e]:
                break
            visited[nxt_e] = True
            path_v.append(nxt_v)
            prev_e = nxt_e
            cur = nxt_v
        pv_arr = np.array(path_v, dtype=np.int64)
        pts = np.stack([pv_arr % stride, pv_arr // stride], axis=1).astype(np.float64)
        chains.append({
            "pts": pts, "lo": lo, "hi": hi, "closed": True,
            "v_start": start_v, "v_end": start_v,
        })

    return chains, stride


def _taubin_pass(pts, pts0, closed, n_iter, lam=0.45, mu=-0.47, max_disp=0.75):
    if closed:
        p = pts[:-1].copy()
        p0 = pts0[:-1]
        if len(p) >= 4:
            for _ in range(n_iter):
                avg = 0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0))
                p = p + lam * (avg - p)
                avg = 0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0))
                p = p + mu * (avg - p)
            delta = p - p0
            dlen = np.linalg.norm(delta, axis=1, keepdims=True)
            p = np.where(dlen > max_disp, p0 + delta * (max_disp / np.maximum(dlen, 1e-6)), p)
        return np.vstack([p, p[0:1]])
    else:
        if len(pts) < 4:
            return pts
        p = pts.copy()
        for _ in range(n_iter):
            avg = 0.5 * (p[:-2] + p[2:])
            p[1:-1] = p[1:-1] + lam * (avg - p[1:-1])
            avg = 0.5 * (p[:-2] + p[2:])
            p[1:-1] = p[1:-1] + mu * (avg - p[1:-1])
        delta = p[1:-1] - pts0[1:-1]
        dlen = np.linalg.norm(delta, axis=1, keepdims=True)
        p[1:-1] = np.where(dlen > max_disp, pts0[1:-1] + delta * (max_disp / np.maximum(dlen, 1e-6)), p[1:-1])
        return p


def _bilinear_sample(img, xs, ys):
    H, W = img.shape[:2]
    x = np.clip(xs, 0.0, W - 1.001)
    y = np.clip(ys, 0.0, H - 1.001)
    ix = x.astype(np.int32)
    iy = y.astype(np.int32)
    fx = (x - ix)[..., None] if img.ndim == 3 else (x - ix)
    fy = (y - iy)[..., None] if img.ndim == 3 else (y - iy)
    return (
        img[iy, ix] * (1.0 - fx) * (1.0 - fy)
        + img[iy, ix + 1] * fx * (1.0 - fy)
        + img[iy + 1, ix] * (1.0 - fx) * fy
        + img[iy + 1, ix + 1] * fx * fy
    )


def detect_corners(pts, closed=False, win=7, angle_deg=42.0):
    n = len(pts)
    if closed:
        p = pts[:-1]
        m = len(p)
        if m < 12:
            return []
        w = min(win, max(3, m // 6))
        v_prev = p - np.roll(p, w, axis=0)
        v_next = np.roll(p, -w, axis=0) - p
        n1 = np.linalg.norm(v_prev, axis=1)
        n2 = np.linalg.norm(v_next, axis=1)
        cos_a = np.clip((v_prev * v_next).sum(axis=1) / np.maximum(n1 * n2, 1e-9), -1.0, 1.0)
        ang = np.degrees(np.arccos(cos_a))
        w2 = max(2, w // 2)
        vp2 = p - np.roll(p, w2, axis=0)
        vn2 = np.roll(p, -w2, axis=0) - p
        c2 = np.clip((vp2 * vn2).sum(axis=1) / np.maximum(np.linalg.norm(vp2, axis=1) * np.linalg.norm(vn2, axis=1), 1e-9), -1.0, 1.0)
        score = np.minimum(ang, np.degrees(np.arccos(c2)) * 1.1)
        corners = []
        for i in range(m):
            if score[i] >= angle_deg:
                nbrs = [score[(i + d) % m] for d in range(-w, w + 1) if d != 0]
                if score[i] >= max(nbrs):
                    corners.append(i)
        return corners
    else:
        if n < 12:
            return []
        w = min(win, max(3, (n - 2) // 4))
        v_prev = pts[w:-w] - pts[:-2 * w]
        v_next = pts[2 * w:] - pts[w:-w]
        n1 = np.linalg.norm(v_prev, axis=1)
        n2 = np.linalg.norm(v_next, axis=1)
        cos_a = np.clip((v_prev * v_next).sum(axis=1) / np.maximum(n1 * n2, 1e-9), -1.0, 1.0)
        ang = np.degrees(np.arccos(cos_a))
        w2 = max(2, w // 2)
        vp2 = pts[w:-w] - pts[w - w2:-w - w2]
        vn2 = pts[w + w2:n - w + w2] - pts[w:-w]
        c2 = np.clip((vp2 * vn2).sum(axis=1) / np.maximum(np.linalg.norm(vp2, axis=1) * np.linalg.norm(vn2, axis=1), 1e-9), -1.0, 1.0)
        score = np.minimum(ang, np.degrees(np.arccos(c2)) * 1.1)
        corners = []
        for k in range(len(score)):
            if score[k] >= angle_deg:
                lo = max(0, k - w)
                hi = min(len(score), k + w + 1)
                if score[k] >= score[lo:hi].max():
                    corners.append(k + w)
        return corners


def chord_params(pts):
    diffs = np.diff(pts, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    u = np.concatenate([[0.0], np.cumsum(lens)])
    tot = u[-1]
    if tot < 1e-9:
        return np.linspace(0.0, 1.0, len(pts))
    return u / tot


def eval_cubic(p0, c1, c2, p3, u):
    om = 1.0 - u
    return (
        (om ** 3)[:, None] * p0
        + (3.0 * (om ** 2) * u)[:, None] * c1
        + (3.0 * om * (u ** 2))[:, None] * c2
        + (u ** 3)[:, None] * p3
    )


def eval_cubic_d1(p0, c1, c2, p3, u):
    om = 1.0 - u
    return (
        (3.0 * (om ** 2))[:, None] * (c1 - p0)
        + (6.0 * om * u)[:, None] * (c2 - c1)
        + (3.0 * (u ** 2))[:, None] * (p3 - c2)
    )


def eval_cubic_d2(p0, c1, c2, p3, u):
    om = 1.0 - u
    return (6.0 * om)[:, None] * (c2 - 2.0 * c1 + p0) + (6.0 * u)[:, None] * (p3 - 2.0 * c2 + c1)


def try_fit_line(pts, tol):
    p0, p1 = pts[0], pts[-1]
    d = p1 - p0
    L = math.hypot(d[0], d[1])
    if L < 1e-6:
        return ("L", p1) if np.linalg.norm(pts - p0, axis=1).max() <= tol else None
    rel = pts - p0
    perp = np.abs(d[0] * rel[:, 1] - d[1] * rel[:, 0]) / L
    proj = (rel[:, 0] * d[0] + rel[:, 1] * d[1]) / L
    if perp.max() <= tol and proj.min() >= -tol and proj.max() <= L + tol:
        return ("L", p1)
    return None


def try_fit_quad(pts, tol):
    if len(pts) < 4:
        return None
    p0, p2 = pts[0], pts[-1]
    chord = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
    u = chord_params(pts)
    for _ in range(3):
        om = 1.0 - u
        w = 2.0 * om * u
        denom = float((w * w).sum())
        if denom < 1e-9:
            return None
        rhs = pts - (om * om)[:, None] * p0 - (u * u)[:, None] * p2
        c = (w[:, None] * rhs).sum(axis=0) / denom
        if chord > 1.0 and (math.hypot(c[0] - p0[0], c[1] - p0[1]) > 1.8 * chord or math.hypot(c[0] - p2[0], c[1] - p2[1]) > 1.8 * chord):
            return None
        q = (om * om)[:, None] * p0 + w[:, None] * c + (u * u)[:, None] * p2
        err = np.linalg.norm(pts - q, axis=1).max()
        if err <= tol:
            return ("Q", c, p2)
        if err > 4.0 * tol:
            return None
        dq = (2.0 * om)[:, None] * (c - p0) + (2.0 * u)[:, None] * (p2 - c)
        ddq = 2.0 * (p2 - 2.0 * c + p0)
        diff = q - pts
        num = (diff * dq).sum(axis=1)
        den = (dq * dq).sum(axis=1) + (diff * ddq).sum(axis=1)
        u = np.clip(u - np.where(np.abs(den) > 1e-9, num / den, 0.0), 0.0, 1.0)
        u[0], u[-1] = 0.0, 1.0
    return None


def _unit_tangent(v):
    n = math.hypot(float(v[0]), float(v[1]))
    if n < 1e-9:
        return None
    return np.array([v[0] / n, v[1] / n], dtype=np.float64)


def _endpoint_tangents(pts):
    n = len(pts)
    w = min(5, max(1, n // 5))
    # Weighted chord tangent for noise-resistant G1 endpoint directions
    acc_l = np.zeros(2, dtype=np.float64)
    acc_r = np.zeros(2, dtype=np.float64)
    for k in range(1, w + 1):
        wt = (w + 1 - k) / float(k)
        acc_l += wt * (pts[k] - pts[0])
        acc_r += wt * (pts[n - 1 - k] - pts[n - 1])
    tL = _unit_tangent(acc_l)
    if tL is None:
        tL = _unit_tangent(pts[1] - pts[0])
    tR = _unit_tangent(acc_r)
    if tR is None:
        tR = _unit_tangent(pts[-2] - pts[-1])
    return tL, tR


def _center_tangent(pts, idx):
    n = len(pts)
    w = min(4, idx, n - 1 - idx)
    if w <= 0:
        return _unit_tangent(pts[min(n - 1, idx + 1)] - pts[max(0, idx - 1)])
    v1 = pts[idx] - pts[idx - w]
    v2 = pts[idx + w] - pts[idx]
    t = _unit_tangent(v1 + v2)
    return t if t is not None else _unit_tangent(pts[idx + 1] - pts[idx - 1])


def _try_fit_quad_g1(pts, tol, tL, tR, min_cos=0.955):
    q = try_fit_quad(pts, tol)
    if q is None:
        return None
    c = q[1]
    if tL is not None:
        u1 = _unit_tangent(c - pts[0])
        if u1 is None or float(u1[0] * tL[0] + u1[1] * tL[1]) < min_cos:
            return None
    if tR is not None:
        u2 = _unit_tangent(c - pts[-1])
        if u2 is None or float(u2[0] * tR[0] + u2[1] * tR[1]) < min_cos:
            return None
    return q


def fit_cubic_g1_spans(pts, tol, i0=0, tL=None, tR=None, depth=0):
    """Return [(seg, i_start, i_end), ...] tracking exact indices on the original polyline."""
    n = len(pts)
    i1 = i0 + n - 1
    p0, p3 = pts[0], pts[-1]
    if n <= 2:
        return [(("L", p3), i0, i1)]
    chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])

    line = try_fit_line(pts, tol)
    if line is not None:
        ok_l = True
        if chord >= 8.0 and (tL is not None or tR is not None):
            uc = _unit_tangent(p3 - p0)
            if uc is not None:
                if tL is not None and float(uc[0] * tL[0] + uc[1] * tL[1]) < 0.96:
                    ok_l = False
                if tR is not None and float(-uc[0] * tR[0] - uc[1] * tR[1]) < 0.96:
                    ok_l = False
        if ok_l:
            return [(line, i0, i1)]

    if n == 3:
        return [(("L", pts[1]), i0, i0 + 1), (("L", p3), i0 + 1, i1)]

    q = _try_fit_quad_g1(pts, tol, tL, tR)
    if q is not None:
        return [(q, i0, i1)]

    if depth >= 14:
        ap = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), tol, False).reshape(-1, 2).astype(np.float64)
        return [(("L", pt), i0, i1) for pt in ap[1:]]

    bx0, by0 = pts[:, 0].min(), pts[:, 1].min()
    bx1, by1 = pts[:, 0].max(), pts[:, 1].max()
    pad_b = max(chord * 0.32, 2.5)
    max_h = max(chord * 1.15, 3.0)
    seg_eps = 0.04 * max(chord, 1.0)
    u = chord_params(pts)

    def solve_cubic(u_vec):
        om = 1.0 - u_vec
        b0 = om ** 3
        b1 = 3.0 * (om ** 2) * u_vec
        b2 = 3.0 * om * (u_vec ** 2)
        b3 = u_vec ** 3
        s11 = float((b1 * b1).sum())
        s12 = float((b1 * b2).sum())
        s22 = float((b2 * b2).sum())

        if tL is None and tR is None:
            det = s11 * s22 - s12 * s12
            if det < 1e-9:
                return None, None, 1e9, n // 2
            R = pts - b0[:, None] * p0 - b3[:, None] * p3
            r1 = (b1[:, None] * R).sum(axis=0)
            r2 = (b2[:, None] * R).sum(axis=0)
            c1 = (s22 * r1 - s12 * r2) / det
            c2 = (s11 * r2 - s12 * r1) / det
        elif tL is not None and tR is None:
            if s22 < 1e-9:
                return None, None, 1e9, n // 2
            R = pts - (b0 + b1)[:, None] * p0 - b3[:, None] * p3
            r1 = (b1[:, None] * R).sum(axis=0)
            r2 = (b2[:, None] * R).sum(axis=0)
            denom = s11 - (s12 * s12) / s22
            if denom < 1e-9:
                return None, None, 1e9, n // 2
            rhs = r1 - (s12 / s22) * r2
            a1 = float(rhs[0] * tL[0] + rhs[1] * tL[1]) / denom
            a1 = min(max(a1, seg_eps), max_h) if a1 > 0.0 else max(chord / 3.0, 0.25)
            c1 = p0 + a1 * tL
            c2 = (r2 - a1 * s12 * tL) / s22
        elif tL is None and tR is not None:
            if s11 < 1e-9:
                return None, None, 1e9, n // 2
            R = pts - b0[:, None] * p0 - (b2 + b3)[:, None] * p3
            r1 = (b1[:, None] * R).sum(axis=0)
            r2 = (b2[:, None] * R).sum(axis=0)
            denom = s22 - (s12 * s12) / s11
            if denom < 1e-9:
                return None, None, 1e9, n // 2
            rhs = r2 - (s12 / s11) * r1
            a2 = float(rhs[0] * tR[0] + rhs[1] * tR[1]) / denom
            a2 = min(max(a2, seg_eps), max_h) if a2 > 0.0 else max(chord / 3.0, 0.25)
            c2 = p3 + a2 * tR
            c1 = (r1 - a2 * s12 * tR) / s11
        else:
            A1x, A1y = b1 * tL[0], b1 * tL[1]
            A2x, A2y = b2 * tR[0], b2 * tR[1]
            Rx = pts[:, 0] - (b0 + b1) * p0[0] - (b2 + b3) * p3[0]
            Ry = pts[:, 1] - (b0 + b1) * p0[1] - (b2 + b3) * p3[1]
            c00 = float((A1x * A1x + A1y * A1y).sum())
            c01 = float((A1x * A2x + A1y * A2y).sum())
            c11 = float((A2x * A2x + A2y * A2y).sum())
            x0 = float((Rx * A1x + Ry * A1y).sum())
            x1 = float((Rx * A2x + Ry * A2y).sum())
            det = c00 * c11 - c01 * c01
            a1 = (c11 * x0 - c01 * x1) / det if abs(det) > 1e-9 else -1.0
            a2 = (c00 * x1 - c01 * x0) / det if abs(det) > 1e-9 else -1.0
            if a1 < seg_eps or a2 < seg_eps or a1 > max_h or a2 > max_h:
                if a1 > 0.0 and a2 > 0.0:
                    a1 = min(max(a1, seg_eps), max_h)
                    a2 = min(max(a2, seg_eps), max_h)
                else:
                    a1 = a2 = max(chord / 3.0, 0.25)
            c1 = p0 + a1 * tL
            c2 = p3 + a2 * tR

        if (
            math.hypot(c1[0] - p0[0], c1[1] - p0[1]) > max_h
            or math.hypot(c2[0] - p3[0], c2[1] - p3[1]) > max_h
            or not (bx0 - pad_b <= c1[0] <= bx1 + pad_b and by0 - pad_b <= c1[1] <= by1 + pad_b)
            or not (bx0 - pad_b <= c2[0] <= bx1 + pad_b and by0 - pad_b <= c2[1] <= by1 + pad_b)
        ):
            return None, None, 1e9, n // 2
        pred = eval_cubic(p0, c1, c2, p3, u_vec)
        errs = np.linalg.norm(pts - pred, axis=1)
        idx = int(errs.argmax())
        return c1, c2, float(errs[idx]), idx

    c1, c2, max_err, split_idx = solve_cubic(u)
    if c1 is not None and max_err <= tol:
        return [(("C", c1, c2, p3), i0, i1)]

    if c1 is not None and max_err < 5.5 * tol:
        for _ in range(4):
            pred = eval_cubic(p0, c1, c2, p3, u)
            d1 = eval_cubic_d1(p0, c1, c2, p3, u)
            d2 = eval_cubic_d2(p0, c1, c2, p3, u)
            diff = pred - pts
            num = (diff * d1).sum(axis=1)
            den = (d1 * d1).sum(axis=1) + (diff * d2).sum(axis=1)
            u = np.clip(u - np.where(np.abs(den) > 1e-9, num / den, 0.0), 0.0, 1.0)
            u[0], u[-1] = 0.0, 1.0
            nc1, nc2, nerr, nidx = solve_cubic(u)
            if nc1 is None:
                break
            c1, c2, max_err, split_idx = nc1, nc2, nerr, nidx
            if max_err <= tol:
                return [(("C", c1, c2, p3), i0, i1)]

    if n <= 5:
        q_any = try_fit_quad(pts, tol * 1.1)
        if q_any is not None:
            return [(q_any, i0, i1)]

    margin = max(2, n // 8)
    if c1 is None or split_idx < margin or split_idx > n - 1 - margin:
        split_idx = n // 2
    tM = _center_tangent(pts, split_idx)
    tM_neg = (-tM) if tM is not None else None
    return (
        fit_cubic_g1_spans(pts[:split_idx + 1], tol, i0, tL, tM_neg, depth + 1)
        + fit_cubic_g1_spans(pts[split_idx:], tol, i0 + split_idx, tM, tR, depth + 1)
    )


def fit_cubic_g1(pts, tol, tL=None, tR=None, depth=0):
    return [seg for seg, _, _ in fit_cubic_g1_spans(pts, tol, 0, tL, tR, depth)]


def _fit_single_exact(sub, tol):
    """Fit 1 optimal L/Q/C directly against true polyline sub with zero cumulative drift."""
    cand = try_fit_line(sub, tol)
    if cand is not None:
        return cand
    cand = try_fit_quad(sub, tol)
    if cand is not None:
        return cand
    # Free cubic + 3 Newton-Raphson iterations
    p0, p3 = sub[0], sub[-1]
    chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    bx0, by0 = sub[:, 0].min(), sub[:, 1].min()
    bx1, by1 = sub[:, 0].max(), sub[:, 1].max()
    pad_b = max(chord * 0.32, 2.5)
    max_h = max(chord * 1.15, 3.0)
    u = chord_params(sub)
    for it in range(4):
        om = 1.0 - u
        b0, b1, b2, b3 = om ** 3, 3.0 * (om ** 2) * u, 3.0 * om * (u ** 2), u ** 3
        s11, s12, s22 = float((b1 * b1).sum()), float((b1 * b2).sum()), float((b2 * b2).sum())
        det = s11 * s22 - s12 * s12
        if det < 1e-9:
            return None
        R = sub - b0[:, None] * p0 - b3[:, None] * p3
        r1, r2 = (b1[:, None] * R).sum(axis=0), (b2[:, None] * R).sum(axis=0)
        c1 = (s22 * r1 - s12 * r2) / det
        c2 = (s11 * r2 - s12 * r1) / det
        if (
            math.hypot(c1[0] - p0[0], c1[1] - p0[1]) > max_h
            or math.hypot(c2[0] - p3[0], c2[1] - p3[1]) > max_h
            or not (bx0 - pad_b <= c1[0] <= bx1 + pad_b and by0 - pad_b <= c1[1] <= by1 + pad_b)
            or not (bx0 - pad_b <= c2[0] <= bx1 + pad_b and by0 - pad_b <= c2[1] <= by1 + pad_b)
        ):
            return None
        pred = eval_cubic(p0, c1, c2, p3, u)
        err = float(np.linalg.norm(sub - pred, axis=1).max())
        if err <= tol:
            return ("C", c1, c2, p3)
        if it == 3 or err > 3.5 * tol:
            return None
        d1 = eval_cubic_d1(p0, c1, c2, p3, u)
        d2 = eval_cubic_d2(p0, c1, c2, p3, u)
        diff = pred - sub
        num = (diff * d1).sum(axis=1)
        den = (d1 * d1).sum(axis=1) + (diff * d2).sum(axis=1)
        u = np.clip(u - np.where(np.abs(den) > 1e-9, num / den, 0.0), 0.0, 1.0)
        u[0], u[-1] = 0.0, 1.0
    return None


def merge_exact_spans(pts, spans, tol, corner_set=None, closed=False, max_passes=4):
    """Merge adjacent segments directly against original polyline pts (ZERO cumulative drift!)."""
    if len(spans) < 2:
        return spans
    if corner_set is None:
        corner_set = set()
    cur = list(spans)
    for _ in range(max_passes):
        if len(cur) < 2:
            break
        nxt = []
        i = 0
        changed = False
        while i < len(cur):
            if i + 1 < len(cur):
                s1, a1, b1 = cur[i]
                s2, a2, b2 = cur[i + 1]
                if b1 == a2 and b2 > a1 and (b1 not in corner_set):
                    p0, p1, p2 = pts[a1], pts[b1], pts[b2]
                    c1_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    c2_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    is_micro_stub = (s1[0] == "L" and c1_len < 1.9) or (s2[0] == "L" and c2_len < 1.9)
                    allow = is_micro_stub
                    if not allow:
                        _, t_out = _seg_tangents(p0, s1)
                        t_in, _ = _seg_tangents(p1, s2)
                        if t_out is not None and t_in is not None and float(t_out[0] * t_in[0] + t_out[1] * t_in[1]) >= 0.80:
                            allow = True
                    if allow:
                        cand = _fit_single_exact(pts[a1:b2 + 1], tol)
                        if cand is not None:
                            nxt.append((cand, a1, b2))
                            i += 2
                            changed = True
                            continue
            nxt.append(cur[i])
            i += 1
        cur = nxt
        # Closed-loop wrap-around merge between last and first segment if no corner at 0
        if closed and len(cur) >= 3 and (0 not in corner_set):
            s_last, al, bl = cur[-1]
            s_first, af, bf = cur[0]
            if af == 0 and bl == len(pts) - 1 and bf < al:
                sub_wrap = np.vstack([pts[al:bl + 1], pts[1:bf + 1]])
                _, t_out = _seg_tangents(pts[al], s_last)
                t_in, _ = _seg_tangents(pts[0], s_first)
                if t_out is not None and t_in is not None and float(t_out[0] * t_in[0] + t_out[1] * t_in[1]) >= 0.82:
                    cand = _fit_single_exact(sub_wrap, tol)
                    if cand is not None:
                        # cand runs pts[al] -> pts[bf]; cur[1] starts at pts[bf]
                        cur = cur[1:-1] + [(cand, al, bf)]
                        changed = True
        if not changed:
            break
    return cur


def fit_cubic_free_single(pts, tol):
    p0, p3 = pts[0], pts[-1]
    chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    bx0, by0 = pts[:, 0].min(), pts[:, 1].min()
    bx1, by1 = pts[:, 0].max(), pts[:, 1].max()
    pad_b = max(chord * 0.30, 2.0)
    u = chord_params(pts)
    om = 1.0 - u
    b0, b1, b2, b3 = om ** 3, 3.0 * (om ** 2) * u, 3.0 * om * (u ** 2), u ** 3
    R = pts - b0[:, None] * p0 - b3[:, None] * p3
    a11, a12, a22 = float((b1 * b1).sum()), float((b1 * b2).sum()), float((b2 * b2).sum())
    det = a11 * a22 - a12 * a12
    if det < 1e-9:
        return None
    rhs1 = (b1[:, None] * R).sum(axis=0)
    rhs2 = (b2[:, None] * R).sum(axis=0)
    c1 = (a22 * rhs1 - a12 * rhs2) / det
    c2 = (a11 * rhs2 - a12 * rhs1) / det
    max_h = max(chord * 1.15, 3.0)
    if (
        math.hypot(c1[0] - p0[0], c1[1] - p0[1]) > max_h
        or math.hypot(c2[0] - p3[0], c2[1] - p3[1]) > max_h
        or not (bx0 - pad_b <= c1[0] <= bx1 + pad_b and by0 - pad_b <= c1[1] <= by1 + pad_b)
        or not (bx0 - pad_b <= c2[0] <= bx1 + pad_b and by0 - pad_b <= c2[1] <= by1 + pad_b)
    ):
        return None
    pred = eval_cubic(p0, c1, c2, p3, u)
    if float(np.linalg.norm(pts - pred, axis=1).max()) <= tol:
        return ("C", c1, c2, p3)
    return None


def fair_polyline_corners(pts, closed=False, corner_angle=48.0, corner_win=7, n_iter=20, max_dev=0.55):
    """Non-shrinking corner-preserving Taubin fairing: removes raster wobble with ZERO curvature shrinkage."""
    n = len(pts)
    if n < 8:
        return pts
    pts0 = pts.copy()
    if closed:
        p = pts[:-1].copy()
        m = len(p)
        corners = detect_corners(pts, closed=True, win=corner_win, angle_deg=corner_angle)
        if not corners:
            return _taubin_pass(pts0, pts0, closed=True, n_iter=n_iter, lam=0.45, mu=-0.47, max_disp=max_dev)
        corners = sorted(set(corners))
        c0 = corners[0]
        p_rot = np.roll(p, -c0, axis=0)
        p_rot = np.vstack([p_rot, p_rot[0:1]])
        rel_c = [c - c0 for c in corners] + [m]
        out = p_rot.copy()
        for k in range(len(rel_c) - 1):
            a, b = rel_c[k], rel_c[k + 1]
            span = b - a + 1
            if span >= 8:
                sub = p_rot[a:b + 1]
                out[a:b + 1] = _taubin_pass(sub, sub, closed=False, n_iter=n_iter, lam=0.45, mu=-0.47, max_disp=max_dev)
        p_unrot = np.roll(out[:-1], c0, axis=0)
        return np.vstack([p_unrot, p_unrot[0:1]])
    else:
        corners = detect_corners(pts, closed=False, win=corner_win, angle_deg=corner_angle)
        splits = [0] + sorted(set(corners)) + [n - 1]
        out = pts0.copy()
        for k in range(len(splits) - 1):
            a, b = splits[k], splits[k + 1]
            span = b - a + 1
            if span >= 8:
                sub = pts0[a:b + 1]
                out[a:b + 1] = _taubin_pass(sub, sub, closed=False, n_iter=n_iter, lam=0.45, mu=-0.47, max_disp=max_dev)
        return out


def _sample_seg(p0, seg, k=8):
    t = np.linspace(0.0, 1.0, k)
    typ = seg[0]
    if typ == "L":
        return (1.0 - t)[:, None] * p0 + t[:, None] * seg[1]
    elif typ == "Q":
        om = 1.0 - t
        return (om * om)[:, None] * p0 + (2.0 * om * t)[:, None] * seg[1] + (t * t)[:, None] * seg[2]
    else:
        return eval_cubic(p0, seg[1], seg[2], seg[3], t)


def _seg_tangents(p0, seg):
    typ = seg[0]
    if typ == "L":
        u = _unit_tangent(seg[1] - p0)
        return u, u
    elif typ == "Q":
        u0 = _unit_tangent(seg[1] - p0)
        if u0 is None:
            u0 = _unit_tangent(seg[2] - p0)
        u1 = _unit_tangent(seg[2] - seg[1])
        if u1 is None:
            u1 = _unit_tangent(seg[2] - p0)
        return u0, u1
    else:
        u0 = _unit_tangent(seg[1] - p0)
        if u0 is None:
            u0 = _unit_tangent(seg[2] - p0)
        if u0 is None:
            u0 = _unit_tangent(seg[3] - p0)
        u1 = _unit_tangent(seg[3] - seg[2])
        if u1 is None:
            u1 = _unit_tangent(seg[3] - seg[1])
        if u1 is None:
            u1 = _unit_tangent(seg[3] - p0)
        return u0, u1


def merge_smooth_segments(cycles, tol_merge=0.48, max_passes=3):
    """Merge adjacent smooth L/Q/C segments into single sweeping Beziers without rounding corners."""
    out_cycles = []
    for start_pt, segs in cycles:
        cur_start = np.asarray(start_pt, dtype=np.float64)
        cur_segs = list(segs)
        for _ in range(max_passes):
            if len(cur_segs) < 2:
                break
            nxt_segs = []
            p_cur = cur_start
            i = 0
            changed = False
            while i < len(cur_segs):
                if i + 1 < len(cur_segs):
                    s1, s2 = cur_segs[i], cur_segs[i + 1]
                    p1, p2 = s1[-1], s2[-1]
                    _, t_out = _seg_tangents(p_cur, s1)
                    t_in, _ = _seg_tangents(p1, s2)
                    c1_len = math.hypot(p1[0] - p_cur[0], p1[1] - p_cur[1])
                    c2_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    cos_req = 0.65 if (c1_len < 2.2 or c2_len < 2.2) else 0.84
                    if t_out is not None and t_in is not None and float(t_out[0] * t_in[0] + t_out[1] * t_in[1]) >= cos_req:
                        pts = np.vstack([_sample_seg(p_cur, s1, 8), _sample_seg(p1, s2, 8)[1:]])
                        cand = try_fit_line(pts, tol_merge)
                        if cand is None:
                            cand = try_fit_quad(pts, tol_merge)
                        if cand is None:
                            cand = fit_cubic_free_single(pts, tol_merge)
                        if cand is not None:
                            nxt_segs.append(cand)
                            p_cur = p2
                            i += 2
                            changed = True
                            continue
                nxt_segs.append(cur_segs[i])
                p_cur = cur_segs[i][-1]
                i += 1
            cur_segs = nxt_segs
            if not changed:
                break
        out_cycles.append((cur_start, cur_segs))
    return out_cycles


def simplify_cycle_lines(cycles, tol_l=0.35):
    """Merge consecutive collinear L segments inside stitched cycles to eliminate redundant anchors."""
    out_cycles = []
    for start_pt, segs in cycles:
        if len(segs) < 2:
            out_cycles.append((start_pt, segs))
            continue
        merged = []
        p_cur = start_pt
        i = 0
        while i < len(segs):
            if segs[i][0] != "L":
                merged.append(segs[i])
                p_cur = segs[i][-1]
                i += 1
                continue
            # Collect maximal run of L segments
            run_pts = [p_cur]
            while i < len(segs) and segs[i][0] == "L":
                run_pts.append(segs[i][1])
                i += 1
            p_cur = run_pts[-1]
            if len(run_pts) == 2:
                merged.append(("L", run_pts[1]))
            else:
                # Greedily collapse collinear L runs
                k0 = 0
                while k0 < len(run_pts) - 1:
                    best_k = k0 + 1
                    for k1 in range(len(run_pts) - 1, k0 + 1, -1):
                        sub = np.array(run_pts[k0:k1 + 1], dtype=np.float64)
                        if try_fit_line(sub, tol_l) is not None:
                            best_k = k1
                            break
                    merged.append(("L", run_pts[best_k]))
                    k0 = best_k
        out_cycles.append((start_pt, merged))
    return out_cycles


def fit_chain_segments(pts, closed=False, tol=0.36, corner_angle=46.0, corner_win=7):
    if len(pts) <= 2:
        return ([("L", pts[-1])] if len(pts) == 2 else []), pts[0]

    if closed:
        p = pts[:-1]
        m = len(p)
        corners = detect_corners(pts, closed=True, win=corner_win, angle_deg=corner_angle)
        smooth_loop = not corners
        if not corners:
            i0 = int(np.argmin(p[:, 0]))
            i1 = int(np.argmax(p[:, 0]))
            if i0 == i1:
                i1 = (i0 + m // 2) % m
            corners = sorted([i0, i1])
        else:
            corners = sorted(set(corners))
        c0 = corners[0]
        p_rot = np.roll(p, -c0, axis=0)
        p_rot = np.vstack([p_rot, p_rot[0:1]])
        rel_c = [c - c0 for c in corners] + [m]
        spans = []
        for k in range(len(rel_c) - 1):
            a_i = rel_c[k]
            sub = p_rot[a_i:rel_c[k + 1] + 1]
            if len(sub) < 2:
                continue
            if smooth_loop and m >= 8:
                idx_s = a_i % m
                idx_e = rel_c[k + 1] % m
                w = min(4, max(1, m // 8))
                tL = _unit_tangent(p_rot[(idx_s + w) % m] - p_rot[(idx_s - w) % m])
                tR_fwd = _unit_tangent(p_rot[(idx_e + w) % m] - p_rot[(idx_e - w) % m])
                tR = (-tR_fwd) if tR_fwd is not None else None
                spans.extend(fit_cubic_g1_spans(sub, tol, i0=a_i, tL=tL, tR=tR))
            else:
                spans.extend(fit_cubic_g1_spans(sub, tol, i0=a_i))
        real_corners = set() if smooth_loop else set(rel_c[:-1])
        spans = merge_exact_spans(p_rot, spans, tol=tol * 1.06, corner_set=real_corners, closed=True, max_passes=4)
        if not spans:
            return [], p_rot[0]
        return [seg for seg, _, _ in spans], p_rot[spans[0][1]]
    else:
        corners = detect_corners(pts, closed=False, win=corner_win, angle_deg=corner_angle)
        splits = [0] + sorted(set(corners)) + [len(pts) - 1]
        spans = []
        for k in range(len(splits) - 1):
            a_i = splits[k]
            sub = pts[a_i:splits[k + 1] + 1]
            if len(sub) < 2:
                continue
            spans.extend(fit_cubic_g1_spans(sub, tol, i0=a_i))
        spans = merge_exact_spans(pts, spans, tol=tol * 1.06, corner_set=set(corners), closed=False, max_passes=4)
        return [seg for seg, _, _ in spans], pts[0]


def reverse_segments(segs, start_pt):
    starts = [start_pt]
    for s in segs:
        starts.append(s[-1])
    rev = []
    for i in range(len(segs) - 1, -1, -1):
        s = segs[i]
        p_prev = starts[i]
        typ = s[0]
        if typ == "L":
            rev.append(("L", p_prev))
        elif typ == "Q":
            rev.append(("Q", s[1], p_prev))
        elif typ == "C":
            rev.append(("C", s[2], s[1], p_prev))
    return rev, starts[-1]


def _join_nums(nums):
    out = [nums[0]]
    for s in nums[1:]:
        prev = out[-1]
        if s.startswith("-"):
            out.append(s)
        elif s.startswith(".") and "." in prev:
            out.append(s)
        else:
            out.append(" " + s)
    return "".join(out)


def segments_to_svg_d(cycles, dec=1, close_cycles=True, units=1):
    out = []
    for start_pt, segs in cycles:
        if not segs:
            continue
        sx, sy = round(float(start_pt[0])*units, dec), round(float(start_pt[1])*units, dec)
        out.append("M" + _join_nums([fmt(sx, dec), fmt(sy, dec)]))
        cx, cy = sx, sy
        last_cmd = ""

        def step_nums(pt):
            nonlocal cx, cy
            nx, ny = round(float(pt[0])*units, dec), round(float(pt[1])*units, dec)
            dx, dy = nx - cx, ny - cy
            cx, cy = nx, ny
            return [fmt(dx, dec), fmt(dy, dec)]

        def from_nums(pt, bx, by):
            nx, ny = round(float(pt[0])*units, dec), round(float(pt[1])*units, dec)
            return [fmt(nx - bx, dec), fmt(ny - by, dec)]

        for seg in segs:
            typ = seg[0]
            if typ == "L":
                nx, ny = round(float(seg[1][0])*units, dec), round(float(seg[1][1])*units, dec)
                if nx == cx and ny == cy:
                    continue
                if ny == cy:
                    s = fmt(nx - cx, dec)
                    out.append(("h" if last_cmd != "h" else ("" if s.startswith("-") else " ")) + s)
                    cx = nx
                    last_cmd = "h"
                elif nx == cx:
                    s = fmt(ny - cy, dec)
                    out.append(("v" if last_cmd != "v" else ("" if s.startswith("-") else " ")) + s)
                    cy = ny
                    last_cmd = "v"
                else:
                    body = _join_nums(step_nums(seg[1]))
                    out.append((("" if body.startswith("-") else " ") if last_cmd == "l" else "l") + body)
                    last_cmd = "l"
            elif typ == "Q":
                bx, by = cx, cy
                body = _join_nums(from_nums(seg[1], bx, by) + step_nums(seg[2]))
                out.append((("" if body.startswith("-") else " ") if last_cmd == "q" else "q") + body)
                last_cmd = "q"
            elif typ == "C":
                bx, by = cx, cy
                body = _join_nums(from_nums(seg[1], bx, by) + from_nums(seg[2], bx, by) + step_nums(seg[3]))
                out.append((("" if body.startswith("-") else " ") if last_cmd == "c" else "c") + body)
                last_cmd = "c"
        if close_cycles:
            out.append("Z")
            last_cmd = "Z"
    return "".join(out)


def stitch_region_cycles(region_id, incident_chains):
    cycles = []
    out_map = defaultdict(list)
    open_list = []

    for item in incident_chains:
        vs, ve, spt, segs, ang_s, ang_e, is_closed, _other = item
        if is_closed:
            cycles.append((spt, segs))
        else:
            open_list.append(item)
            out_map[vs].append(len(open_list) - 1)

    used = [False] * len(open_list)
    for i in range(len(open_list)):
        if used[i]:
            continue
        used[i] = True
        vs0, cur_v, spt0, segs_acc, _, cur_end_ang, _, _ = open_list[i]
        segs_acc = list(segs_acc)
        guard = 0
        while cur_v != vs0 and guard < len(open_list) + 5:
            guard += 1
            cands = [j for j in out_map[cur_v] if not used[j]]
            if not cands:
                break
            if len(cands) == 1:
                nxt = cands[0]
            else:
                in_rev = cur_end_ang + math.pi
                best_j = cands[0]
                best_turn = 1e9
                for j in cands:
                    turn = (open_list[j][4] - in_rev) % (2.0 * math.pi)
                    if turn < 1e-6:
                        turn = 2.0 * math.pi
                    if turn < best_turn:
                        best_turn = turn
                        best_j = j
                nxt = best_j
            used[nxt] = True
            _, cur_v, _, segs_n, _, cur_end_ang, _, _ = open_list[nxt]
            segs_acc.extend(segs_n)
        cycles.append((spt0, segs_acc))
    return cycles


# ============================================================================
# Shared Gradient & Soft-Shading Engine
# ============================================================================

def fit_region_fill(mask_local, orig_rgb, x0, y0, scale, defs_list,
                    grad_min_area=260, grad_min_rms=3.0, erode_iter=1,
                    lin_ratio=0.85, col_span_min=6.0, use_median_base=True):
    if erode_iter > 0:
        er = cv2.erode(mask_local, np.ones((3, 3), np.uint8), iterations=erode_iter)
        sample_mask = er if er.sum() >= 18 else mask_local
    else:
        sample_mask = mask_local

    ys, xs = np.nonzero(sample_mask)
    cols = orig_rgb[y0 + ys, x0 + xs].astype(np.float64)
    mean_rgb = cols.mean(axis=0)
    if use_median_base:
        med_rgb = np.median(cols, axis=0)
        near_med = (np.linalg.norm(cols - med_rgb, axis=1) < 5.5).mean()
        base_rgb = med_rgb if near_med > 0.45 else mean_rgb
    else:
        base_rgb = mean_rgb

    flat_rms = float(np.sqrt(((cols - mean_rgb) ** 2).mean()))
    ys_all, xs_all = np.nonzero(mask_local)
    pred_all = np.broadcast_to(base_rgb, (len(ys_all), 3)).copy()

    if len(ys) < grad_min_area or flat_rms < grad_min_rms:
        return hex_color(base_rgb), pred_all, base_rgb

    if len(ys) > 8000:
        sel = np.linspace(0, len(ys) - 1, 8000).astype(int)
        ys_s, xs_s, cols_s = ys[sel], xs[sel], cols[sel]
    else:
        ys_s, xs_s, cols_s = ys, xs, cols

    cx_l, cy_l = xs_s.mean(), ys_s.mean()
    dx, dy = xs_s - cx_l, ys_s - cy_l

    A = np.stack([np.ones_like(dx), dx, dy], axis=1)
    coef, *_ = np.linalg.lstsq(A, cols_s, rcond=None)
    B = coef[1:]
    U, Sv, _ = np.linalg.svd(B)
    direction = U[:, 0]
    directions = [direction]
    if not use_median_base and len(dx) >= 100:
        axes = np.linalg.eigh(A[:, 1:].T @ A[:, 1:])[1]
        directions.extend(axes.T)
        if len(dx) > 500:
            # The main curvature axis models a highlight crossing an
            # entire region even when its mean slope nearly vanishes.
            quad = np.column_stack((A, dx*dx, 2*dx*dy, dy*dy))
            a, b, c = np.linalg.lstsq(quad, cols_s.mean(1), rcond=None)[0][-3:]
            directions.extend(np.linalg.eigh([[a,b],[b,c]])[1].T)
            angle = math.atan2(direction[1], direction[0])
            for offset in (-.35,-.15,.15,.35):
                directions.append([math.cos(angle+offset), math.sin(angle+offset)])
    best_kind = "flat"
    best_rms = flat_rms
    best_data = None

    for direction in directions:
        proj_s = dx * direction[0] + dy * direction[1]
        t0, t1 = np.percentile(proj_s, [2, 98])
        if t1 - t0 <= 2.5:
            continue
        u_s = np.clip((proj_s - t0) / (t1 - t0), 0.0, 1.0)
        n_stops = 5 if len(ys_s) >= 200 else 3
        knots = np.linspace(0.0, 1.0, n_stops)
        Hmat = np.zeros((len(u_s), n_stops), dtype=np.float64)
        step_u = 1.0 / (n_stops - 1)
        idx_l = np.clip((u_s / step_u).astype(int), 0, n_stops - 2)
        frac = (u_s - idx_l * step_u) / step_u
        rows = np.arange(len(u_s))
        Hmat[rows, idx_l] = 1.0 - frac
        Hmat[rows, idx_l + 1] = frac
        HtH = Hmat.T @ Hmat + 3e-2 * np.eye(n_stops)
        stop_cols = np.clip(np.linalg.solve(HtH, Hmat.T @ cols_s + (.03*mean_rgb if not use_median_base else 0)), 0.0, 255.0)
        lin_pred_s = Hmat @ stop_cols
        lin_rms = float(np.sqrt(((cols_s - lin_pred_s) ** 2).mean()))
        col_span = float(np.linalg.norm(stop_cols.max(axis=0) - stop_cols.min(axis=0)))
        if lin_rms < min(flat_rms * lin_ratio, best_rms) and col_span >= col_span_min:
            best_kind = "linear"
            best_rms = lin_rms
            best_data = (direction, cx_l, cy_l, t0, t1, knots, stop_cols)

    if len(ys_s) >= 120:
        diff_mag = np.linalg.norm(cols_s - mean_rgb, axis=1)
        top_m = diff_mag >= np.percentile(diff_mag, 82)
        if top_m.sum() >= 18:
            rcx = float(xs_s[top_m].mean())
            rcy = float(ys_s[top_m].mean())
            rad_s = np.hypot(xs_s - rcx, ys_s - rcy)
            r_max = float(np.percentile(rad_s, 97))
            if r_max > 4.0:
                ur_s = np.clip(rad_s / r_max, 0.0, 1.0)
                n_rs = 4
                rknots = np.linspace(0.0, 1.0, n_rs)
                Hmat = np.zeros((len(ur_s), n_rs), dtype=np.float64)
                step_r = 1.0 / (n_rs - 1)
                idx_l = np.clip((ur_s / step_r).astype(int), 0, n_rs - 2)
                frac = (ur_s - idx_l * step_r) / step_r
                rows = np.arange(len(ur_s))
                Hmat[rows, idx_l] = 1.0 - frac
                Hmat[rows, idx_l + 1] = frac
                HtH = Hmat.T @ Hmat + 3e-2 * np.eye(n_rs)
                r_cols = np.clip(np.linalg.solve(HtH, Hmat.T @ cols_s), 0.0, 255.0)
                rad_pred_s = Hmat @ r_cols
                rad_rms = float(np.sqrt(((cols_s - rad_pred_s) ** 2).mean()))
                col_span = float(np.linalg.norm(r_cols.max(axis=0) - r_cols.min(axis=0)))
                if rad_rms < best_rms * 0.92 and rad_rms < flat_rms * (lin_ratio - 0.02) and col_span >= col_span_min:
                    best_kind = "radial"
                    best_rms = rad_rms
                    best_data = (rcx, rcy, r_max, rknots, r_cols)

    if best_kind == "flat":
        return hex_color(base_rgb), pred_all, base_rgb

    def simplify_stops(knots, scols, eps=2.8):
        keep = [0]
        for i in range(1, len(knots) - 1):
            t_prev, t_cur, t_next = knots[keep[-1]], knots[i], knots[i + 1]
            alpha = (t_cur - t_prev) / max(t_next - t_prev, 1e-9)
            interp = scols[keep[-1]] * (1.0 - alpha) + scols[i + 1] * alpha
            if np.linalg.norm(scols[i] - interp) > eps:
                keep.append(i)
        keep.append(len(knots) - 1)
        return knots[keep], scols[keep]

    gid = f"g{len(defs_list)}"
    if best_kind == "linear":
        direction, cx_l, cy_l, t0, t1, knots, stop_cols = best_data
        sk, sc = simplify_stops(knots, stop_cols)
        gx1 = (x0 + (.5 if scale < 1 else 0) + cx_l + direction[0] * t0) / scale
        gy1 = (y0 + (.5 if scale < 1 else 0) + cy_l + direction[1] * t0) / scale
        gx2 = (x0 + (.5 if scale < 1 else 0) + cx_l + direction[0] * t1) / scale
        gy2 = (y0 + (.5 if scale < 1 else 0) + cy_l + direction[1] * t1) / scale
        stops_s = "".join(
            (f'<stop stop-color="{hex_color(c)}"/>' if k <= 1e-4 else f'<stop offset="{fmt(k, 2)}" stop-color="{hex_color(c)}"/>')
            for k, c in zip(sk, sc)
        )
        defs_list.append(
            f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'x1="{fmt(gx1)}" y1="{fmt(gy1)}" x2="{fmt(gx2)}" y2="{fmt(gy2)}">'
            f"{stops_s}</linearGradient>"
        )
        proj_all = (xs_all - cx_l) * direction[0] + (ys_all - cy_l) * direction[1]
        u_all = np.clip((proj_all - t0) / (t1 - t0), 0.0, 1.0)
        for ch in range(3):
            pred_all[:, ch] = np.interp(u_all, sk, sc[:, ch])
        return f"url(#{gid})", pred_all, mean_rgb

    else:
        rcx, rcy, r_max, rknots, r_cols = best_data
        sk, sc = simplify_stops(rknots, r_cols)
        gcx = (x0 + (.5 if scale < 1 else 0) + rcx) / scale
        gcy = (y0 + (.5 if scale < 1 else 0) + rcy) / scale
        gr = r_max / scale
        stops_s = "".join(
            (f'<stop stop-color="{hex_color(c)}"/>' if k <= 1e-4 else f'<stop offset="{fmt(k, 2)}" stop-color="{hex_color(c)}"/>')
            for k, c in zip(sk, sc)
        )
        defs_list.append(
            f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'cx="{fmt(gcx)}" cy="{fmt(gcy)}" r="{fmt(gr)}">'
            f"{stops_s}</radialGradient>"
        )
        rad_all = np.hypot(xs_all - rcx, ys_all - rcy)
        u_all = np.clip(rad_all / r_max, 0.0, 1.0)
        for ch in range(3):
            pred_all[:, ch] = np.interp(u_all, sk, sc[:, ch])
        return f"url(#{gid})", pred_all, mean_rgb


def fit_soft_airbrush_overlays(
    mask_local, filled_host_mask, orig_rgb, grad_map, base_pred_vals,
    x0, y0, scale, defs_list,
    max_blobs=4, max_attempts=16, min_blob_rgb=11.0,
    sigma_smooth=10.5, min_valid_px=260, min_sm_ratio=0.52,
    grad_cut=7.5, mse_improve_req=0.68, reject_dark_smudge=True,
    return_updated_pred=False,
):
    h, w = mask_local.shape
    ys, xs = np.nonzero(mask_local)
    cur_pred = np.zeros((h, w, 3), dtype=np.float32)
    cur_pred[ys, xs] = base_pred_vals.astype(np.float32)
    if len(ys) < max(min_valid_px * 2, 220):
        return ([], cur_pred[ys, xs]) if return_updated_pred else []

    orig_patch = orig_rgb[y0:y0 + h, x0:x0 + w].astype(np.float32)
    g_patch = grad_map[y0:y0 + h, x0:x0 + w]

    ek = 5 if scale >= 1.8 else 3
    er_outer = cv2.erode(filled_host_mask, np.ones((ek, ek), np.uint8), iterations=1)
    if er_outer.sum() < min_valid_px:
        er_outer = filled_host_mask
    smooth_valid = (er_outer > 0) & (mask_local > 0) & (g_patch < grad_cut)
    if int(smooth_valid.sum()) < min_valid_px:
        return ([], cur_pred[ys, xs]) if return_updated_pred else []

    m_f = smooth_valid.astype(np.float32)
    m_blur = np.maximum(cv2.GaussianBlur(m_f, (0, 0), sigma_smooth), 1e-4)
    active = (er_outer > 0)

    overlays = []
    prof_k = np.array([0.0, 0.35, 0.70, 1.0])
    prof_a = np.array([1.0, 0.72, 0.25, 0.0])

    for _attempt in range(max_attempts):
        if len(overlays) >= max_blobs:
            break
        diff = (orig_patch - cur_pred) * m_f[..., None]
        sm_res = np.stack(
            [cv2.GaussianBlur(diff[..., c], (0, 0), sigma_smooth) / m_blur for c in range(3)],
            axis=-1,
        )
        sm_mag = np.linalg.norm(sm_res, axis=-1) * active
        if float(sm_mag.max()) < min_blob_rgb:
            break

        cand_mask = (sm_mag >= min_blob_rgb).astype(np.uint8)
        n_cc, cc = cv2.connectedComponents(cand_mask, 8)
        if n_cc <= 1:
            break
        best_lbl = 0
        best_energy = 0.0
        for lbl in range(1, n_cc):
            cm = (cc == lbl)
            if int((cm & smooth_valid).sum()) < min_valid_px:
                active[cm] = False
                m_f[cm] = 0.0
                continue
            energy = float((sm_mag[cm] ** 2).sum())
            if energy > best_energy:
                best_energy = energy
                best_lbl = lbl
        if best_lbl == 0:
            break

        cm_best = (cc == best_lbl)
        masked_mag = np.where(cm_best, sm_mag, -1.0)
        py, px = np.unravel_index(int(masked_mag.argmax()), (h, w))

        peak_vec = sm_res[py, px]
        peak_norm = float(np.linalg.norm(peak_vec))
        if peak_norm < min_blob_rgb:
            active[cm_best] = False
            continue
        unit_vec = peak_vec / peak_norm
        proj = (sm_res * unit_vec[None, None, :]).sum(axis=-1) * active

        blob_mask = (proj >= 0.30 * peak_norm).astype(np.uint8)
        _, cc2 = cv2.connectedComponents(blob_mask, 8)
        lbl2 = cc2[py, px]
        if lbl2 == 0:
            active[cm_best] = False
            continue
        bmask = (cc2 == lbl2)
        b_valid = bmask & (m_f > 0)
        if int(b_valid.sum()) < min_valid_px:
            active[bmask] = False
            m_f[bmask] = 0.0
            continue

        raw_e = float((diff[b_valid] ** 2).mean())
        sm_e = float((sm_res[b_valid] ** 2).mean())
        if raw_e < 1e-3 or (sm_e / raw_e) < min_sm_ratio:
            active[bmask] = False
            m_f[bmask] = 0.0
            continue

        bys, bxs = np.nonzero(bmask)
        bw = proj[bys, bxs].astype(np.float64)
        wsum = bw.sum()
        cx = float((bxs * bw).sum() / wsum)
        cy = float((bys * bw).sum() / wsum)
        ddx, ddy = bxs - cx, bys - cy
        cxx = float((bw * ddx * ddx).sum() / wsum)
        cyy = float((bw * ddy * ddy).sum() / wsum)
        cxy = float((bw * ddx * ddy).sum() / wsum)
        evals, evecs = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
        min_ev = 16.0 if scale >= 1.8 else 4.0
        evals = np.maximum(evals, min_ev)
        rx = float(math.sqrt(evals[1]) * 2.55)
        ry = float(math.sqrt(evals[0]) * 2.55)
        ang_rad = math.atan2(evecs[1, 1], evecs[0, 1])
        ang_deg = math.degrees(ang_rad)

        icy, icx = int(round(np.clip(cy, 0, h - 1))), int(round(np.clip(cx, 0, w - 1)))
        if mask_local[icy, icx]:
            base_c = cur_pred[icy, icx].astype(np.float64)
        else:
            base_c = cur_pred[b_valid].mean(axis=0).astype(np.float64)

        yy_g, xx_g = np.mgrid[0:h, 0:w]
        ca, sa = math.cos(-ang_rad), math.sin(-ang_rad)
        gx_r = (xx_g - cx) * ca - (yy_g - cy) * sa
        gy_r = (xx_g - cx) * sa + (yy_g - cy) * ca
        re_map = np.hypot(gx_r / max(rx, 1.0), gy_r / max(ry, 1.0))

        in_ell = (re_map < 1.0) & smooth_valid
        if int(in_ell.sum()) < min_valid_px:
            active[bmask] = False
            m_f[bmask] = 0.0
            continue

        r_in = re_map[in_ell]
        w_in = np.interp(r_in, prof_k, prof_a)
        actual_diff = (orig_patch[in_ell] - cur_pred[in_ell]).astype(np.float64)
        delta_c = (w_in[:, None] * actual_diff).sum(axis=0) / max(float((w_in * w_in).sum()), 1e-6)

        if reject_dark_smudge:
            pred_center = base_c + delta_c
            pred_lum = 0.299 * pred_center[0] + 0.587 * pred_center[1] + 0.114 * pred_center[2]
            lum_drop = -(0.299 * delta_c[0] + 0.587 * delta_c[1] + 0.114 * delta_c[2])
            if lum_drop > 32.0 and pred_lum < 145.0:
                active[bmask] = False
                m_f[bmask] = 0.0
                continue

        before_mse = float((actual_diff ** 2).mean())
        after_mse = float(((actual_diff - w_in[:, None] * delta_c[None, :]) ** 2).mean())
        if after_mse >= before_mse * mse_improve_req or np.linalg.norm(delta_c) < min_blob_rgb:
            active[bmask] = False
            m_f[bmask] = 0.0
            continue

        req_a = 0.35
        for ch in range(3):
            if delta_c[ch] > 0:
                req_a = max(req_a, delta_c[ch] / max(255.0 - base_c[ch], 1e-3))
            elif delta_c[ch] < 0:
                req_a = max(req_a, -delta_c[ch] / max(base_c[ch], 1e-3))
        alpha_max = float(np.clip(req_a * 1.15, 0.22, 0.90))
        target_rgb = np.clip(base_c + delta_c / alpha_max, 0.0, 255.0)
        eff_delta = alpha_max * (target_rgb - base_c)
        after_mse2 = float(((actual_diff - w_in[:, None] * eff_delta[None, :]) ** 2).mean())
        if after_mse2 >= before_mse * (mse_improve_req + 0.08):
            active[bmask] = False
            m_f[bmask] = 0.0
            continue

        if scale < 1:
            # Verify source-over, including high-gradient pixels excluded
            # from the fit, with the same rounded color/stops as the SVG.
            target_rgb = np.rint(target_rgb)
            w_full = np.interp(re_map, prof_k, np.round(prof_a*alpha_max, 2))
            active_px = (w_full > 0) & (mask_local > 0)
            residual = orig_patch[active_px] - cur_pred[active_px]
            change = w_full[active_px, None]*(target_rgb-cur_pred[active_px])
            gain = np.sum(change*(2*residual-change))
            if gain < max(26000, .12*np.sum(residual**2)):
                active[bmask] = False
                m_f[bmask] = 0
                continue
        else:
            w_full = np.interp(np.clip(re_map, 0.0, 1.0), prof_k, prof_a) * alpha_max
        cur_pred = cur_pred * (1.0 - w_full[..., None]) + target_rgb.astype(np.float32)[None, None, :] * w_full[..., None]

        gid = f"b{len(defs_list)}"
        col_hex = hex_color(target_rgb)
        stops_s = "".join(
            (f'<stop stop-color="{col_hex}" stop-opacity="{fmt(a * alpha_max, 2)}"/>'
             if k <= 1e-4 else
             f'<stop offset="{fmt(k, 2)}" stop-color="{col_hex}" stop-opacity="{fmt(a * alpha_max, 2)}"/>')
            for k, a in zip(prof_k, prof_a)
        )
        defs_list.append(
            f'<radialGradient id="{gid}">{stops_s}</radialGradient>'
        )
        gcx = (x0 + cx + (.5 if scale < 1 else 0)) / scale
        gcy = (y0 + cy + (.5 if scale < 1 else 0)) / scale
        grx = rx / scale
        gry = ry / scale
        tr = f' transform="rotate({fmt(ang_deg, 1)} {fmt(gcx)} {fmt(gcy)})"' if abs(ang_deg) > 1.0 and abs(grx - gry) / max(grx, gry) > 0.08 else ""
        overlays.append(
            f'<ellipse cx="{fmt(gcx)}" cy="{fmt(gcy)}" rx="{fmt(grx)}" ry="{fmt(gry)}" fill="url(#{gid})"{tr}/>'
        )

    if return_updated_pred:
        return overlays, cur_pred[ys, xs]
    return overlays


# ============================================================================
# Shared Closed-Loop Sharp Residual Micro-Detail Recovery Engine
# ============================================================================

def render_feedback(page, svg):
    """Render exactly the serialized geometry at device scale 1."""
    page.set_content('<!doctype html><body style="margin:0;overflow:hidden">'+svg+'</body>')
    png = page.screenshot()
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32)


def detail_shape(mask, x, y, tolerance):
    """Trace a subpixel smooth isophote with Bezier curves (zero jagged polygon crumbs!)."""
    h, w = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    high = cv2.resize(padded, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    high = cv2.GaussianBlur(high, (0, 0), 0.9)
    contours, _ = cv2.findContours((high >= 112).astype(np.uint8),
                                   cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    polys, cycles = [], []
    for c in contours:
        if len(c) < 8:
            continue
        area4 = cv2.contourArea(c)
        if area4 < 24.0:
            continue
        p0 = c.reshape(-1, 2).astype(np.float64) - 4.0
        # Reject tiny jagged splinter crumbs (huge perimeter^2 / area on small blobs)
        perim = float(cv2.arcLength(c, True))
        if area4 < 160.0 and (perim * perim) / max(area4, 1.0) > 65.0:
            continue
        # Smooth contour in 4x space before fitting curves!
        p_closed = np.vstack([p0, p0[0:1]])
        p_sm = _taubin_pass(p_closed, p_closed, True, n_iter=4, lam=0.42, mu=-0.44, max_disp=1.6)
        # Convert to 4x global integer-quarter-pixel coords for compact SVG inside scale(.25)
        p_glob = p_sm + np.array([4.0 * x, 4.0 * y])
        segs, spt = fit_chain_segments(p_glob, closed=True, tol=tolerance * 4.0, corner_angle=48.0, corner_win=6)
        if not segs:
            continue
        cycles.append((spt, segs))
        # Rasterize smoothed polygon for exact coverage scoring
        polys.append(np.rint(p_sm[:-1] * 2.0 + 1.0).astype(np.int32))
    if not cycles:
        return None, None
    d_str = segments_to_svg_d(cycles, dec=0)
    if not d_str:
        return None, None
    cover = np.zeros((h * 8, w * 8), np.uint8)
    cv2.fillPoly(cover, polys, 255)
    return d_str, cv2.resize(cover, (w, h), interpolation=cv2.INTER_AREA) / 255.0


def fit_glaze(target, under, coverage):
    """Least squares source-over fit with bounded opacity and rounded sRGB."""
    weight = coverage[:, None]
    old = weight * under
    diff = target - under
    norm = float(coverage @ coverage)
    if norm < .1:
        return None
    mean = coverage @ old / norm
    delta = coverage @ diff / norm
    # Project out the constant color term and solve for alpha. The
    # smallest unclipped alpha is also a candidate when color saturates.
    variation = old - weight * mean
    alpha = -np.sum(variation * diff) / max(np.sum(variation**2), .001)
    required = np.max(np.maximum(delta/(255.01-mean), -delta/(mean+.01)))
    alphas = np.array([1., np.clip(max(alpha,required), .05, 1.), np.clip(alpha, .08, 1.)])
    alphas = np.round(alphas, 2)
    colors = np.clip(np.rint(mean + delta / alphas[:,None]), 0, 255)
    # Evaluate gain through dot products, including partially covered pixels.
    offset = alphas[:, None] * (colors-mean)
    gains = (norm*(offset*(2*delta-offset)).sum(1)
             - alphas*(2*np.sum(variation*diff)+alphas*np.sum(variation**2)))
    best = np.argmax(gains * [1.07, 1., 1.])
    return gains[best], colors[best], alphas[best]


def synthesize_residual_details(orig_rgb, canvas, fg_mask, sal_map, threshold, budget):
    """Rank coherent residuals by weighted error reduction per SVG byte."""
    diff = orig_rgb - canvas
    lum = diff.mean(2)
    mag = np.sqrt(np.mean(diff*diff, axis=2))
    hot = fg_mask & (mag >= threshold)
    candidates = []
    cel = sal_map is None
    if not cel:
        # Weight local structure where luminance variance is small:
        # a faint strand on a smooth background is perceptually important.
        def local(a):
            return cv2.blur(a, (7, 7))
        def variance(a):
            return np.maximum(0, local(a*a)-local(a)**2)
        denom = 58.5 + variance(orig_rgb.mean(2)) + variance(canvas.mean(2))
        contrast = (lum-local(lum))**2 * local(1/denom)
        merit = mag*mag + 2500*contrast
    for sign in (False, True):
        binary = (hot & ((lum >= 0) == sign)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        energy = np.bincount(labels.ravel(), weights=(mag*mag).ravel())
        value = energy if cel else np.bincount(labels.ravel(), weights=merit.ravel())
        sal = None if cel else np.bincount(labels.ravel(), weights=sal_map.ravel())
        for i in np.flatnonzero((stats[:, 4] >= 3) & (stats[:,4] < 20000) & (energy > 550)):
            if i == 0:
                continue
            x,y,w,h,n = stats[i].tolist()
            if n < 6 and energy[i] < n * 24**2/3:
                continue
            importance = 1 if cel else (.9 + .004*(sal[i]/n)**2)
            estimate = value[i] * importance / ((28+4*n**.72) if cel else (34+3.8*n**.86))
            candidates.append((estimate, importance, x,y,w,h,i,labels))

    candidates.sort(key=lambda c: -c[0])
    paths = []
    spent = 0
    for _, priority, x,y,w,h,i,labels in candidates:
        if spent >= budget:
            break
        region = np.s_[y:y+h,x:x+w]
        member = labels[region] == i
        # Preserve the strength of fractional edge samples at the contour.
        strength = mag[region]
        peak = max(threshold, float(strength[member].mean()))
        mask = np.where(member, np.minimum(255, strength*(255/peak)), 0).astype(np.uint8)
        d, cover = detail_shape(mask, x, y, .45 if cel else (.56 if priority>1.6 else .78))
        if not d:
            continue
        hit = cover > 0
        if cel and not fg_mask[region][hit].all():
            continue
        target, under = orig_rgb[region][hit], canvas[region][hit]
        fit = fit_glaze(target, under, cover[hit])
        if fit is None:
            continue
        gain, color, alpha = fit
        if gain < .18 * np.sum((target-under)**2):
            continue
        opacity = '' if alpha == 1 else f' opacity="{fmt(alpha,2)}"'
        path = f'<path fill="{hex_color(color)}"{opacity} d="{d}"/>'
        if len(path) + spent > budget:
            if budget-spent < 80:
                break
            continue
        paths.append(path)
        spent += len(path)
        canvas[region][hit] = under + (color-under)*(alpha*cover[hit,None])
    return paths


def soften_transitions(orig, canvas, fg, budget):
    """Bridge artificial value jumps across patches of continuous tone.

    Select centers by excess gradient on smooth source areas, fit radial
    opacity and color to the full disk, and reject any increase in SSE.
    """
    h, w = fg.shape
    def slope(rgb):
        lum = rgb.mean(2)
        return cv2.magnitude(cv2.Sobel(lum, -1, 1, 0), cv2.Sobel(lum, -1, 0, 1))/8

    raw = slope(orig)
    smooth = cv2.blur(np.minimum(raw, 15), (11,11))
    excess = np.maximum(0, slope(canvas) - raw)
    weight = np.clip((2.6-smooth)/1.5, 0, 1) * fg
    score = cv2.blur(np.minimum(8,excess)**2 * weight, (11,11)) * weight
    maxima = cv2.dilate(score, np.ones((17,17), np.uint8))
    centers = np.argwhere((score == maxima) & (score > .1))
    centers = sorted(centers, key=lambda pt: -score[tuple(pt)])
    paths = []
    spent = 0
    for y,x in centers[:600]:
        if spent+240 > budget:
            break
        best = None
        for radius in (48, 28, 16):
            region = np.s_[max(0,y-radius):min(h,y+radius+1),
                           max(0,x-radius):min(w,x+radius+1)]
            yy, xx = np.ogrid[region]
            cover = np.maximum(0., 1-np.hypot(xx-x,yy-y)/radius)
            hit = cover > 0
            a, b = orig[region][hit], canvas[region][hit]
            fit = fit_glaze(a, b, cover[hit])
            if fit is None:
                continue
            gain, col, alpha = fit
            if alpha < .18 or gain < max(1300, .12*np.sum((a-b)**2)):
                continue
            if best is None or gain > best[0]:
                best = gain, radius, col, alpha, region, cover
        if best is None:
            continue
        _, r, col, alpha, region, cover = best
        color = hex_color(col)
        gid = f't{len(paths)}'
        path = (f'<radialGradient id="{gid}"><stop stop-color="{color}" stop-opacity="{fmt(alpha,2)}"/>'
                f'<stop offset="1" stop-color="{color}" stop-opacity="0"/></radialGradient>'
                f'<circle cx="{x}.5" cy="{y}.5" r="{r}" fill="url(#{gid})"/>')
        paths.append(path)
        spent += len(path)
        canvas[region] += (col-canvas[region])*(cover[..., None]*alpha)
    return paths



def refine_svg(orig_rgb, fg, sal_map, defs, elements, sil_d):
    from playwright.sync_api import sync_playwright
    h, w = fg.shape
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">'
            f'<defs>{"".join(defs)}</defs>')
    if sil_d:
        head += '<g clip-path="url(#sil)">'
    tail = ('</g>' if sil_d else '') + '</svg>'
    cel = sal_map is None
    def assemble():
        return head+''.join(elements)+tail
    scale_area = math.sqrt((w * h) / (1024.0 * 1536.0))
    limit = int((239 * 1024 if cel else 948 * 1024) * max(0.35, min(2.5, scale_area)))
    room = limit-len(assemble())-300
    passes = [(36, .68), (18, .32)] if cel else [(24,.22), (13,.27), (7,.51)]
    count = 0
    if room < 100:
        return count
    fg_eval = fg
    if sil_d and not cel:
        # Avoid chasing white-background antialiasing fringes on transparent photo cutouts
        fg_er = cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if fg_er.any():
            fg_eval = fg_er
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport=dict(width=w, height=h))
            if not cel:
                canvas = render_feedback(page, assemble())
                transitions = soften_transitions(orig_rgb, canvas, fg_eval, min(30000, room // 12))
                elements.extend(transitions)
                room -= sum(map(len, transitions))
                print(f"    soft transitions: {len(transitions)}", flush=True)
            left = 0
            for threshold, fraction in passes:
                canvas = render_feedback(page, assemble())
                left += int(room * fraction)
                paths = synthesize_residual_details(orig_rgb, canvas, fg_eval, sal_map, threshold, left)
                left -= sum(map(len, paths))
                if paths:
                    elements.extend(['<g transform="scale(.25) translate(.5 .5)" fill-rule="evenodd">', *paths, '</g>'])
                count += len(paths)
                mse = ((orig_rgb[fg_eval] - canvas[fg_eval]) ** 2).mean()
                print(f"    threshold={threshold}: {len(paths)} paths, predicted PSNR={10 * np.log10(65025 / max(mse, 1e-9)):.2f}", flush=True)
            browser.close()
    except Exception as exc:
        print(f"    [WARN] Playwright feedback skipped ({type(exc).__name__}: {exc}); keeping structural SVG.", flush=True)
    return count

# ============================================================================
# ENGINE A: Multi-Scale Continuous-Tone Engine (Photos, Cosplay, Painterly, 3D)
# ============================================================================

def compute_saliency_map(rgb_u8, grad_map):
    """
    100% general perceptual detail-importance field:
    - Multi-scale edge density + local Lab contrast variance + fine texture coherence
    - Naturally boosts faces, eyes, lips, jewelry, chains, hair highlights, ruffles, boots
      while keeping smooth walls and uniform backgrounds low-weight!
    """
    lab = rgb_to_lab_f32(rgb_u8)
    # Local color variance in 19x19 window
    var_sum = np.zeros(lab.shape[:2], dtype=np.float32)
    for c in range(3):
        ch = lab[..., c]
        m1 = cv2.GaussianBlur(ch, (0, 0), 6.0)
        m2 = cv2.GaussianBlur(ch * ch, (0, 0), 6.0)
        var_sum += np.maximum(m2 - m1 * m1, 0.0)
    local_std = np.sqrt(var_sum)

    # Fine structured edge energy (high on eyes, lashes, gold chains, stars, hair strands)
    edge_density = cv2.GaussianBlur(np.minimum(grad_map, 30.0), (0, 0), 7.0)
    # Sharp high-contrast micro-structure (eyes, pupils, chains, metal glints)
    sharp_micro = cv2.GaussianBlur((grad_map > 10.0).astype(np.float32), (0, 0), 9.0)

    # Combine smoothly into importance multiplier in [0.55 .. 6.5]
    raw = 0.55 + 0.14 * local_std + 0.35 * edge_density + 5.5 * sharp_micro
    sal = np.clip(raw, 0.55, 6.5)
    # Boost compact, structured edges near likely faces, including tilted
    # portraits. Never use the detector as a crop or segmentation mask.
    h, w = grad_map.shape
    detector = feature.Cascade(data.lbp_frontal_face_cascade_filename())
    boost = np.ones_like(sal)
    yy, xx = np.ogrid[:h, :w]
    side = min(h, w)
    if side >= 96:
        for angle in (0, -20, 20):
            rot = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            frame = cv2.warpAffine(rgb_u8, rot, (w, h), borderMode=cv2.BORDER_REFLECT)
            boxes = detector.detect_multi_scale(
                frame, scale_factor=1.1, step_ratio=1.1, min_neighbor_number=3,
                min_size=(max(48, side//14),)*2, max_size=(side//2,)*2)
            for box in boxes:
                x, y, size = box['c'], box['r'], box['width']
                crop = frame[y:y+size, x:x+size].astype(np.float32)
                r, g, b = crop.transpose(2, 0, 1)
                warmth = ((r > g+9) & (r > b+3)).mean()
                if warmth < .18:
                    continue
                cx, cy = cv2.invertAffineTransform(rot) @ [x+size/2, y+size/2, 1]
                radius = ((xx-cx)**2+(yy-cy)**2)/size**2
                np.maximum(boost, 1 + 7*np.exp(-1.35*radius), out=boost)
    return sal * boost


def photo_oversegment_and_merge(orig_rgb, fg, grad_map, sal_map,
                                n_slic=4200, target_regions=880, subsplit_rms=6.8):
    """
    1. Edge-adhering SLIC superpixels on gently denoised image (zero jagged contour noise!)
    2. High-variance Lab sub-splitting (splits mixed superpixels on eyes, lashes, lips,
       gold chains, star edges, and hair strands into crisp sub-regions!)
    3. Merge adjacent regions by the increase in RGB plane fitting error.
    """
    t0 = time.time()
    H, W = orig_rgb.shape[:2]
    rgb_u8 = np.clip(orig_rgb, 0, 255).astype(np.uint8)
    # Mild bilateral keeps edges razor-sharp while killing sensor grain
    sm_u8 = cv2.bilateralFilter(rgb_u8, 5, 14, 5)

    # Step 1: SLIC superpixels
    slic_lbl = slic(
        sm_u8, n_segments=n_slic, compactness=11.0, sigma=0.6,
        start_label=1, enforce_connectivity=True,
    ).astype(np.int32)
    if not fg.all():
        slic_lbl[~fg] = 0

    t1 = time.time()

    # Step 2: Sub-split high-variance superpixels (eyes, lips, chains, stars, hair strands!)
    lab_img = rgb_to_lab_f32(rgb_u8)
    n_s = int(slic_lbl.max())
    flat_s = slic_lbl.ravel()
    ys_all, xs_all = np.nonzero(slic_lbl)
    ids_all = slic_lbl[ys_all, xs_all]
    order = np.argsort(ids_all, kind="stable")
    ids_s, ys_s, xs_s = ids_all[order], ys_all[order], xs_all[order]
    bounds = np.searchsorted(ids_s, np.arange(n_s + 2))

    comp = slic_lbl.copy()
    next_id = n_s + 1
    n_splits = 0

    for sid in range(1, n_s + 1):
        a_i, b_i = bounds[sid], bounds[sid + 1]
        cnt = b_i - a_i
        if cnt < 28:
            continue
        ly = ys_s[a_i:b_i]
        lx = xs_s[a_i:b_i]
        px_lab = lab_img[ly, lx]
        mean_l = px_lab.mean(axis=0)
        rms = float(np.sqrt(((px_lab - mean_l) ** 2).mean()))
        # Lower split threshold in high-saliency areas (eyes, face, chains!)
        s_val = float(sal_map[ly, lx].mean())
        eff_thresh = subsplit_rms / math.sqrt(max(s_val / 1.8, 0.7))
        if rms < eff_thresh:
            continue

        k_sub = 3 if (rms > eff_thresh * 1.9 and cnt >= 90) else 2
        # Fast 1D PCA / 2-or-3-means in Lab
        # Initialize centers along principal color axis for deterministic speed!
        centered = px_lab - mean_l
        cov = centered.T @ centered
        _, evecs = np.linalg.eigh(cov)
        pc1 = centered @ evecs[:, -1]
        qs = np.linspace(0.2, 0.8, k_sub)
        pcts = np.percentile(pc1, qs * 100.0)
        c_sub = np.stack([px_lab[np.argmin(np.abs(pc1 - p))] for p in pcts], axis=0)
        for _ in range(6):
            d2 = ((px_lab[:, None, :] - c_sub[None, :, :]) ** 2).sum(axis=2)
            sub_l = d2.argmin(axis=1)
            for j in range(k_sub):
                mj = sub_l == j
                if mj.any():
                    c_sub[j] = px_lab[mj].mean(axis=0)

        # Assign connected components of sub_l inside bbox
        x0, x1 = int(lx.min()), int(lx.max())
        y0, y1 = int(ly.min()), int(ly.max())
        sub_grid = np.full((y1 - y0 + 1, x1 - x0 + 1), -1, dtype=np.int32)
        sub_grid[ly - y0, lx - x0] = sub_l
        first_used = False
        for j in range(k_sub):
            n_cc, cc = cv2.connectedComponents((sub_grid == j).astype(np.uint8), connectivity=4)
            for ci in range(1, n_cc):
                m_ci = cc == ci
                if not first_used:
                    comp[y0:y1 + 1, x0:x1 + 1][m_ci] = sid
                    first_used = True
                else:
                    comp[y0:y1 + 1, x0:x1 + 1][m_ci] = next_id
                    next_id += 1
        n_splits += 1

    # Compact IDs cleanly
    uniq = np.unique(comp)
    uniq = uniq[uniq > 0]
    remap = np.zeros(next_id, dtype=np.int32)
    for nid, oid in enumerate(uniq, start=1):
        remap[oid] = nid
    comp = remap[comp]
    n_init = len(uniq) + 1
    t2 = time.time()

    # Compute initial region stats + saliency + adjacency
    flat = comp.ravel()
    area = np.bincount(flat, minlength=n_init).astype(np.float64)
    orig_flat = orig_rgb.reshape(-1, 3).astype(np.float64)
    rgb_sum = np.stack([np.bincount(flat, weights=orig_flat[:, j], minlength=n_init) for j in range(3)], axis=1)
    mean_rgb = rgb_sum / np.maximum(area, 1.0)[:, None]
    mean_lab = rgb_list_to_lab(mean_rgb)
    sal_sum = np.bincount(flat, weights=sal_map.ravel().astype(np.float64), minlength=n_init)
    mean_sal = sal_sum / np.maximum(area, 1.0)

    # M is symmetric and M00 is the area: six moments, nine RGB
    # cross-moments and one squared norm. All sums use double precision.
    x = (np.arange(W) + .5) * (2 / W) - 1
    y = (np.arange(H) + .5) * (2 / H) - 1
    x, y = np.tile(x, H), np.repeat(y, W)
    def sums(values):
        return np.bincount(flat, weights=values, minlength=n_init)
    stats = np.column_stack([
        area, sums(x), sums(y), sums(x*x), sums(x*y), sums(y*y),
        rgb_sum, *[sums(t*c) for t in (x, y) for c in orig_flat.T],
        sums(np.einsum("ij,ij->i", orig_flat, orig_flat))
    ])
    del x, y

    def plane_sse(row):
        # Eliminate the intercept (Schur complement) from the ridge
        # system. Scalar arithmetic avoids a LAPACK call per heap edge.
        n, x, y, xx, xy, yy, r, g, b, xr, xg, xb, yr, yg, yb, e = row.tolist()
        ridge = 1e-10
        inv = 1 / (n + ridge)
        a, d, c = xx + ridge - x*x*inv, yy + ridge - y*y*inv, xy - x*y*inv
        xr, xg, xb = xr-x*r*inv, xg-x*g*inv, xb-x*b*inv
        yr, yg, yb = yr-y*r*inv, yg-y*g*inv, yb-y*b*inv
        # Pivot before eliminating the second coordinate. Directly using
        # the determinant loses precision on thin or two-pixel components.
        if d > a:
            a, d = d, a
            xr, xg, xb, yr, yg, yb = yr, yg, yb, xr, xg, xb
        pivot = c / max(a, ridge)
        yr, yg, yb = yr-pivot*xr, yg-pivot*xg, yb-pivot*xb
        explained = ((xr*xr+xg*xg+xb*xb) / max(a, ridge)
                     + (yr*yr+yg*yg+yb*yb) / max(d-c*pivot, ridge))
        return max(0., e - (r*r+g*g+b*b)*inv - explained)

    errors = np.array([plane_sse(row) for row in stats])
    generation = [0]*n_init
    adj_len = defaultdict(dict)
    adj_grad = defaultdict(dict)

    a1, b1 = comp[:, :-1], comp[:, 1:]
    sel1 = (a1 > 0) & (b1 > 0) & (a1 != b1)
    g1 = 0.5 * (grad_map[:, :-1][sel1] + grad_map[:, 1:][sel1])
    u1 = np.minimum(a1[sel1], b1[sel1]).astype(np.int64)
    v1 = np.maximum(a1[sel1], b1[sel1]).astype(np.int64)

    a2, b2 = comp[:-1, :], comp[1:, :]
    sel2 = (a2 > 0) & (b2 > 0) & (a2 != b2)
    g2 = 0.5 * (grad_map[:-1, :][sel2] + grad_map[1:, :][sel2])
    u2 = np.minimum(a2[sel2], b2[sel2]).astype(np.int64)
    v2 = np.maximum(a2[sel2], b2[sel2]).astype(np.int64)

    u_all = np.concatenate([u1, u2])
    v_all = np.concatenate([v1, v2])
    g_all = np.concatenate([g1, g2])
    keys = u_all * n_init + v_all

    ord_k = np.argsort(keys)
    keys_s = keys[ord_k]
    g_s = g_all[ord_k]
    uniq_k, start_idx, counts = np.unique(keys_s, return_index=True, return_counts=True)
    grad_sums = np.add.reduceat(g_s, start_idx)

    for k, cnt, gs in zip(uniq_k.tolist(), counts.tolist(), grad_sums.tolist()):
        uu = k // n_init
        vv = k % n_init
        adj_len[uu][vv] = cnt
        adj_len[vv][uu] = cnt
        adj_grad[uu][vv] = gs
        adj_grad[vv][uu] = gs

    # Step 3: affine-error region adjacency graph
    alive = np.ones(n_init, dtype=bool)
    alive[0] = False
    parent = np.arange(n_init, dtype=np.int32)
    cur_area = area.copy()
    cur_rgb = mean_rgb.copy()
    cur_lab = mean_lab.copy()
    cur_sal = mean_sal.copy()

    def merge_pair(u, v):
        stats[u] += stats[v]
        errors[u] = plane_sse(stats[u])
        generation[u] += 1
        tot = cur_area[u] + cur_area[v]
        r = (cur_rgb[u, 0] * cur_area[u] + cur_rgb[v, 0] * cur_area[v]) / tot
        g = (cur_rgb[u, 1] * cur_area[u] + cur_rgb[v, 1] * cur_area[v]) / tot
        b = (cur_rgb[u, 2] * cur_area[u] + cur_rgb[v, 2] * cur_area[v]) / tot
        cur_rgb[u, 0], cur_rgb[u, 1], cur_rgb[u, 2] = r, g, b
        cur_sal[u] = (cur_sal[u] * cur_area[u] + cur_sal[v] * cur_area[v]) / tot
        cur_area[u] = tot
        lv, av, bv = rgb1_to_lab_fast(r, g, b)
        cur_lab[u, 0], cur_lab[u, 1], cur_lab[u, 2] = lv, av, bv
        parent[v] = u
        alive[v] = False
        for w_nb, bl in list(adj_len[v].items()):
            if w_nb == u or not alive[w_nb]:
                continue
            bg = adj_grad[v][w_nb]
            adj_len[u][w_nb] = adj_len[u].get(w_nb, 0) + bl
            adj_len[w_nb][u] = adj_len[u][w_nb]
            adj_grad[u][w_nb] = adj_grad[u].get(w_nb, 0.0) + bg
            adj_grad[w_nb][u] = adj_grad[u][w_nb]
            adj_len[w_nb].pop(v, None)
            adj_grad[w_nb].pop(v, None)
        adj_len[u].pop(v, None)
        adj_grad[u].pop(v, None)
        adj_len[v].clear()
        adj_grad[v].clear()

    # Absorb tiny <5px noise dust
    tiny_ids = [i for i in range(1, n_init) if cur_area[i] < 5]
    tiny_ids.sort(key=lambda i: cur_area[i])
    for v in tiny_ids:
        if not alive[v] or not adj_len[v]:
            continue
        best_u, best_s = None, 1e18
        lv, av, bv = cur_lab[v, 0], cur_lab[v, 1], cur_lab[v, 2]
        for u_nb, bl in adj_len[v].items():
            if not alive[u_nb]:
                continue
            de = math.sqrt((lv - cur_lab[u_nb, 0]) ** 2 + (av - cur_lab[u_nb, 1]) ** 2 + (bv - cur_lab[u_nb, 2]) ** 2)
            s = (de + 1.0) / math.sqrt(bl + 0.5)
            if s < best_s:
                best_s = s
                best_u = u_nb
        if best_u is not None:
            merge_pair(best_u, v)

    def pair_cost(u, v):
        bl = adj_len[u][v]
        mean_g = adj_grad[u][v] / max(bl, 1)
        delta = max(0., plane_sse(stats[u]+stats[v]) - errors[u] - errors[v])
        edge_factor = .62 + min(3., (mean_g/8)**1.3)
        sal_factor = max(cur_sal[u], cur_sal[v]) ** .48
        return delta * edge_factor * sal_factor / (bl + 3)**.28

    heap = []
    ctr = itertools.count()
    n_alive = int(alive.sum())
    def enqueue(u, v):
        heapq.heappush(heap, (pair_cost(u, v), next(ctr), u, v, generation[u], generation[v]))

    for u in range(1, n_init):
        for v in adj_len[u]:
            if u < v:
                enqueue(u, v)

    while heap:
        _, _, u, v, gu, gv = heapq.heappop(heap)
        if not (alive[u] and alive[v]) or gu != generation[u] or gv != generation[v]:
            continue
        if n_alive <= target_regions:
            # Below target_regions, keep collapsing ONLY near-exact affine planes (e.g. pure gradients/flat walls)
            delta = max(0.0, plane_sse(stats[u] + stats[v]) - errors[u] - errors[v])
            if delta > 1.2 * (cur_area[u] + cur_area[v]):
                break
        if cur_area[u] < cur_area[v]:
            u, v = v, u
        merge_pair(u, v)
        n_alive -= 1
        for w_nb in adj_len[u]:
            if alive[w_nb]:
                a_id, b_id = (u, w_nb) if u < w_nb else (w_nb, u)
                enqueue(a_id, b_id)

    root = np.arange(n_init, dtype=np.int32)
    for i in range(1, n_init):
        j = i
        while parent[j] != j:
            j = parent[j]
        root[i] = j

    lmap = root[comp]
    uniq_ids = np.unique(lmap)
    uniq_ids = uniq_ids[uniq_ids > 0]
    remap2 = np.zeros(n_init, dtype=np.int32)
    for nid, oid in enumerate(uniq_ids, start=1):
        remap2[oid] = nid
    lmap = remap2[lmap]

    n_reg = len(uniq_ids)
    flat = lmap.ravel()
    r_area = np.bincount(flat, minlength=n_reg + 1).astype(np.float64)
    r_rgb = np.stack(
        [np.bincount(flat, weights=orig_flat[:, j], minlength=n_reg + 1) for j in range(3)], axis=1
    ) / np.maximum(r_area, 1.0)[:, None]
    t3 = time.time()
    print(f"    (photo seg: slic={t1-t0:.1f}s, subsplit={t2-t1:.1f}s [{n_splits} splits -> {n_init-1}], rag={t3-t2:.1f}s -> {n_reg})", flush=True)
    return lmap, n_reg, r_area, r_rgb


def smooth_photo_chains(chains, orig_rgb, region_colors, has_transparency, alpha_1x, grad_map):
    """Smooth planar crack chains for continuous-tone photos (zero stair-stepping, crisp edges)."""
    offs = np.array([-0.8, -0.4, 0.0, 0.4, 0.8], dtype=np.float64)
    for ch in chains:
        pts0 = ch["pts"]
        n = len(pts0)
        if n <= 2:
            ch["spts"] = pts0.copy()
            continue
        closed = ch["closed"]
        lo, hi = ch["lo"], ch["hi"]

        # Keep image-border chains razor-straight along canvas edges!
        H, W = orig_rgb.shape[:2]
        if (not has_transparency) and lo == 0:
            ch["spts"] = pts0.copy()
            continue

        gradients = _bilinear_sample(grad_map, pts0[:, 0]-.5, pts0[:, 1]-.5)
        mean_grad = gradients.mean()
        if lo and mean_grad < 4.5 and n >= 8:
            ch["soft"] = True
            pts = _taubin_pass(pts0, pts0, closed, 14, .48, -.16, 2.2)
            if n > 25:
                # Fair long smooth runs over a superpixel radius, protecting
                # junctions and locally strong edges on a mixed contour.
                sigma = min(n/9, 12)
                soft = cv2.GaussianBlur(pts, (1,0), sigma)
                t = np.linspace(0,1,n)[:,None]
                if closed:
                    soft[-1] = soft[0] = .5*(soft[0]+soft[-1])
                else:
                    soft += (1-t)*(pts[0]-soft[0])+t*(pts[-1]-soft[-1])
                strength = cv2.GaussianBlur(gradients[:,None], (1,0), 2)
                blend = np.clip((5-strength)/3,0,1)
                pts += blend*(soft-pts)
                if closed:
                    pts[-1] = pts[0]
            ch["spts"] = pts
            continue
        n_sm = 3 if n < 18 else 7
        pts = _taubin_pass(pts0, pts0, closed, n_iter=n_sm, lam=0.44, mu=-0.46, max_disp=0.65)

        if lo == 0 and has_transparency:
            p = pts[:-1] if closed else pts[1:-1]
            tang = (np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)) if closed else (pts[2:] - pts[:-2])
            tlen = np.hypot(tang[:, 0], tang[:, 1])
            nx = np.where(tlen > 1e-6, -tang[:, 1] / np.maximum(tlen, 1e-6), 0.0)
            ny = np.where(tlen > 1e-6, tang[:, 0] / np.maximum(tlen, 1e-6), 0.0)
            px, py = p[:, 0] - 0.5, p[:, 1] - 0.5
            vals = np.stack([_bilinear_sample(alpha_1x, px + s * nx, py + s * ny) for s in offs], axis=1)
            v = vals - 127.5
            shift = np.zeros(len(p), dtype=np.float64)
            for k in range(len(offs) - 1):
                s0, s1 = offs[k], offs[k + 1]
                v0, v1 = v[:, k], v[:, k + 1]
                cross = (v0 <= 0.0) & (v1 >= 0.0) & ((v1 - v0) > 10.0)
                cand = s0 + (-v0 / np.maximum(v1 - v0, 1e-6)) * (s1 - s0)
                better = cross & ((shift == 0.0) | (np.abs(cand) < np.abs(shift)))
                shift = np.where(better, cand, shift)
            p_new = p + np.clip(shift, -0.55, 0.55)[:, None] * np.stack([nx, ny], axis=1)
            if closed:
                pts = np.vstack([p_new, p_new[0:1]])
            else:
                pts[1:-1] = p_new
        elif lo > 0 and hi > 0 and n >= 8:
            # Subpixel 50%-crossing alignment ONLY on strong crisp edges (dRGB > 34)
            c_lo, c_hi = region_colors[lo], region_colors[hi]
            d_vec = c_hi - c_lo
            d2 = float((d_vec * d_vec).sum())
            if d2 > 34.0 ** 2:
                p = pts[:-1] if closed else pts[1:-1]
                tang = (np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)) if closed else (pts[2:] - pts[:-2])
                tlen = np.hypot(tang[:, 0], tang[:, 1])
                nx = np.where(tlen > 1e-6, -tang[:, 1] / np.maximum(tlen, 1e-6), 0.0)
                ny = np.where(tlen > 1e-6, tang[:, 0] / np.maximum(tlen, 1e-6), 0.0)
                px, py = p[:, 0] - 0.5, p[:, 1] - 0.5
                t_vals = np.stack([
                    ((_bilinear_sample(orig_rgb, px + s * nx, py + s * ny) - c_lo[None, :]) * d_vec[None, :]).sum(axis=1) / d2
                    for s in offs
                ], axis=1)
                v = t_vals - 0.5
                shift = np.zeros(len(p), dtype=np.float64)
                for k in range(len(offs) - 1):
                    s0, s1 = offs[k], offs[k + 1]
                    v0, v1 = v[:, k], v[:, k + 1]
                    cross = (v0 <= 0.0) & (v1 >= 0.0) & ((v1 - v0) > 0.12)
                    cand = s0 + (-v0 / np.maximum(v1 - v0, 1e-6)) * (s1 - s0)
                    better = cross & ((shift == 0.0) | (np.abs(cand) < np.abs(shift)))
                    shift = np.where(better, cand, shift)
                p_new = p + np.clip(shift, -0.50, 0.50)[:, None] * np.stack([nx, ny], axis=1)
                p0_sub = pts0[:-1] if closed else pts0[1:-1]
                delta = p_new - p0_sub
                dlen = np.linalg.norm(delta, axis=1, keepdims=True)
                p_new = np.where(dlen > 0.72, p0_sub + delta * (0.72 / np.maximum(dlen, 1e-6)), p_new)
                if closed:
                    pts = np.vstack([p_new, p_new[0:1]])
                else:
                    pts[1:-1] = p_new
                pts = _taubin_pass(pts, pts, closed, n_iter=3, lam=0.38, mu=-0.40, max_disp=0.28)

        ch["spts"] = pts


def vectorize_photo_mode(
    src_path, out_svg, has_transparency,
    n_slic=5200, target_regions=880,
):
    t0 = time.time()
    rgba0 = np.array(Image.open(src_path).convert("RGBA")).astype(np.float32)
    H, W = rgba0.shape[:2]
    alpha = rgba0[..., 3]
    fg = (alpha >= 127.5) if has_transparency else np.ones((H, W), dtype=bool)
    if not fg.any():
        os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
        with open(out_svg, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"/>')
        return out_svg
    orig_rgb = rgba0[..., :3].copy()
    if has_transparency:
        opaque = alpha >= 220
        if not opaque.any():
            opaque = fg
        _, nn_idx = cv2.distanceTransformWithLabels(
            (~opaque).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        opaque_coords = np.flatnonzero(opaque.ravel())
        flat_rgb = orig_rgb.reshape(-1, 3)
        nn_flat = np.clip(nn_idx.ravel() - 1, 0, len(opaque_coords) - 1)
        orig_rgb = np.where(opaque[..., None], orig_rgb, flat_rgb[opaque_coords[nn_flat]].reshape(H, W, 3))

    rgb_u8 = np.clip(orig_rgb, 0, 255).astype(np.uint8)
    grad_map = compute_lab_gradient(rgb_u8)
    sal_map = compute_saliency_map(rgb_u8, grad_map)
    t1 = time.time()
    print(f"[P1] Loaded {W}x{H} & computed saliency map in {t1-t0:.2f}s", flush=True)

    # Stage P1: Edge-adhering SLIC + High-Variance Sub-Split + Saliency-Weighted RAG
    lmap, n_reg, area, mean_rgb = photo_oversegment_and_merge(
        orig_rgb, fg, grad_map, sal_map, n_slic=n_slic, target_regions=target_regions,
    )
    t2 = time.time()

    # Stage P2: Planar Smooth Bezier Mesh + Optimal 2D Gradient on EVERY Region
    chains, stride = extract_planar_graph(lmap)
    smooth_photo_chains(chains, orig_rgb, mean_rgb, has_transparency, alpha, grad_map)

    region_chains = defaultdict(list)
    outer_chains = []
    neighbors = defaultdict(set)
    for ch in chains:
        lo, hi = ch["lo"], ch["hi"]
        neighbors[lo].add(hi)
        neighbors[hi].add(lo)
        spts = ch["spts"]
        closed = ch["closed"]
        min_a = min(area[lo] if lo > 0 else 1e12, area[hi] if hi > 0 else 1e12)
        tol = .96 if ch.get("soft") else (.52 if min_a < 250 else .68)
        segs_fwd, spt_fwd = fit_chain_segments(spts, closed=closed, tol=tol, corner_angle=48.0, corner_win=6)
        if not segs_fwd:
            continue
        segs_rev, spt_rev = reverse_segments(segs_fwd, spt_fwd)
        d_start = spts[1] - spts[0]
        d_end = spts[-1] - spts[-2]
        ang_s_fwd = math.atan2(d_start[1], d_start[0])
        ang_e_fwd = math.atan2(d_end[1], d_end[0])
        ang_s_rev = math.atan2(-d_end[1], -d_end[0])
        ang_e_rev = math.atan2(-d_start[1], -d_start[0])

        if hi > 0:
            region_chains[hi].append((ch["v_start"], ch["v_end"], spt_fwd, segs_fwd, ang_s_fwd, ang_e_fwd, closed, lo))
        if lo > 0:
            region_chains[lo].append((ch["v_end"], ch["v_start"], spt_rev, segs_rev, ang_s_rev, ang_e_rev, closed, hi))
        if lo == 0 and has_transparency:
            outer_chains.append((ch["v_start"], ch["v_end"], spt_fwd, segs_fwd, ang_s_fwd, ang_e_fwd, closed, hi))

    t3 = time.time()
    print(f"[P2] Planar mesh: {len(chains)} chains smoothed & fitted in {t3-t2:.2f}s", flush=True)

    # Precompute bboxes
    ys_nz, xs_nz = np.nonzero(lmap)
    ids_nz = lmap[ys_nz, xs_nz]
    ord_nz = np.argsort(ids_nz, kind="stable")
    ids_s, ys_s, xs_s = ids_nz[ord_nz], ys_nz[ord_nz], xs_nz[ord_nz]
    bounds = np.searchsorted(ids_s, np.arange(n_reg + 2))

    # Enclosed children check (parent flows seamlessly underneath!)
    enclosed_in = {}
    children_of = defaultdict(list)
    for rid in range(1, n_reg + 1):
        nbs = neighbors[rid]
        if len(nbs) == 1:
            p = next(iter(nbs))
            if p > 0 and area[p] > area[rid]:
                enclosed_in[rid] = p
                children_of[p].append(rid)

    def nesting_depth(r):
        d, cur, seen = 0, r, set()
        while cur in enclosed_in and cur not in seen:
            seen.add(cur)
            cur = enclosed_in[cur]
            d += 1
        return d

    draw_rids = sorted(range(1, n_reg + 1), key=lambda r: (nesting_depth(r), -area[r]))
    z_rank = {r: idx for idx, r in enumerate(draw_rids)}

    defs = []
    sil_d = ""
    if has_transparency and outer_chains:
        sil_cycles = stitch_region_cycles(0, outer_chains)
        sil_d = segments_to_svg_d(sil_cycles, dec=1)
        if sil_d:
            defs.append(f'<clipPath id="sil"><path d="{sil_d}" clip-rule="evenodd"/></clipPath>')

    # Global background fill (exact median color) prevents any subpixel canvas edge bleed
    bg_hex = hex_color(np.median(orig_rgb[fg], axis=0))
    elements = [] if has_transparency else [f'<rect width="{W}" height="{H}" fill="{bg_hex}" transform="scale(4)"/>']

    # Diagnostic prediction before the browser feedback pass.
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    n_grads = 0
    n_soft_macro = 0
    n_soft_fine = 0

    for rid in draw_rids:
        inc = region_chains.get(rid)
        s_i, e_i = bounds[rid], bounds[rid + 1]
        if not inc or e_i <= s_i:
            continue

        filtered_inc = [
            item for item in inc
            if not (item[6] and item[7] > 0 and enclosed_in.get(item[7]) == rid and z_rank[item[7]] > z_rank[rid])
        ]
        cycles = stitch_region_cycles(rid, filtered_inc)
        # Quarter-pixel integer deltas keep the shared boundaries compact.
        d_str = segments_to_svg_d(cycles, dec=0, units=4)
        if not d_str:
            continue

        x0, x1 = int(xs_s[s_i:e_i].min()), int(xs_s[s_i:e_i].max())
        y0, y1 = int(ys_s[s_i:e_i].min()), int(ys_s[s_i:e_i].max())
        sub_lmap = lmap[y0:y1 + 1, x0:x1 + 1]
        mask_local = (sub_lmap == rid).astype(np.uint8)

        # Compare solid, linear and radial fills in the shared mesh.
        before_d = len(defs)
        fill_str, pred_vals, _ = fit_region_fill(
            mask_local, orig_rgb, x0, y0, .25, defs,
            grad_min_area=160, grad_min_rms=2.1, erode_iter=0,
            lin_ratio=0.94, col_span_min=4.0, use_median_base=False,
        )
        if len(defs) > before_d:
            n_grads += 1

        # Stage P3 (Pass A): Dual-Scale 3D Soft-Shading & Specular <radialGradient> Overlays
        overlays = []
        if area[rid] >= 400:
            filled_host = mask_local.copy()
            for ch_id in children_of.get(rid, []):
                if z_rank.get(ch_id, -1) > z_rank[rid]:
                    filled_host[sub_lmap == ch_id] = 1
            # Scale 1: Macro 3D illumination / body shading (sigma = 16px)
            ov1, pred_vals = fit_soft_airbrush_overlays(
                mask_local, filled_host, orig_rgb, grad_map, pred_vals,
                x0, y0, .25, defs,
                max_blobs=4, max_attempts=12, min_blob_rgb=8.5,
                sigma_smooth=16.0, min_valid_px=120, min_sm_ratio=0.42,
                grad_cut=11.0, mse_improve_req=0.76, reject_dark_smudge=False,
                return_updated_pred=True,
            )
            n_soft_macro += len(ov1)
            overlays.extend(ov1)
            # Scale 2: Fine specular sheen & soft blush (sigma = 5px)
            ov2, pred_vals = fit_soft_airbrush_overlays(
                mask_local, filled_host, orig_rgb, grad_map, pred_vals,
                x0, y0, .25, defs,
                max_blobs=4, max_attempts=12, min_blob_rgb=10.5,
                sigma_smooth=5.0, min_valid_px=45, min_sm_ratio=0.46,
                grad_cut=12.0, mse_improve_req=0.72, reject_dark_smudge=False,
                return_updated_pred=True,
            )
            n_soft_fine += len(ov2)
            overlays.extend(ov2)

        # Accumulate the unantialiased estimate for the structural pass.
        ly, lx = np.nonzero(mask_local)
        canvas[y0 + ly, x0 + lx] = pred_vals.astype(np.float32)

        fr_attr = ' fill-rule="evenodd"' if len(cycles) > 1 else ""
        # A shared .7 px matching stroke limits antialiasing gaps.
        st_attr = f' stroke="{fill_str}"' if rid not in enclosed_in else ""

        if overlays:
            pid = f"p{rid}"
            cid = f"c{rid}"
            defs.append(f'<clipPath id="{cid}"><use href="#{pid}"/></clipPath>')
            elements.append(f'<path id="{pid}" d="{d_str}" fill="{fill_str}"{st_attr}{fr_attr}/>')
            elements.append(f'<g clip-path="url(#{cid})">{"".join(overlays)}</g>')
        else:
            elements.append(f'<path d="{d_str}" fill="{fill_str}"{st_attr}{fr_attr}/>')

    elements.insert(0, '<g transform="scale(.25)" stroke-width="2.8" stroke-linejoin="round">')
    elements.append('</g>')
    mse_base = float(((orig_rgb[fg] - canvas[fg]) ** 2).mean())
    psnr_base = 10.0 * math.log10(255.0 ** 2 / max(mse_base, 1e-9))
    t4 = time.time()
    print(f"[P3] Structural gradients ({n_grads}) + dual-scale soft shading ({n_soft_macro}+{n_soft_fine}) done in {t4-t3:.2f}s (canvas PSNR={psnr_base:.2f} dB)", flush=True)

    details = refine_svg(orig_rgb, fg, sal_map, defs, elements, sil_d)
    t5 = time.time()
    print(f"[P4] {details} residual shapes in {t5-t4:.2f}s", flush=True)

    # Assemble compact pure SVG
    body = "".join(elements)
    if sil_d:
        body = f'<g clip-path="url(#sil)">{body}</g>'
    defs_s = f"<defs>{''.join(defs)}</defs>" if defs else ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'width="{W}" height="{H}">{defs_s}{body}</svg>'
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg)

    print(
        f"[P5] Built {out_svg}: {os.path.getsize(out_svg)/1024:.1f} KB, "
        f"elements={len(elements)}, grads={n_grads}, soft={n_soft_macro+n_soft_fine}, "
        f"details={details} (total {time.time()-t0:.2f}s)",
        flush=True,
    )
    return out_svg


# ============================================================================
# ENGINE B: Precision Cel-Lineart Engine (Upgraded with Residual Recovery!)
# ============================================================================

def collinear_aa_unmix(rgb_f32, fg, n_iter=2, step=2, min_contrast=36.0, max_perp=15.0):
    img = rgb_f32.copy()
    H, W = img.shape[:2]
    dirs = [(0, step), (step, 0), (step, step), (step, -step)]
    pad = step
    for _ in range(n_iter):
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        fg_pad = np.pad(fg, ((pad, pad), (pad, pad)), mode="constant", constant_values=False)
        best_score = np.zeros((H, W), dtype=np.float32)
        best_snap = img.copy()
        for dy, dx in dirs:
            P = padded[pad - dy:pad - dy + H, pad - dx:pad - dx + W]
            Q = padded[pad + dy:pad + dy + H, pad + dx:pad + dx + W]
            valid = fg & fg_pad[pad - dy:pad - dy + H, pad - dx:pad - dx + W] & fg_pad[pad + dy:pad + dy + H, pad + dx:pad + dx + W]
            D = Q - P
            len2 = (D * D).sum(axis=-1)
            dist = np.sqrt(np.maximum(len2, 1e-6))
            t = ((img - P) * D).sum(axis=-1) / np.maximum(len2, 1e-6)
            perp = np.linalg.norm(img - (P + t[..., None] * D), axis=-1)
            is_aa = valid & (dist >= min_contrast) & (t > 0.06) & (t < 0.94) & (perp <= max_perp)
            score = np.where(is_aa, dist, 0.0)
            better = score > best_score
            if better.any():
                snap = np.where((t < 0.5)[..., None], P, Q)
                best_snap = np.where(better[..., None], snap, best_snap)
                best_score = np.where(better, score, best_score)
        img = best_snap
    return img


def vectorize_cel_mode(
    src_path, out_svg, has_transparency,
    scale=2.0, K=48, target_regions=395, min_region_px=24,
    edge_power=1.65, tol_outer=0.38, tol_interior=0.50, tol_small=0.34,
):
    t0 = time.time()
    rgba0 = np.array(Image.open(src_path).convert("RGBA")).astype(np.float32)
    h0, w0 = rgba0.shape[:2]
    W, H = int(round(w0 * scale)), int(round(h0 * scale))
    a0 = rgba0[..., 3:4] / 255.0

    premul = cv2.resize(rgba0[..., :3] * a0, (W, H), interpolation=cv2.INTER_LANCZOS4)
    alpha = np.clip(cv2.resize(rgba0[..., 3], (W, H), interpolation=cv2.INTER_LANCZOS4), 0, 255)
    a01 = (alpha / 255.0)[..., None]
    rgb_un = np.clip(premul / np.maximum(a01, 1e-4), 0, 255)

    fg = (alpha >= 127.5) if has_transparency else np.ones((H, W), dtype=bool)
    if not fg.any():
        os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
        with open(out_svg, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w0} {h0}" width="{w0}" height="{h0}"/>')
        print(f"[C4] Built empty SVG {out_svg} (0 foreground px)", flush=True)
        return out_svg

    opaque = alpha >= 225
    if not opaque.any():
        opaque = fg
    _, nn_idx = cv2.distanceTransformWithLabels(
        (~opaque).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    opaque_coords = np.flatnonzero(opaque.ravel())
    flat_un = rgb_un.reshape(-1, 3)
    nn_flat = np.clip(nn_idx.ravel() - 1, 0, len(opaque_coords) - 1)
    orig_rgb = np.where(opaque[..., None], rgb_un, flat_un[opaque_coords[nn_flat]].reshape(H, W, 3)).astype(np.float32)
    t1 = time.time()
    print(f"[C1] Preprocessed {W}x{H} in {t1-t0:.2f}s", flush=True)

    # Stage C2: AA Unmix + Weighted Lab K-Means++ + Boundary-Gradient RAG
    sm = cv2.bilateralFilter(orig_rgb.astype(np.uint8), 5, 15, 5).astype(np.float32)
    seg_rgb = collinear_aa_unmix(sm, fg, n_iter=2, step=2, min_contrast=36.0, max_perp=15.0)
    seg_rgb = collinear_aa_unmix(seg_rgb, fg, n_iter=1, step=1, min_contrast=36.0, max_perp=15.0)
    seg_u8 = np.clip(seg_rgb, 0, 255).astype(np.uint8)
    grad_map = compute_lab_gradient(sm.astype(np.uint8))

    lab_seg = rgb_to_lab_f32(seg_u8)
    pts_lab = lab_seg[fg]
    L, a_ch, b_ch = pts_lab[:, 0], pts_lab[:, 1], pts_lab[:, 2]
    chroma = np.hypot(a_ch, b_ch)
    w = (
        1.0 + 3.0 * (L < 38) + 6.5 * ((a_ch > 14) & (L < 85))
        + 6.0 * ((b_ch > 18) & (L > 65)) + 2.5 * (chroma > 16)
        + 2.2 * ((L >= 38) & (L < 85)) + 1.6 * (L > 96.5)
    )
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pts_lab), size=min(55000, len(pts_lab)), replace=False, p=w / w.sum())
    X = pts_lab[idx].astype(np.float32).copy()
    X[:, 0] *= 1.15
    centers = fast_kmeans_pp(X, K, n_iter=30, seed=42)
    K_eff = len(centers)
    centers[:, 0] /= 1.15

    pts_w = pts_lab.copy()
    pts_w[:, 0] *= 1.15
    labels_fg = np.empty(len(pts_lab), dtype=np.int32)
    for it in range(2):
        cw = centers.copy()
        cw[:, 0] *= 1.15
        C2 = np.sum(cw * cw, axis=1)[None, :]
        for i in range(0, len(pts_lab), 400000):
            labels_fg[i:i + 400000] = np.argmin(C2 - 2.0 * (pts_w[i:i + 400000] @ cw.T), axis=1)
        if it == 0 and K_eff > 1:
            counts = np.bincount(labels_fg, minlength=K_eff).astype(np.float32)
            for j in range(3):
                s = np.bincount(labels_fg, weights=pts_lab[:, j], minlength=K_eff)
                valid = counts > 20
                centers[valid, j] = s[valid] / counts[valid]

    qmap = np.full((H, W), -1, dtype=np.int32)
    qmap[fg] = labels_fg

    for _ in range(2):
        up = np.pad(qmap[:-1, :], ((1, 0), (0, 0)), constant_values=-1)
        dn = np.pad(qmap[1:, :], ((0, 1), (0, 0)), constant_values=-1)
        lf = np.pad(qmap[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
        rt = np.pad(qmap[:, 1:], ((0, 0), (0, 1)), constant_values=-1)
        same = (up == qmap).astype(np.int32) + (dn == qmap).astype(np.int32) + (lf == qmap).astype(np.int32) + (rt == qmap).astype(np.int32)
        iso = fg & (same == 0)
        if not iso.any():
            break
        m_ud = (up >= 0) & ((up == dn) | (up == lf) | (up == rt))
        m_dl = (dn >= 0) & ((dn == lf) | (dn == rt))
        m_lr = (lf >= 0) & (lf == rt)
        cand = np.where(m_ud, up, np.where(m_dl, dn, np.where(m_lr, lf, np.where(up >= 0, up, np.where(lf >= 0, lf, np.where(dn >= 0, dn, rt))))))
        qmap = np.where(iso & (cand >= 0), cand, qmap)

    comp = np.zeros((H, W), dtype=np.int32)
    offset = 1
    for c in range(K_eff):
        n_cc, cc = cv2.connectedComponents((qmap == c).astype(np.uint8), connectivity=4)
        if n_cc <= 1:
            continue
        m = cc > 0
        comp[m] = cc[m] + offset - 1
        offset += n_cc - 1
    n_init = int(comp.max()) + 1

    flat = comp.ravel()
    area = np.bincount(flat, minlength=n_init).astype(np.float64)
    orig_flat = orig_rgb.reshape(-1, 3).astype(np.float64)
    rgb_sum = np.stack([np.bincount(flat, weights=orig_flat[:, j], minlength=n_init) for j in range(3)], axis=1)
    mean_rgb = rgb_sum / np.maximum(area, 1.0)[:, None]
    mean_lab = rgb_list_to_lab(mean_rgb)
    is_dark = mean_lab[:, 0] < 36.0

    adj_len = defaultdict(dict)
    adj_grad = defaultdict(dict)
    a1, b1 = comp[:, :-1], comp[:, 1:]
    sel1 = (a1 > 0) & (b1 > 0) & (a1 != b1)
    g1 = 0.5 * (grad_map[:, :-1][sel1] + grad_map[:, 1:][sel1])
    u1, v1 = np.minimum(a1[sel1], b1[sel1]).astype(np.int64), np.maximum(a1[sel1], b1[sel1]).astype(np.int64)
    a2, b2 = comp[:-1, :], comp[1:, :]
    sel2 = (a2 > 0) & (b2 > 0) & (a2 != b2)
    g2 = 0.5 * (grad_map[:-1, :][sel2] + grad_map[1:, :][sel2])
    u2, v2 = np.minimum(a2[sel2], b2[sel2]).astype(np.int64), np.maximum(a2[sel2], b2[sel2]).astype(np.int64)
    keys = np.concatenate([u1, u2]) * n_init + np.concatenate([v1, v2])
    g_all = np.concatenate([g1, g2])
    ord_k = np.argsort(keys)
    uniq_k, start_idx, counts = np.unique(keys[ord_k], return_index=True, return_counts=True)
    grad_sums = np.add.reduceat(g_all[ord_k], start_idx)
    for k, cnt, gs in zip(uniq_k.tolist(), counts.tolist(), grad_sums.tolist()):
        uu, vv = k // n_init, k % n_init
        adj_len[uu][vv] = adj_len[vv][uu] = cnt
        adj_grad[uu][vv] = adj_grad[vv][uu] = gs

    alive = np.ones(n_init, dtype=bool)
    alive[0] = False
    parent = np.arange(n_init, dtype=np.int32)
    cur_area, cur_rgb, cur_lab, cur_dark = area.copy(), mean_rgb.copy(), mean_lab.copy(), is_dark.copy()

    def merge_pair(u, v):
        tot = cur_area[u] + cur_area[v]
        r = (cur_rgb[u, 0] * cur_area[u] + cur_rgb[v, 0] * cur_area[v]) / tot
        g = (cur_rgb[u, 1] * cur_area[u] + cur_rgb[v, 1] * cur_area[v]) / tot
        b = (cur_rgb[u, 2] * cur_area[u] + cur_rgb[v, 2] * cur_area[v]) / tot
        cur_rgb[u, 0], cur_rgb[u, 1], cur_rgb[u, 2] = r, g, b
        cur_area[u] = tot
        lv, av, bv = rgb1_to_lab_fast(r, g, b)
        cur_lab[u, 0], cur_lab[u, 1], cur_lab[u, 2] = lv, av, bv
        cur_dark[u] = lv < 36.0
        parent[v] = u
        alive[v] = False
        for w_nb, bl in list(adj_len[v].items()):
            if w_nb == u or not alive[w_nb]:
                continue
            bg = adj_grad[v][w_nb]
            adj_len[u][w_nb] = adj_len[w_nb][u] = adj_len[u].get(w_nb, 0) + bl
            adj_grad[u][w_nb] = adj_grad[w_nb][u] = adj_grad[u].get(w_nb, 0.0) + bg
            adj_len[w_nb].pop(v, None)
            adj_grad[w_nb].pop(v, None)
        adj_len[u].pop(v, None)
        adj_grad[u].pop(v, None)
        adj_len[v].clear()
        adj_grad[v].clear()

    tiny_ids = sorted([i for i in range(1, n_init) if cur_area[i] < min_region_px], key=lambda i: cur_area[i])
    for v in tiny_ids:
        if not alive[v] or not adj_len[v]:
            continue
        best_u, best_s, min_de = None, 1e18, 1e18
        lv, av, bv = cur_lab[v, 0], cur_lab[v, 1], cur_lab[v, 2]
        for u_nb, bl in adj_len[v].items():
            if not alive[u_nb]:
                continue
            de = math.sqrt((lv - cur_lab[u_nb, 0]) ** 2 + (av - cur_lab[u_nb, 1]) ** 2 + (bv - cur_lab[u_nb, 2]) ** 2)
            if de < min_de:
                min_de = de
            s = (de + 1.0) / math.sqrt(bl + 0.5)
            if s < best_s:
                best_s, best_u = s, u_nb
        # Preserve tiny crisp high-contrast details (e.g. eye corner dots & knot holes >= 10 px at 2x)
        if cur_area[v] >= 10 and min_de > 26.0:
            continue
        if best_u is not None:
            merge_pair(best_u, v)

    def pair_cost(u, v):
        bl = adj_len[u][v]
        mean_g = adj_grad[u][v] / max(bl, 1)
        dl, da, db = cur_lab[u, 0] - cur_lab[v, 0], cur_lab[u, 1] - cur_lab[v, 1], cur_lab[u, 2] - cur_lab[v, 2]
        de = math.sqrt(dl * dl + da * da + db * db)
        au, av_ = cur_area[u], cur_area[v]
        a_min = au if au < av_ else av_
        dark_barrier = (
            22.0 if (cur_dark[u] != cur_dark[v]) else
            (0.08 if (cur_dark[u] and (de < 16.0 or (a_min < 600 and de < 28.0))) else
             (3.0 if cur_dark[u] else 1.0))
        )
        a_eff = (au * av_) / (au + av_)
        edge_factor = 0.25 + (mean_g / 4.0) ** edge_power
        accent = 1.0
        if a_min < 3000:
            ch_u = math.hypot(cur_lab[u, 1], cur_lab[u, 2])
            ch_v = math.hypot(cur_lab[v, 1], cur_lab[v, 2])
            if mean_g > 3.8 and (abs(da) > 6.0 or abs(ch_u - ch_v) > 6.5 or abs(dl) > 9.0):
                accent = 4.5
            if (len(adj_len[u]) == 1 or len(adj_len[v]) == 1) and mean_g > 3.4 and de > 5.8:
                accent *= 2.5
        border_discount = (1.0 + 0.85 * math.log1p(bl) / 2.5) if a_min < 200 else 1.0
        return ((a_eff ** 0.70) * (de ** 1.75) * edge_factor * dark_barrier * accent) / border_discount

    # Phase 1: Eliminate jagged noise coastlines inside smooth gradient fills!
    # Any adjacent non-dark pair with low boundary gradient (mean_g < 3.4) and small Lab dE (< 9.0)
    # is a quantization noise split inside a smooth hair/clothing/skin gradient (NOT a real cel edge!).
    # Merging these first lets fit_region_fill render them as silky <linearGradient>s with ZERO crumbs!
    smooth_heap = []
    ctr = itertools.count()
    for u in range(1, n_init):
        if not alive[u] or cur_dark[u]:
            continue
        for v, bl in adj_len[u].items():
            if u < v and alive[v] and (not cur_dark[v]):
                mg = adj_grad[u][v] / max(bl, 1)
                dl, da, db = cur_lab[u, 0] - cur_lab[v, 0], cur_lab[u, 1] - cur_lab[v, 1], cur_lab[u, 2] - cur_lab[v, 2]
                de = math.sqrt(dl * dl + da * da + db * db)
                if mg < 3.4 and de < 9.0 and abs(da) < 6.0:
                    heapq.heappush(smooth_heap, (mg * (de + 0.5), next(ctr), u, v))
    n_alive = int(alive.sum())
    n_smooth_merged = 0
    while smooth_heap:
        _, _, u, v = heapq.heappop(smooth_heap)
        if not (alive[u] and alive[v]) or v not in adj_len[u] or cur_dark[u] or cur_dark[v]:
            continue
        bl = adj_len[u][v]
        mg = adj_grad[u][v] / max(bl, 1)
        dl, da, db = cur_lab[u, 0] - cur_lab[v, 0], cur_lab[u, 1] - cur_lab[v, 1], cur_lab[u, 2] - cur_lab[v, 2]
        de = math.sqrt(dl * dl + da * da + db * db)
        if mg >= 3.4 or de >= 9.0 or abs(da) >= 6.0:
            continue
        if cur_area[u] < cur_area[v]:
            u, v = v, u
        merge_pair(u, v)
        n_alive -= 1
        n_smooth_merged += 1
        for w_nb, bl_w in adj_len[u].items():
            if alive[w_nb] and not cur_dark[w_nb]:
                mg_w = adj_grad[u][w_nb] / max(bl_w, 1)
                dl2, da2, db2 = cur_lab[u, 0] - cur_lab[w_nb, 0], cur_lab[u, 1] - cur_lab[w_nb, 1], cur_lab[u, 2] - cur_lab[w_nb, 2]
                de_w = math.sqrt(dl2 * dl2 + da2 * da2 + db2 * db2)
                if mg_w < 3.4 and de_w < 9.0 and abs(da2) < 6.0:
                    a_id, b_id = (u, w_nb) if u < w_nb else (w_nb, u)
                    heapq.heappush(smooth_heap, (mg_w * (de_w + 0.5), next(ctr), a_id, b_id))

    # Phase 1.5: Eliminate ultra-thin collinear anti-aliasing slivers clinging to dark outlines!
    # In rasterized lineart, 1-2px wide mid-gray AA ribbons sandwiched between dark outlines and
    # light fills survive standard RAG because boundary gradient + dark_barrier inflate their cost.
    # Detecting thin strips whose RGB lies linearly on the segment [D, L] removes 100% of AA crumbs
    # while leaving colored creases, highlights, knots, and cel shadows completely untouched!
    def absorb_aa_slivers():
        n_aa = 0
        for _pass in range(3):
            cands = []
            for v in range(1, n_init):
                if not alive[v] or cur_area[v] > 450 or not adj_len[v]:
                    continue
                tot_bl = sum(adj_len[v].values())
                if tot_bl <= 0:
                    continue
                thickness_2x = (2.0 * cur_area[v]) / tot_bl
                if thickness_2x > 4.0:
                    continue
                best_dark, dark_bl, sum_dark_bl = None, 0, 0
                best_light, light_bl, sum_light_bl = None, 0, 0
                for nb, bl in adj_len[v].items():
                    if not alive[nb]:
                        continue
                    if cur_dark[nb]:
                        sum_dark_bl += bl
                        if bl > dark_bl:
                            dark_bl, best_dark = bl, nb
                    else:
                        sum_light_bl += bl
                        if bl > light_bl:
                            light_bl, best_light = bl, nb
                if best_dark is None:
                    continue
                # Case 0: Dark-gray AA sliver clinging to an even darker lineart stroke
                if cur_dark[v]:
                    if cur_lab[v, 0] > cur_lab[best_dark, 0] + 3.5 and cur_area[v] < cur_area[best_dark]:
                        dl = cur_lab[v, 0] - cur_lab[best_dark, 0]
                        da = cur_lab[v, 1] - cur_lab[best_dark, 1]
                        db = cur_lab[v, 2] - cur_lab[best_dark, 2]
                        if math.sqrt(dl * dl + da * da + db * db) < 28.0:
                            cands.append((cur_area[v], v, best_dark))
                    continue
                # Case A: Outer-edge or V-crotch mid-gray AA crumb trapped against dark outlines
                if sum_dark_bl >= 0.55 * tot_bl and cur_area[v] <= 180 and cur_lab[v, 0] < 72.0:
                    chroma_v = math.hypot(cur_lab[v, 1], cur_lab[v, 2])
                    if chroma_v < 18.0:
                        target = best_light if (best_light is not None and cur_lab[v, 0] > 56.0 and sum_light_bl >= 0.25 * tot_bl) else best_dark
                        cands.append((cur_area[v], v, target))
                        continue
                # Case B: Interior AA ribbon sandwiched between dark outline & light fill
                if best_light is None:
                    continue
                if sum_dark_bl < 0.20 * tot_bl or sum_light_bl < 0.20 * tot_bl:
                    continue
                D = cur_rgb[best_dark]
                L = cur_rgb[best_light]
                C = cur_rgb[v]
                V = L - D
                vlen2 = float(V[0] * V[0] + V[1] * V[1] + V[2] * V[2])
                if vlen2 < 50.0 ** 2:
                    continue
                t_proj = float((C[0] - D[0]) * V[0] + (C[1] - D[1]) * V[1] + (C[2] - D[2]) * V[2]) / vlen2
                if not (0.02 <= t_proj <= 0.96):
                    continue
                proj = D + t_proj * V
                perp = math.sqrt(float(((C - proj) ** 2).sum()))
                if perp <= 22.0:
                    target = best_dark if t_proj < 0.46 else best_light
                    cands.append((cur_area[v], v, target))
            if not cands:
                break
            cands.sort(key=lambda x: x[0])
            merged_this = 0
            for _, v, target in cands:
                if not alive[v] or not alive[target] or target not in adj_len[v]:
                    continue
                merge_pair(target, v)
                n_aa += 1
                merged_this += 1
            if merged_this == 0:
                break
        return n_aa

    n_aa_pre = absorb_aa_slivers()
    n_alive = int(alive.sum())

    # Phase 2: Standard Boundary-Gradient RAG down to clean target_regions
    heap = []
    for u in range(1, n_init):
        if not alive[u]:
            continue
        for v in adj_len[u]:
            if u < v and alive[v]:
                heapq.heappush(heap, (pair_cost(u, v), next(ctr), u, v))
    while n_alive > target_regions and heap:
        c, _, u, v = heapq.heappop(heap)
        if not (alive[u] and alive[v]) or v not in adj_len[u]:
            continue
        cur_c = pair_cost(u, v)
        if abs(c - cur_c) > 1e-5 * max(1.0, c):
            heapq.heappush(heap, (cur_c, next(ctr), u, v))
            continue
        if cur_area[u] < cur_area[v]:
            u, v = v, u
        merge_pair(u, v)
        n_alive -= 1
        for w_nb in adj_len[u]:
            if alive[w_nb]:
                a_id, b_id = (u, w_nb) if u < w_nb else (w_nb, u)
                heapq.heappush(heap, (pair_cost(a_id, b_id), next(ctr), a_id, b_id))

    # Post-RAG sweep: catch any remaining collinear AA slivers + collapse identical-color neighbors
    # (keeps simple logos/icons minimal while leaving real cel artwork untouched).
    n_aa_post = absorb_aa_slivers()
    for _id_pass in range(2):
        id_merges = []
        for u in range(1, n_init):
            if not alive[u]:
                continue
            for v in adj_len[u]:
                if u < v and alive[v] and (cur_dark[u] == cur_dark[v]):
                    dl = cur_lab[u, 0] - cur_lab[v, 0]
                    da = cur_lab[u, 1] - cur_lab[v, 1]
                    db = cur_lab[u, 2] - cur_lab[v, 2]
                    de = math.sqrt(dl * dl + da * da + db * db)
                    if (cur_dark[u] and de < 9.5) or ((not cur_dark[u]) and de < 2.8):
                        id_merges.append((de, u, v))
        if not id_merges:
            break
        id_merges.sort()
        for _, u, v in id_merges:
            if alive[u] and alive[v] and v in adj_len[u] and (cur_dark[u] == cur_dark[v]):
                if cur_area[u] < cur_area[v]:
                    u, v = v, u
                merge_pair(u, v)

    root = np.arange(n_init, dtype=np.int32)
    for i in range(1, n_init):
        j = i
        while parent[j] != j:
            j = parent[j]
        root[i] = j
    lmap = root[comp]
    uniq_ids = np.unique(lmap)
    uniq_ids = uniq_ids[uniq_ids > 0]
    remap = np.zeros(n_init, dtype=np.int32)
    for nid, oid in enumerate(uniq_ids, start=1):
        remap[oid] = nid
    lmap = remap[lmap]
    n_reg = len(uniq_ids)

    flat = lmap.ravel()
    r_area = np.bincount(flat, minlength=n_reg + 1).astype(np.float64)
    r_rgb = np.stack([np.bincount(flat, weights=orig_flat[:, j], minlength=n_reg + 1) for j in range(3)], axis=1) / np.maximum(r_area, 1.0)[:, None]
    r_lab = rgb_list_to_lab(r_rgb)
    r_dark = r_lab[:, 0] < 36.0
    t2 = time.time()
    print(f"[C2] Segmented {n_init-1} -> {n_reg} regions (dark={int(r_dark[1:].sum())}, aa_slivers={n_aa_pre}+{n_aa_post}) in {t2-t1:.2f}s", flush=True)

    # Precompute bboxes & exact dark core colors
    ys_nz, xs_nz = np.nonzero(lmap)
    ids_nz = lmap[ys_nz, xs_nz]
    ord_nz = np.argsort(ids_nz, kind="stable")
    ids_s, ys_s, xs_s = ids_nz[ord_nz], ys_nz[ord_nz], xs_nz[ord_nz]
    bounds = np.searchsorted(ids_s, np.arange(n_reg + 2))

    region_colors = r_rgb.copy()
    region_bboxes = {}
    for rid in range(1, n_reg + 1):
        s_i, e_i = bounds[rid], bounds[rid + 1]
        if e_i <= s_i:
            continue
        x0, x1 = int(xs_s[s_i:e_i].min()), int(xs_s[s_i:e_i].max())
        y0, y1 = int(ys_s[s_i:e_i].min()), int(ys_s[s_i:e_i].max())
        region_bboxes[rid] = (x0, y0, x1, y1)
        if r_dark[rid]:
            ml = (lmap[y0:y1 + 1, x0:x1 + 1] == rid).astype(np.uint8)
            er = cv2.erode(ml, np.ones((3, 3), np.uint8), iterations=1)
            m = er if er.sum() >= 20 else ml
            my, mx = np.nonzero(m)
            region_colors[rid] = np.median(orig_rgb[y0 + my, x0 + mx].astype(np.float64), axis=0)

    # Stage C3: Planar graph + Watertight Spine Junction Relaxation + Subpixel Alignment + Curvature Fairing
    chains, stride = extract_planar_graph(lmap)

    # Relax degree-3+ T-junctions where an internal non-dark shadow meets a dark-vs-light lineart spine,
    # moving ALL incident chains' shared vertex identically so the mesh stays 100% watertight with ZERO step notches!
    jv_inc = defaultdict(list)
    for ci, ch in enumerate(chains):
        if ch["closed"]:
            continue
        jv_inc[ch["v_start"]].append((ci, 0))
        jv_inc[ch["v_end"]].append((ci, -1))
    for jv, inc_list in jv_inc.items():
        if len(inc_list) < 3:
            continue
        spine = []
        for ci, end_idx in inc_list:
            ch = chains[ci]
            lo, hi = ch["lo"], ch["hi"]
            is_spine = (lo == 0) or (lo > 0 and hi > 0 and (r_dark[lo] != r_dark[hi]))
            if is_spine and len(ch["pts"]) >= 4:
                spine.append((ci, end_idx))
        if len(spine) == 2:
            (c1, e1), (c2, e2) = spine
            p1 = chains[c1]["pts"][2 if e1 == 0 else -3]
            p2 = chains[c2]["pts"][2 if e2 == 0 else -3]
            pj = chains[c1]["pts"][e1]
            # Only relax if the spine flows smoothly across the junction (not a sharp corner!)
            v1 = pj - p1
            v2 = p2 - pj
            n1, n2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
            if n1 > 1e-6 and n2 > 1e-6 and (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2) > 0.55:
                target_j = 0.5 * (p1 + p2)
                delta_j = target_j - pj
                dl = math.hypot(delta_j[0], delta_j[1])
                if dl > 0.75:
                    target_j = pj + delta_j * (0.75 / dl)
                for ci, end_idx in inc_list:
                    chains[ci]["pts"][end_idx] = target_j

    offsets_long = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
    offsets_tiny = np.array([-0.7, -0.35, 0.0, 0.35, 0.7], dtype=np.float64)
    for ch in chains:
        pts0 = ch["pts"]
        n = len(pts0)
        if n <= 2:
            ch["spts"] = pts0 / scale
            continue
        closed = ch["closed"]
        lo, hi = ch["lo"], ch["hi"]
        if (not has_transparency) and lo == 0:
            ch["spts"] = pts0 / scale
            continue
        min_a = min(r_area[lo] if lo > 0 else 1e12, r_area[hi] if hi > 0 else 1e12)
        is_micro = (n < 26) or (min_a < 280)
        is_tiny = (n < 44) or (min_a < 750)
        is_soft_internal = (lo > 0 and hi > 0 and (not r_dark[lo]) and (not r_dark[hi]) and n >= 16)
        if is_soft_internal:
            g_ch = _bilinear_sample(grad_map, pts0[:, 0] - 0.5, pts0[:, 1] - 0.5).mean()
            is_soft_internal = g_ch < 5.5
        if is_soft_internal:
            # Silky fairing for subtle internal cel-shadow boundaries (zero torn-paper jaggies!)
            pts = _taubin_pass(pts0, pts0, closed, n_iter=16, lam=0.46, mu=-0.40, max_disp=1.8)
            if n > 28:
                sigma = min(n / 10.0, 8.0)
                soft = cv2.GaussianBlur(pts, (1, 0), sigma)
                if closed:
                    soft[-1] = soft[0] = 0.5 * (soft[0] + soft[-1])
                else:
                    t_lin = np.linspace(0.0, 1.0, n)[:, None]
                    soft += (1.0 - t_lin) * (pts[0] - soft[0]) + t_lin * (pts[-1] - soft[-1])
                pts = 0.35 * pts + 0.65 * soft
                if closed:
                    pts[-1] = pts[0]
            ch["spts"] = pts / scale
            ch["soft"] = True
            continue
        pts = _taubin_pass(pts0, pts0, closed, n_iter=(3 if is_micro else (5 if is_tiny else 12)), lam=0.45, mu=-0.47, max_disp=(0.40 if is_micro else (0.50 if is_tiny else 0.72)))
        p = pts[:-1] if closed else pts[1:-1]
        tang = (np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)) if closed else (pts[2:] - pts[:-2])
        tlen = np.hypot(tang[:, 0], tang[:, 1])
        nx = np.where(tlen > 1e-6, -tang[:, 1] / np.maximum(tlen, 1e-6), 0.0)
        ny = np.where(tlen > 1e-6, tang[:, 0] / np.maximum(tlen, 1e-6), 0.0)
        px, py = p[:, 0] - 0.5, p[:, 1] - 0.5
        offs = offsets_tiny if is_tiny else offsets_long
        max_shift = 0.45 if is_micro else (0.52 if is_tiny else 0.65)
        if lo == 0:
            vals = np.stack([_bilinear_sample(alpha, px + s * nx, py + s * ny) for s in offs], axis=1)
            v = vals - 127.5
            shift = np.zeros(len(p), dtype=np.float64)
            for k in range(len(offs) - 1):
                s0, s1 = offs[k], offs[k + 1]
                v0, v1 = v[:, k], v[:, k + 1]
                cross = (v0 <= 0.0) & (v1 >= 0.0) & ((v1 - v0) > 10.0)
                cand = s0 + (-v0 / np.maximum(v1 - v0, 1e-6)) * (s1 - s0)
                better = cross & ((shift == 0.0) | (np.abs(cand) < np.abs(shift)))
                shift = np.where(better, cand, shift)
            p_new = p + np.clip(shift, -max_shift, max_shift)[:, None] * np.stack([nx, ny], axis=1)
        else:
            c_lo, c_hi = region_colors[lo], region_colors[hi]
            if not is_tiny and min_a >= 1500:
                c_l_loc = _bilinear_sample(orig_rgb, px - 1.1 * nx, py - 1.1 * ny)
                c_r_loc = _bilinear_sample(orig_rgb, px + 1.1 * nx, py + 1.1 * ny)
                d_glob = c_hi - c_lo
                aligned = ((c_r_loc - c_l_loc) * d_glob[None, :]).sum(axis=1) > 0.45 * float((d_glob * d_glob).sum())
                c_left = np.where(aligned[:, None], 0.5 * c_l_loc + 0.5 * c_lo[None, :], c_lo[None, :])
                c_right = np.where(aligned[:, None], 0.5 * c_r_loc + 0.5 * c_hi[None, :], c_hi[None, :])
            else:
                c_left = np.broadcast_to(c_lo, (len(p), 3))
                c_right = np.broadcast_to(c_hi, (len(p), 3))
            d_vec = c_right - c_left
            d2 = (d_vec * d_vec).sum(axis=1)
            strong = d2 > 26.0 ** 2
            if strong.any():
                t_vals = np.stack([
                    ((_bilinear_sample(orig_rgb, px + s * nx, py + s * ny) - c_left) * d_vec).sum(axis=1) / np.maximum(d2, 1.0)
                    for s in offs
                ], axis=1)
                v = t_vals - 0.5
                shift = np.zeros(len(p), dtype=np.float64)
                for k in range(len(offs) - 1):
                    s0, s1 = offs[k], offs[k + 1]
                    v0, v1 = v[:, k], v[:, k + 1]
                    cross = strong & (v0 <= 0.0) & (v1 >= 0.0) & ((v1 - v0) > 0.08)
                    cand = s0 + (-v0 / np.maximum(v1 - v0, 1e-6)) * (s1 - s0)
                    better = cross & ((shift == 0.0) | (np.abs(cand) < np.abs(shift)))
                    shift = np.where(better, cand, shift)
                p_new = p + np.clip(shift, -max_shift, max_shift)[:, None] * np.stack([nx, ny], axis=1)
            else:
                p_new = p
        p0_sub = pts0[:-1] if closed else pts0[1:-1]
        max_tot = 0.55 if is_micro else (0.65 if is_tiny else 0.85)
        delta = p_new - p0_sub
        dlen = np.linalg.norm(delta, axis=1, keepdims=True)
        p_new = np.where(dlen > max_tot, p0_sub + delta * (max_tot / np.maximum(dlen, 1e-6)), p_new)
        if closed:
            pts_al = np.vstack([p_new, p_new[0:1]])
        else:
            pts_al = pts.copy()
            pts_al[1:-1] = p_new
        # Non-shrinking corner-preserving Taubin fairing removes raster micro-wobble with ZERO shrinkage!
        if is_micro:
            pts_fin = _taubin_pass(pts_al, pts_al, closed, n_iter=3, lam=0.40, mu=-0.42, max_disp=0.30)
        elif is_tiny:
            pts_fin = fair_polyline_corners(pts_al, closed=closed, corner_angle=52.0, corner_win=7, n_iter=8, max_dev=0.40)
        else:
            n_it = 10 if lo == 0 else 16
            max_d = 0.36 if lo == 0 else 0.62
            pts_fin = fair_polyline_corners(pts_al, closed=closed, corner_angle=54.0, corner_win=9, n_iter=n_it, max_dev=max_d)
        ch["spts"] = pts_fin / scale

    # Precompute region adjacency, nesting & draw z-order BEFORE chain fitting so we can apply
    # Tuck-Under Planar Overlap on non-dark sibling seams (ZERO extra seam paths, ZERO cracks!)
    neighbors = defaultdict(set)
    for ch in chains:
        lo, hi = ch["lo"], ch["hi"]
        neighbors[lo].add(hi)
        neighbors[hi].add(lo)

    dark_webs = {r for r in range(1, n_reg + 1) if r_dark[r] and (0 in neighbors[r]) and r_area[r] >= 8000}
    light_only_outer = {r for r in range(1, n_reg + 1) if (not r_dark[r]) and neighbors[r] == {0}}

    enclosed_in = {}
    children_of = defaultdict(list)
    for rid in range(1, n_reg + 1):
        if rid in dark_webs:
            continue
        nbs = neighbors[rid]
        if len(nbs) == 1:
            p = next(iter(nbs))
            if p > 0 and r_area[p] > r_area[rid]:
                enclosed_in[rid] = p
                children_of[p].append(rid)

    def nesting_depth(r):
        d, cur, seen = 0, r, set()
        while cur in enclosed_in and cur not in seen:
            seen.add(cur)
            cur = enclosed_in[cur]
            d += 1
        return d

    draw_rids = [r for r in range(1, n_reg + 1) if r not in dark_webs]
    draw_rids.sort(key=lambda r: (nesting_depth(r), 1 if r_dark[r] else 0, -r_area[r]))
    z_rank = {r: idx + 1 for idx, r in enumerate(draw_rids)}
    for dw in dark_webs:
        z_rank[dw] = 0

    def _tuck_chain_into(spts, into_hi, dist=0.55):
        """Nudge ONLY interior vertices of an open non-dark sibling chain underneath the upper sibling.

        Endpoints stay 100% pinned to preserve exact junctions with dark outlines; forward crack
        orientation puts `lo` on LEFT (dy,-dx) and `hi` on RIGHT (-dy,+dx).
        """
        m = len(spts)
        if m < 3:
            return spts
        chord_tot = math.hypot(spts[-1, 0] - spts[0, 0], spts[-1, 1] - spts[0, 1])
        d_eff = min(dist, max(0.18, 0.25 * chord_tot))
        out = spts.copy()
        tang = spts[2:] - spts[:-2]
        tlen = np.hypot(tang[:, 0], tang[:, 1])
        sign = 1.0 if into_hi else -1.0
        nx = np.where(tlen > 1e-6, sign * (-tang[:, 1]) / np.maximum(tlen, 1e-6), 0.0)
        ny = np.where(tlen > 1e-6, sign * tang[:, 0] / np.maximum(tlen, 1e-6), 0.0)
        idx_i = np.arange(1, m - 1, dtype=np.float64)
        ramp = np.minimum(1.0, np.minimum(idx_i, (m - 1) - idx_i) / 2.0)
        out[1:-1, 0] += d_eff * ramp * nx
        out[1:-1, 1] += d_eff * ramp * ny
        return out

    region_chains = defaultdict(list)
    outer_chains = []
    outer_raw_chains = []
    for ch in chains:
        lo, hi = ch["lo"], ch["hi"]
        spts = ch["spts"]
        closed = ch["closed"]
        min_a = min(r_area[lo] if lo > 0 else 1e12, r_area[hi] if hi > 0 else 1e12)
        tol = tol_outer if lo == 0 else (1.05 if ch.get("soft") else (tol_small if min_a < 1800 else tol_interior))
        c_ang = 48.0 if min_a < 1200 else 56.0
        c_win = 7 if min_a < 1200 else 10
        segs_fwd, spt_fwd = fit_chain_segments(spts, closed=closed, tol=tol, corner_angle=c_ang, corner_win=c_win)
        if not segs_fwd:
            continue
        segs_rev, spt_rev = reverse_segments(segs_fwd, spt_fwd)
        d_start, d_end = spts[1] - spts[0], spts[-1] - spts[-2]
        ang_s_fwd, ang_e_fwd = math.atan2(d_start[1], d_start[0]), math.atan2(d_end[1], d_end[0])
        ang_s_rev, ang_e_rev = math.atan2(-d_end[1], -d_end[0]), math.atan2(-d_start[1], -d_start[0])

        # Tuck-Under Planar Overlap: for non-dark sibling open chains, tuck lower region 0.55px under upper!
        tuck_lo = (
            (not closed) and lo > 0 and hi > 0 and (not r_dark[lo]) and (not r_dark[hi])
            and enclosed_in.get(lo) != hi and enclosed_in.get(hi) != lo and len(spts) >= 3
        )
        if tuck_lo:
            if z_rank[lo] < z_rank[hi]:
                # lo is drawn UNDER hi -> tuck lo into hi; hi keeps exact 0.000px boundary!
                spts_t = _tuck_chain_into(spts, into_hi=True, dist=0.55)
                t_segs_fwd, t_spt_fwd = fit_chain_segments(spts_t, closed=False, tol=tol * 1.15, corner_angle=c_ang, corner_win=c_win)
                if t_segs_fwd:
                    t_segs_rev, t_spt_rev = reverse_segments(t_segs_fwd, t_spt_fwd)
                    region_chains[lo].append((ch["v_end"], ch["v_start"], t_spt_rev, t_segs_rev, ang_s_rev, ang_e_rev, False, hi))
                else:
                    region_chains[lo].append((ch["v_end"], ch["v_start"], spt_rev, segs_rev, ang_s_rev, ang_e_rev, False, hi))
                region_chains[hi].append((ch["v_start"], ch["v_end"], spt_fwd, segs_fwd, ang_s_fwd, ang_e_fwd, False, lo))
            else:
                # hi is drawn UNDER lo -> tuck hi into lo; lo keeps exact 0.000px boundary!
                spts_t = _tuck_chain_into(spts, into_hi=False, dist=0.55)
                t_segs_fwd, t_spt_fwd = fit_chain_segments(spts_t, closed=False, tol=tol * 1.15, corner_angle=c_ang, corner_win=c_win)
                if t_segs_fwd:
                    region_chains[hi].append((ch["v_start"], ch["v_end"], t_spt_fwd, t_segs_fwd, ang_s_fwd, ang_e_fwd, False, lo))
                else:
                    region_chains[hi].append((ch["v_start"], ch["v_end"], spt_fwd, segs_fwd, ang_s_fwd, ang_e_fwd, False, lo))
                region_chains[lo].append((ch["v_end"], ch["v_start"], spt_rev, segs_rev, ang_s_rev, ang_e_rev, False, hi))
        else:
            if hi > 0:
                region_chains[hi].append((ch["v_start"], ch["v_end"], spt_fwd, segs_fwd, ang_s_fwd, ang_e_fwd, closed, lo))
            if lo > 0:
                region_chains[lo].append((ch["v_end"], ch["v_start"], spt_rev, segs_rev, ang_s_rev, ang_e_rev, closed, hi))

        if lo == 0:
            outer_chains.append((ch["v_start"], ch["v_end"], spt_fwd, segs_fwd, ang_s_fwd, ang_e_fwd, closed, hi))
            outer_raw_chains.append((ch["v_start"], ch["v_end"], spts, ang_s_fwd, ang_e_fwd, closed, hi))
    t3 = time.time()
    print(f"[C3] Planar graph & exact-span G1 Bezier fitting ({len(chains)} chains) in {t3-t2:.2f}s", flush=True)

    # Stitch outer silhouette polylines into continuous closed loops BEFORE exact-span G1 fitting
    # so the outer black contour has ZERO T-junction notches and minimal anchor points!
    def fit_continuous_outer_loops(raw_items, tol_val):
        if not raw_items:
            return ""
        loops = []
        open_items = []
        out_m = defaultdict(list)
        for item in raw_items:
            vs, ve, pts_i, ang_s, ang_e, is_cl, _hi = item
            if is_cl:
                loops.append(pts_i)
            else:
                open_items.append(item)
                out_m[vs].append(len(open_items) - 1)
        used_o = [False] * len(open_items)
        for idx0 in range(len(open_items)):
            if used_o[idx0]:
                continue
            used_o[idx0] = True
            vs0, cur_v, pts0_i, _, cur_ang_e, _, _ = open_items[idx0]
            parts = [pts0_i]
            steps = 0
            while cur_v != vs0 and steps < len(open_items) + 2:
                steps += 1
                cands = [j for j in out_m[cur_v] if not used_o[j]]
                if not cands:
                    break
                if len(cands) == 1:
                    nxt = cands[0]
                else:
                    best_j, best_t = cands[0], 1e9
                    for j in cands:
                        turn = (open_items[j][3] - cur_ang_e) % (2.0 * math.pi)
                        if turn < best_t:
                            best_t, best_j = turn, j
                    nxt = best_j
                used_o[nxt] = True
                _, cur_v, pts_n, _, cur_ang_e, _, _ = open_items[nxt]
                parts.append(pts_n[1:])
            poly = np.vstack(parts)
            if len(poly) >= 4:
                if math.hypot(poly[-1, 0] - poly[0, 0], poly[-1, 1] - poly[0, 1]) > 1e-4:
                    poly = np.vstack([poly, poly[0:1]])
                loops.append(poly)
        cycles_out = []
        for poly in loops:
            segs_l, spt_l = fit_chain_segments(poly, closed=True, tol=tol_val, corner_angle=56.0, corner_win=10)
            if segs_l:
                cycles_out.append((spt_l, segs_l))
        cycles_out = simplify_cycle_lines(cycles_out, tol_l=0.28)
        return segments_to_svg_d(cycles_out, dec=1)

    dark_sil_raw = [item for item in outer_raw_chains if item[6] not in light_only_outer]
    extra_sil_raw = [item for item in outer_raw_chains if item[6] in light_only_outer]
    dark_sil_d = fit_continuous_outer_loops(dark_sil_raw, tol_outer)
    extra_sil_d = fit_continuous_outer_loops(extra_sil_raw, tol_outer) if extra_sil_raw else ""
    sil_d = (dark_sil_d + extra_sil_d) if (has_transparency and dark_sil_d) else (fit_continuous_outer_loops(outer_raw_chains, tol_outer) if has_transparency else "")

    defs = []
    elements = []
    if dark_webs and dark_sil_d:
        biggest_dw = max(dark_webs, key=lambda r: r_area[r])
        dw_col = region_colors[biggest_dw]
        if has_transparency:
            defs.append(f'<path id="dsil" d="{dark_sil_d}" clip-rule="evenodd"/>')
            extra_clip = f'<path d="{extra_sil_d}" clip-rule="evenodd"/>' if extra_sil_d else ""
            defs.append(f'<clipPath id="sil"><use href="#dsil"/>{extra_clip}</clipPath>')
            elements.append(f'<use href="#dsil" fill="{hex_color(dw_col)}" fill-rule="evenodd"/>')
        else:
            elements.append(f'<path d="{dark_sil_d}" fill="{hex_color(dw_col)}" fill-rule="evenodd"/>')
    elif sil_d and has_transparency:
        defs.append(f'<clipPath id="sil"><path d="{sil_d}" clip-rule="evenodd"/></clipPath>')

    n_grads, n_airbrush, n_seams = 0, 0, 0
    for rid in draw_rids:
        inc = region_chains.get(rid)
        if not inc or rid not in region_bboxes:
            continue
        filtered_inc = [
            item for item in inc
            if not (item[6] and item[7] > 0 and enclosed_in.get(item[7]) == rid and z_rank[item[7]] > z_rank[rid])
        ]
        cycles = simplify_cycle_lines(stitch_region_cycles(rid, filtered_inc), tol_l=0.28)
        d_str = segments_to_svg_d(cycles, dec=1)
        if not d_str:
            continue

        x0, y0, x1, y1 = region_bboxes[rid]
        sub_lmap = lmap[y0:y1 + 1, x0:x1 + 1]
        mask_local = (sub_lmap == rid).astype(np.uint8)
        if not r_dark[rid]:
            before_d = len(defs)
            fill_str, pred_vals, _ = fit_region_fill(mask_local, orig_rgb, x0, y0, scale, defs)
            if len(defs) > before_d:
                n_grads += 1
        else:
            fill_str = hex_color(region_colors[rid])

        overlays = []
        if (not r_dark[rid]) and r_area[rid] >= 1600:
            filled_host = mask_local.copy()
            for ch_id in children_of.get(rid, []):
                if z_rank.get(ch_id, -1) > z_rank[rid]:
                    filled_host[sub_lmap == ch_id] = 1
            overlays, pred_vals = fit_soft_airbrush_overlays(
                mask_local, filled_host, orig_rgb, grad_map, pred_vals,
                x0, y0, scale, defs, return_updated_pred=True,
            )
            n_airbrush += len(overlays)

        fr_attr = ' fill-rule="evenodd"' if len(cycles) > 1 else ""
        if overlays:
            pid, cid = f"p{rid}", f"c{rid}"
            defs.append(f'<clipPath id="{cid}"><use href="#{pid}"/></clipPath>')
            elements.append(f'<path id="{pid}" d="{d_str}" fill="{fill_str}"{fr_attr}/>')
            elements.append(f'<g clip-path="url(#{cid})">{"".join(overlays)}</g>')
        else:
            elements.append(f'<path d="{d_str}" fill="{fill_str}"{fr_attr}/>')

    # Clean Cel Mode: NO post-render polygonal AA sliver overlay and NO separate seam stroke paths!
    # Every crisp detail is already part of the exact subpixel planar Bezier graph.
    recovered = 0
    body = "".join(elements)
    if sil_d and has_transparency:
        body = f'<g clip-path="url(#sil)">{body}</g>'
    defs_s = f"<defs>{''.join(defs)}</defs>" if defs else ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w0} {h0}" '
        f'width="{w0}" height="{h0}">{defs_s}{body}</svg>'
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg)

    print(
        f"[C4] Built {out_svg}: {os.path.getsize(out_svg)/1024:.1f} KB, "
        f"elements={len(elements)}, grads={n_grads}, airbrush={n_airbrush}, "
        f"recovered_details={recovered} (total {time.time()-t0:.2f}s)",
        flush=True,
    )
    return out_svg


# ============================================================================
# Unified Entry Point
# ============================================================================

def vectorize_ultra(src_path, out_svg, force_mode=None, **kwargs):
    mode, info = detect_image_domain(src_path)
    if force_mode in ("cel", "photo"):
        mode = force_mode
    print(f"[AUTO-DOMAIN] {os.path.basename(src_path)} -> mode='{mode}' {info}", flush=True)
    if mode == "cel":
        return vectorize_cel_mode(src_path, out_svg, info["has_transparency"], **kwargs)
    else:
        return vectorize_photo_mode(src_path, out_svg, info["has_transparency"], **kwargs)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python vectorize_ultra.py <input.png> [output.svg] [--mode cel|photo]")
        sys.exit(1)
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) >= 3 and not sys.argv[2].startswith("--") else os.path.splitext(src)[0] + "_ultra.svg"
    fmode = None
    if "--mode" in sys.argv:
        mi = sys.argv.index("--mode")
        if mi + 1 < len(sys.argv):
            fmode = sys.argv[mi + 1]
    vectorize_ultra(src, out, force_mode=fmode)
