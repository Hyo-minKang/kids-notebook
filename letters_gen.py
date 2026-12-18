# 소문자 손글씨 학습 데이터 만들기: (1) 획 템플릿 + 흔들기, (2) 손글씨 글꼴의 뼈대
# rec.js 의 rasterize 와 같은 방식(112칸, 80-2R 상자, 4x4 평균, 무게중심 가운데)으로 28x28 을 만든다.
import numpy as np, cairocffi as cairo, glob, sys
from PIL import Image, ImageDraw, ImageFont
from skimage.morphology import skeletonize
S, R = 112, 5.2
LET = 'abcdefghijklmnopqrstuvwxyz'
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

def finish(buf):
    small = buf.reshape(28, 4, 28, 4).mean((1, 3)); m = small.sum()
    if m <= 0: return small
    ys, xs = np.mgrid[0:28, 0:28]
    sx, sy = int(round(13.5 - (small * xs).sum() / m)), int(round(13.5 - (small * ys).sum() / m))
    out = np.zeros_like(small)
    src = small[max(0, -sy):28 - max(0, sy), max(0, -sx):28 - max(0, sx)]
    out[max(0, sy):max(0, sy) + src.shape[0], max(0, sx):max(0, sx) + src.shape[1]] = src
    return out

def raster(strokes, r=R):
    pts = np.concatenate(strokes); x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0; k = (80 - 2 * r) / max(w, h, 1e-6)
    ox, oy = (S - w * k) / 2 - x0 * k, (S - h * k) / 2 - y0 * k
    surf = cairo.ImageSurface(cairo.FORMAT_A8, S, S); c = cairo.Context(surf)
    c.set_line_width(2 * r + 1); c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND)
    for st in strokes:
        P = st * k + [ox, oy]
        c.move_to(*P[0])
        if len(P) == 1: c.line_to(P[0][0] + 0.01, P[0][1])
        for p in P[1:]: c.line_to(*p)
        c.stroke()
    surf.flush()
    a = np.frombuffer(surf.get_data(), np.uint8).reshape(S, surf.get_stride())[:, :S].astype(np.float32) / 255
    return finish(a)

# ---- 획 템플릿. 좌표: x 0~1, y 0(어센더) 0.4(x높이) 1.0(기준선) 1.4(디센더) ----
def arc(cx, cy, rx, ry, a0, a1, n=16):
    t = np.deg2rad(np.linspace(a0, a1, n)); return np.stack([cx + rx * np.cos(t), cy - ry * np.sin(t)], 1)
def L(*p): return np.array(p, np.float32)
def bowl(cx=0.45): return arc(cx, 0.7, 0.3, 0.3, 60, 420)
def templates(ch):
    v = rng.random()
    if ch == 'a': return [arc(0.45, 0.7, 0.3, 0.3, 50, 410), L((0.75, 0.42), (0.76, 1.0))] if v < .7 else [np.concatenate([arc(0.42, 0.7, 0.3, 0.3, 30, 380), L((0.74, 0.6), (0.76, 1.0))])]
    if ch == 'b': return [L((0.12, 0), (0.12, 1.0)), arc(0.42, 0.7, 0.3, 0.3, 170, 530)] if v < .6 else [np.concatenate([L((0.12, 0), (0.12, 1.0)), arc(0.42, 0.7, 0.3, 0.3, 190, 530)])]
    if ch == 'c': return [arc(0.5, 0.7, 0.32, 0.3, 50, 310)]
    if ch == 'd': return [arc(0.45, 0.7, 0.3, 0.3, 10, 370), L((0.75, 0), (0.75, 1.0))]
    if ch == 'e': return [np.concatenate([L((0.18, 0.7), (0.8, 0.7)), arc(0.5, 0.7, 0.32, 0.3, 0, 310)])]
    if ch == 'f': return [np.concatenate([arc(0.6, 0.15, 0.2, 0.15, 30, 180), L((0.4, 0.15), (0.4, 1.0))]), L((0.12, 0.42), (0.72, 0.42))]
    if ch == 'g': return [arc(0.45, 0.68, 0.28, 0.28, 10, 370), np.concatenate([L((0.73, 0.42), (0.73, 1.2)), arc(0.45, 1.2, 0.28, 0.2, 0, -170)])]
    if ch == 'h': return [L((0.12, 0), (0.12, 1.0)), np.concatenate([arc(0.45, 0.72, 0.33, 0.3, 175, 0), L((0.78, 0.72), (0.78, 1.0))])]
    if ch == 'i': return [L((0.5, 0.42), (0.5, 1.0)), L((0.5, 0.18))]
    if ch == 'j': return [np.concatenate([L((0.6, 0.42), (0.6, 1.2)), arc(0.35, 1.2, 0.25, 0.2, 0, -170)]), L((0.6, 0.18))]
    if ch == 'k': return [L((0.15, 0), (0.15, 1.0)), L((0.75, 0.42), (0.17, 0.72), (0.78, 1.0))] if v < .6 else [L((0.15, 0), (0.15, 1.0)), L((0.75, 0.42), (0.18, 0.72)), L((0.35, 0.65), (0.78, 1.0))]
    if ch == 'l': return [L((0.5, 0), (0.5, 1.0))] if v < .7 else [np.concatenate([L((0.45, 0), (0.45, 0.9)), arc(0.6, 0.9, 0.15, 0.1, 180, 300)])]
    if ch == 'm': return [L((0.08, 0.42), (0.08, 1.0)), np.concatenate([arc(0.29, 0.62, 0.21, 0.2, 175, 0), L((0.5, 0.62), (0.5, 1.0))]), np.concatenate([arc(0.71, 0.62, 0.21, 0.2, 175, 0), L((0.92, 0.62), (0.92, 1.0))])] if v < .5 else [np.concatenate([L((0.08, 1.0), (0.08, 0.42), (0.08, 0.62)), arc(0.29, 0.62, 0.21, 0.2, 175, 0), L((0.5, 0.62), (0.5, 1.0), (0.5, 0.62)), arc(0.71, 0.62, 0.21, 0.2, 175, 0), L((0.92, 0.62), (0.92, 1.0))])]
    if ch == 'n': return [L((0.15, 0.42), (0.15, 1.0)), np.concatenate([arc(0.47, 0.66, 0.32, 0.24, 175, 0), L((0.79, 0.66), (0.79, 1.0))])] if v < .5 else [np.concatenate([L((0.15, 1.0), (0.15, 0.42), (0.15, 0.66)), arc(0.47, 0.66, 0.32, 0.24, 175, 0), L((0.79, 0.66), (0.79, 1.0))])]
    if ch == 'o': return [arc(0.5, 0.7, 0.32, 0.3, 90, 460)]
    if ch == 'p': return [L((0.15, 0.42), (0.15, 1.4)), arc(0.45, 0.7, 0.3, 0.29, 170, 530)]
    if ch == 'q': return [arc(0.45, 0.7, 0.3, 0.3, 10, 370), L((0.75, 0.42), (0.75, 1.4))] if v < .7 else [arc(0.45, 0.7, 0.3, 0.3, 10, 370), L((0.75, 0.42), (0.75, 1.4), (0.92, 1.3))]
    if ch == 'r': return [L((0.2, 0.42), (0.2, 1.0)), arc(0.5, 0.68, 0.3, 0.24, 175, 45)] if v < .5 else [np.concatenate([L((0.2, 1.0), (0.2, 0.42), (0.2, 0.68)), arc(0.5, 0.68, 0.3, 0.24, 175, 45)])]
    if ch == 's': return [np.concatenate([arc(0.5, 0.55, 0.26, 0.14, 20, 270), arc(0.5, 0.84, 0.26, 0.15, 90, -160)])]
    if ch == 't': return [L((0.45, 0.1), (0.45, 1.0)), L((0.15, 0.42), (0.78, 0.42))] if v < .5 else [np.concatenate([L((0.42, 0.1), (0.42, 0.88)), arc(0.6, 0.88, 0.18, 0.12, 180, 330)]), L((0.15, 0.42), (0.78, 0.42))]
    if ch == 'u': return [np.concatenate([L((0.18, 0.42), (0.18, 0.76)), arc(0.48, 0.76, 0.3, 0.24, 180, 360)]), L((0.78, 0.42), (0.78, 1.0))] if v < .6 else [np.concatenate([L((0.18, 0.42), (0.18, 0.76)), arc(0.48, 0.76, 0.3, 0.24, 180, 360), L((0.78, 0.76), (0.78, 0.42), (0.78, 1.0))])]
    if ch == 'v': return [L((0.1, 0.42), (0.5, 1.0), (0.9, 0.42))]
    if ch == 'w': return [L((0.04, 0.42), (0.27, 1.0), (0.5, 0.55), (0.73, 1.0), (0.96, 0.42))]
    if ch == 'x': return [L((0.15, 0.42), (0.85, 1.0)), L((0.85, 0.42), (0.15, 1.0))]
    if ch == 'y': return [L((0.15, 0.42), (0.5, 0.95)), L((0.85, 0.42), (0.3, 1.4))] if v < .5 else [np.concatenate([L((0.18, 0.42), (0.18, 0.72)), arc(0.48, 0.72, 0.3, 0.24, 180, 360)]), np.concatenate([L((0.78, 0.42), (0.78, 1.2)), arc(0.5, 1.2, 0.28, 0.2, 0, -170)])]
    if ch == 'z': return [L((0.15, 0.42), (0.85, 0.42), (0.15, 1.0), (0.85, 1.0))]

def wobble(st, amt):
    st = st.copy(); n = len(st)
    if n > 2:
        f = np.cumsum(rng.normal(0, amt, (n, 2)), 0); f -= np.linspace(f[0], f[-1], n); st += f * 0.6
    return st + rng.normal(0, amt * 0.4, st.shape)

def from_template(ch):
    strokes = templates(ch)
    sx, sy = rng.uniform(0.75, 1.3), rng.uniform(0.8, 1.25); sh = rng.uniform(-0.25, 0.2); a = np.deg2rad(rng.uniform(-10, 10))
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[sx, sh], [0, sy]])
    amt = rng.uniform(0.004, 0.02)
    strokes = [wobble(s.astype(np.float32), amt) @ M.T for s in strokes]
    # 획 끝을 조금 늘리거나 줄이기, 떨어진 획은 조금 이동
    strokes = [s + rng.normal(0, 0.02, 2) if i else s for i, s in enumerate(strokes)]
    return raster(strokes, rng.uniform(3.8, 6.6))

FONTS = sorted(glob.glob('/tmp/fonts/woff/*.woff'))
TEST_FONTS = [f for f in FONTS if any(k in f for k in ('schoolbell', 'handlee', 'itim'))]
TRAIN_FONTS = [f for f in FONTS if f not in TEST_FONTS]
_fc = {}
def font_skeleton(path, ch):
    key = (path, ch)
    if key not in _fc:
        fnt = ImageFont.truetype(path, 160); img = Image.new('L', (320, 320), 0); d = ImageDraw.Draw(img)
        d.text((80, 40), ch, font=fnt, fill=255)
        a = np.array(img) > 128
        sk = skeletonize(a); ys, xs = np.nonzero(sk)
        _fc[key] = np.stack([xs, ys], 1).astype(np.float32) if len(xs) else None
    return _fc[key]
def from_font(path, ch):
    P = font_skeleton(path, ch)
    if P is None or len(P) < 3: return None
    a = np.deg2rad(rng.uniform(-10, 10)); sh = rng.uniform(-0.25, 0.2)
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[rng.uniform(.8, 1.25), sh], [0, rng.uniform(.85, 1.2)]])
    P = (P - P.mean(0)) @ M.T + rng.normal(0, 0.6, P.shape)
    return raster([p[None] for p in P], rng.uniform(3.8, 6.6))   # 뼈대의 점마다 원을 찍어 굵기를 맞춘다

if __name__ == '__main__':
    mode, n = sys.argv[2], int(sys.argv[3])
    X, y = [], []
    for ci, ch in enumerate(LET):
        for k in range(n):
            if mode == 'tpl': img = from_template(ch)
            else:
                fonts = TRAIN_FONTS if mode == 'font' else TEST_FONTS
                img = from_font(fonts[k % len(fonts)], ch)
                if img is None: continue
            X.append((img * 255).astype(np.uint8).reshape(-1)); y.append(ci)
    np.savez_compressed(sys.argv[4], X=np.array(X), y=np.array(y, np.uint8))
    print(mode, len(X))
