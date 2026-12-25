"""
santa drops off an internship offer. all ascii.

    pip install -r requirements.txt
    python santa_offer.py --company "Jane Street" --role "quant intern" --name kavin

f fullscreen | space pause | r restart | q quit
"""
import argparse
import time
from math import cos, exp, pi, sin

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLS, ROWS = 200, 90
CW, CH = 8, 10
SW, SH = 800, 450          # scene gets painted here, then squashed to one pixel per character
LOOP = 16.0
FPS = 30

CX, TOP, BASE = 400, 152, 412
DROP, LAND, OPEN, SHUT = 3.5, 6.0, 7.6, 14.4
REST_Y = 330

# bgr
RED = (48, 40, 235)
GOLD = (60, 195, 255)
WARM = (190, 232, 255)
GREEN = (90, 215, 70)
BLUE = (255, 120, 50)
PINK = (170, 90, 255)
WHITE = (255, 255, 255)
SKIN = (165, 195, 250)
FUR = (60, 115, 185)
FUR_DARK = (40, 80, 135)

RAMP = ["    ", ".,'`", ":-~;", "=+<>", "(){}", "[]o*", "ox&%", "#$8B", "@#MW"]
CHARS = "".join(sorted(set("".join(RAMP)) | {chr(c) for c in range(32, 127)}))
IDX = {c: i for i, c in enumerate(CHARS)}

BLOCK = {
    "A": "01110 10001 10001 11111 10001 10001 10001", "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01111 10000 10000 10000 10000 10000 01111", "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111", "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01111 10000 10000 10011 10001 10001 01111", "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "11111 00100 00100 00100 00100 00100 11111", "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001", "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001", "N": "10001 11001 10101 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110", "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101", "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110", "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110", "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 11011 10001", "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100", "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00110 01000 10000 11111", "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
    "&": "01100 10010 10100 01000 10101 10010 01101", "-": "00000 00000 00000 01110 00000 00000 00000",
    ".": "00000 00000 00000 00000 00000 01100 01100", " ": "00000 " * 7,
}

rng = np.random.default_rng(25)


def clamp(x):
    return max(0.0, min(1.0, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def dim(color, k):
    return tuple(min(255.0, c * k) for c in color)


def load_font(size):
    for name in ("consolab.ttf", "consola.ttf", "Menlo.ttc", "DejaVuSansMono-Bold.ttf",
                 "LiberationMono-Bold.ttf", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def make_atlas(scale):
    w, h = CW * scale, CH * scale
    font = load_font(int(h * 1.02))
    asc, desc = font.getmetrics()
    out = np.zeros((len(CHARS), h, w), np.uint8)
    for i, c in enumerate(CHARS):
        im = Image.new("L", (w, h))
        x = (w - font.getlength(c)) / 2
        ImageDraw.Draw(im).text((x, (h - asc - desc) / 2), c, 255, font=font)
        out[i] = np.asarray(im)
    return out


# ---------- drawing helpers, 1/16 px precision so slow motion doesn't jitter ----------

def pts(p):
    return np.round(np.asarray(p, float) * 16).astype(np.int32)


def poly(im, p, color):
    cv2.fillPoly(im, [pts(p)], color, cv2.LINE_AA, 4)


def line(im, p, color, w=2):
    cv2.polylines(im, [pts(p)], False, color, w, cv2.LINE_AA, 4)


def dot(im, x, y, r, color):
    cv2.circle(im, (int(x * 16), int(y * 16)), max(1, int(r * 16)), color, -1, cv2.LINE_AA, 4)


def oval(im, x, y, a, b, color, ang=0):
    cv2.ellipse(im, (int(x * 16), int(y * 16)), (int(a * 16), int(b * 16)), ang, 0, 360, color, -1, cv2.LINE_AA, 4)


# ---------- tree ----------

class Tree:
    TIERS = 6

    def __init__(self):
        ys, xs = np.mgrid[0:SH, 0:SW].astype(np.float32)
        h = (ys - TOP) / (BASE - TOP)
        k = np.clip(h, 0, 0.9999) * self.TIERS
        f = k - np.floor(k)
        r = self.radius(h)
        u = (xs - CX) / np.maximum(r, 1)
        self.mask = ((h > 0) & (h < 1) & (np.abs(u) < 1)).astype(np.float32)
        ang = np.arcsin(np.clip(u, -1, 1))

        self.tw = 1024
        self.mapx = (ang / (2 * pi) * self.tw).astype(np.float32)
        self.mapy = ys
        light = (0.30 + 0.70 * np.cos(ang + 0.45).clip(0)) * (0.16 + 1.15 * f ** 1.1)
        self.shade = (light * self.mask).astype(np.float32)

        tex = rng.random((SH, self.tw)).astype(np.float32)
        streaks = cv2.GaussianBlur(tex, (0, 0), 1.6, sigmaY=5, borderType=cv2.BORDER_REFLECT)
        streaks = (streaks - streaks.min()) / np.ptp(streaks)
        col = np.zeros((SH, self.tw, 3), np.float32)
        col[:] = (50, 235, 40)
        col *= (0.35 + 1.0 * streaks)[..., None]
        yy = (np.arange(SH) - TOP) / (BASE - TOP) * self.TIERS
        frost = ((yy % 1) > 0.80)[:, None] & (streaks > 0.56)
        col[frost] = (225, 240, 215)
        self.tex = np.hstack([col, col[:, :8]])

        self.balls = []
        palette = [RED, GOLD, BLUE, RED, PINK, GOLD]
        n = 44
        for i in range(n):
            hh = 0.13 + 0.82 * ((i + 0.5) / n) ** 0.72
            self.balls.append((hh, i * 2.39996, palette[i % len(palette)], 6.0 + 3.6 * hh))
        self.bulbs = []
        n = 150
        for i in range(n):
            hh = 0.05 + 0.93 * (i / n) ** 0.68
            self.bulbs.append((hh, hh * 2 * pi * 6.5, [WARM, GOLD, RED, WARM, GREEN, BLUE][i % 6], i))

    def radius(self, h):
        k = np.clip(h, 0, 0.9999) * self.TIERS
        tier = np.floor(k)
        f = k - tier
        lo = 5 + tier * 22
        hi = 40 + tier * 29
        return lo + (hi - lo) * f

    def draw(self, im, t, front):
        """front: how far down the tree (0..1) the lights have come on"""
        rot = 2 * pi * t / LOOP
        cv2.rectangle(im, (CX - 13, BASE - 4), (CX + 13, BASE + 20), (45, 85, 140), -1)

        mx = np.mod(self.mapx + rot / (2 * pi) * self.tw, self.tw).astype(np.float32)
        leaf = cv2.remap(self.tex, mx, self.mapy, cv2.INTER_LINEAR)
        glow = 0.55 + 0.5 * front
        leaf *= (self.shade * glow)[..., None]
        on = self.mask > 0
        im[on] = np.clip(leaf[on], 0, 255)

        for hh, a, c, i in self.bulbs:
            z = cos(a - rot)
            if z < 0.05:
                continue
            x = CX + sin(a - rot) * float(self.radius(hh)) * 0.97
            y = TOP + hh * (BASE - TOP) + 5 * z
            lit = clamp((front * 1.12 - hh) * 12)
            tw = 0.5 + 0.5 * sin(2 * pi * (round(LOOP * 0.8) * t / LOOP) + i * 1.9)
            k = (0.22 + lit * (0.45 + 0.75 * tw)) * (0.5 + 0.5 * z)
            dot(im, x, y, 2.0 + 2.2 * lit * tw, dim(c, k))

        for hh, a, c, r in self.balls:
            z = cos(a - rot)
            if z < 0.0:
                continue
            x = CX + sin(a - rot) * float(self.radius(hh)) * 0.93
            y = TOP + hh * (BASE - TOP) + 6 * z
            lit = clamp((front * 1.12 - hh) * 12)
            k = (0.5 + 0.7 * lit) * (0.5 + 0.5 * z)
            dot(im, x, y, r * (0.75 + 0.25 * z), dim(c, k))
            dot(im, x - r * 0.3, y - r * 0.3, r * 0.3, dim(WHITE, k))

        self.star(im, t, front)

    def star(self, im, t, front):
        pulse = 0.75 + 0.25 * sin(2 * pi * 12 * t / LOOP)
        k = 0.55 + 0.45 * front * pulse
        x, y = CX, TOP - 6
        for i in range(8):
            a = i * pi / 4 + pi / 2
            n = (30 if i % 2 == 0 else 17) * (0.5 + 0.7 * front * pulse)
            line(im, [(x, y), (x + cos(a) * n, y + sin(a) * n)], dim(GOLD, 0.5 * k), 2)
        p = []
        for i in range(10):
            r = 17 if i % 2 == 0 else 7.5
            a = -pi / 2 + i * pi / 5
            p.append((x + cos(a) * r, y + sin(a) * r))
        poly(im, p, dim(GOLD, k * 1.1))
        dot(im, x, y, 5, dim((200, 245, 255), k))


def gifts(im, k):
    for x, w, h, c, rib in ((196, 52, 36, RED, GOLD), (254, 38, 50, BLUE, WHITE), (464, 44, 34, GOLD, RED),
                            (552, 56, 40, RED, WHITE), (514, 34, 54, GREEN, RED), (300, 40, 28, PINK, WHITE)):
        y = 436
        cv2.rectangle(im, (x, y - h), (x + w, y), dim(c, 0.8 * k), -1)
        cv2.rectangle(im, (x - 2, y - h), (x + w + 2, y - h + 8), dim(c, 1.05 * k), -1)
        m = x + w // 2
        cv2.rectangle(im, (m - 3, y - h), (m + 3, y), dim(rib, k), -1)
        oval(im, m - 7, y - h - 4, 7, 4, dim(rib, k), 25)
        oval(im, m + 7, y - h - 4, 7, 4, dim(rib, k), -25)


# ---------- santa ----------

class Sleigh:
    """drawn at 2x once per gallop pose, then just moved around"""
    POSES = 12
    W, H = 400, 130
    ANCHOR = (62, 96)       # where the letter leaves the sleigh

    def __init__(self):
        self.frames = [self.pose(i / self.POSES * 2 * pi) for i in range(self.POSES)]

    def pose(self, ph):
        im = np.zeros((self.H * 2, self.W * 2, 4), np.uint8)

        def P(p, ox=0, oy=0):
            return [((x + ox) * 2, (y + oy) * 2) for x, y in p]

        def c(col, k=1.0):
            return (*dim(col, k), 255)

        oy = 16
        # sack and the presents poking out of it
        poly(im, P([(20, 28), (32, 14), (44, 26), (34, 40)], 0, oy), c(BLUE))
        poly(im, P([(6, 30), (16, 20), (28, 30), (18, 42)], 0, oy), c(GREEN))
        oval(im, 62, (50 + oy) * 2, 50, 44, c((50, 120, 40)))
        line(im, P([(12, 38), (30, 33), (48, 38)], 0, oy), c(GOLD), 5)

        # santa
        oval(im, 2 * 76, 2 * (52 + oy), 40, 48, c(RED))
        line(im, P([(58, 60), (76, 64), (95, 59)], 0, oy), c((30, 30, 30)), 8)
        poly(im, P([(73, 59), (81, 59), (81, 67), (73, 67)], 0, oy), c(GOLD))
        dot(im, 2 * 83, 2 * (21 + oy), 27, c(SKIN))
        oval(im, 2 * 84, 2 * (38 + oy), 27, 19, c(WHITE))
        dot(im, 2 * 92, 2 * (22 + oy), 6, c((120, 130, 255)))
        dot(im, 2 * 85, 2 * (18 + oy), 4, c((20, 20, 20)))
        flop = 2 * sin(ph)
        poly(im, P([(66, 15), (92, 13), (82, -4), (66, -10), (50, -5 + flop), (62, 2)], 0, oy), c(RED))
        line(im, P([(66, 15), (93, 13)], 0, oy), c(WHITE), 11)
        dot(im, 2 * 49, 2 * (-3 + flop + oy), 11, c(WHITE))
        line(im, P([(78, 46), (92, 54), (106, 48)], 0, oy), c(RED, 0.8), 18)
        dot(im, 2 * 108, 2 * (47 + oy), 11, c(WHITE))

        # sleigh
        body = [(4, 38), (14, 42), (24, 62), (82, 68), (104, 62), (116, 46), (130, 40), (128, 60), (114, 86),
                (100, 92), (26, 92), (12, 78)]
        poly(im, P(body, 0, oy), c(RED, 0.92))
        line(im, P(body[:7], 0, oy), c(GOLD), 8)
        line(im, P([(20, 80), (60, 84), (108, 78)], 0, oy), c(GOLD), 5)
        for x in (36, 58, 80):
            dot(im, 2 * x, 2 * (75 + oy), 6, c(GOLD))
        for x in (32, 94):
            line(im, P([(x, 91), (x, 102)], 0, oy), c(GOLD, 0.8), 6)
        line(im, P([(2, 100), (10, 103), (118, 103), (134, 97), (142, 85), (138, 76), (131, 79)], 0, oy), c(GOLD), 8)

        for i, ox in enumerate((180, 288)):
            line(im, P([(108, 47 + oy), ((108 + ox + 58) / 2, 60 + oy), (ox + 60, 46 + oy)]), c(GOLD, 0.75), 4)
            self.reindeer(im, ox, oy + 3 * sin(ph + i * 2.2), ph + i * 2.2, i == 1, c, P)
        return im

    @staticmethod
    def reindeer(im, ox, oy, ph, lead, c, P):
        for hip, off, far in ((26, 0.5, 1), (62, 0.9 + pi, 1), (22, 0, 0), (58, 0.4 + pi, 0)):
            a = 0.75 * sin(ph + off)
            b = a + (-0.75 if hip < 40 else 0.6) * (0.5 + 0.5 * cos(ph + off))
            knee = (hip + 17 * sin(a), 54 + 17 * cos(a))
            foot = (knee[0] + 18 * sin(b), knee[1] + 18 * cos(b))
            line(im, P([(hip, 52), knee, foot], ox, oy), c(FUR_DARK if far else FUR), 9)
            dot(im, 2 * (foot[0] + ox), 2 * (foot[1] + oy), 5, c((90, 90, 90)))
        oval(im, 2 * (12 + ox), 2 * (41 + oy), 13, 8, c(WHITE), -35)
        oval(im, 2 * (41 + ox), 2 * (48 + oy), 60, 27, c(FUR))
        oval(im, 2 * (40 + ox), 2 * (54 + oy), 44, 13, c((120, 170, 220)))
        poly(im, P([(52, 42), (68, 18), (82, 24), (69, 56)], ox, oy), c(FUR))
        oval(im, 2 * (82 + ox), 2 * (22 + oy), 27, 15, c(FUR), 14)
        oval(im, 2 * (68 + ox), 2 * (15 + oy), 13, 6, c(FUR_DARK), 25)
        for dx, k in ((0, 1.0), (-7, 0.7)):
            horn = c((130, 205, 245), k)
            line(im, P([(76 + dx, 14), (72 + dx, 2), (78 + dx, -10)], ox, oy), horn, 6)
            line(im, P([(72 + dx, 2), (63 + dx, -6)], ox, oy), horn, 5)
            line(im, P([(74 + dx, -3), (85 + dx, -5)], ox, oy), horn, 5)
        dot(im, 2 * (83 + ox), 2 * (19 + oy), 3, c((10, 10, 10)))
        dot(im, 2 * (95 + ox), 2 * (25 + oy), 9 if lead else 5, c((40, 30, 255)) if lead else c((60, 60, 70)))
        line(im, P([(56, 38), (74, 48)], ox, oy), c(RED), 8)
        dot(im, 2 * (75 + ox), 2 * (50 + oy), 6, c(GOLD))
        line(im, P([(34, 35), (36, 60)], ox, oy), c(RED), 7)

    def where(self, t):
        # coast in, hang over the tree for the drop, then take off
        u = (t - DROP) / 3.3
        x = CX + 700 * (0.45 * u + 0.55 * u ** 3)
        y = 125 - 26 * max(0, u) ** 2 + 3 * sin(t * 3)
        return x, y

    def draw(self, im, t):
        x, y = self.where(t)
        if not -self.W < x < SW + 80:
            return
        sp = self.frames[int(t * 14) % self.POSES]
        tilt = -0.08 * clamp((t - DROP) / 2)
        c, s = cos(tilt) * 0.55, sin(tilt) * 0.55
        ax, ay = self.ANCHOR[0] * 2, self.ANCHOR[1] * 2 + 32
        m = np.float32([[c, -s, x - c * ax + s * ay], [s, c, y - s * ax - c * ay]])
        moved = cv2.warpAffine(sp, m, (SW, SH), flags=cv2.INTER_AREA)
        a = cv2.cvtColor(255 - moved[..., 3], cv2.COLOR_GRAY2BGR)
        im[:] = cv2.add(cv2.multiply(im, a, scale=1 / 255), moved[..., :3])


# ---------- letter ----------

def letter_pos(t, x0, y0):
    u = clamp((t - DROP) / (LAND - DROP))
    settle = 1 - u ** 3
    x = x0 + (CX - x0) * ease(u * 2) + 62 * sin(u * 3 * pi) * settle
    y = y0 + (REST_Y - y0) * (0.35 * u + 0.65 * u * u)
    return x, y, 0.5 * cos(u * 3 * pi) * settle * min(1, u * 6)


def envelope(im, x, y, ang, k=1.0):
    c, s = cos(ang), sin(ang)

    def R(p):
        return [(x + (a * c - b * s) * k, y + (a * s + b * c) * k) for a, b in p]

    poly(im, R([(-37, -24), (37, -24), (37, 24), (-37, 24)]), (215, 240, 255))
    line(im, R([(-37, -24), (37, -24), (37, 24), (-37, 24), (-37, -24)]), RED, 3)
    line(im, R([(-36, -23), (0, 5), (36, -23)]), (70, 120, 200), 3)
    q = R([(0, 3)])[0]
    dot(im, *q, 8 * k, RED)
    dot(im, *q, 3.5 * k, GOLD)


# ---------- putting it together ----------

class Show:
    def __init__(self, company, role, term, status="accepted", headline="internship offer", name=None):
        self.company = company.upper()
        self.headline = headline.upper()
        self.lines = [("ROLE", role, WARM), ("TERM", term, WARM), ("STATUS", status, GREEN)]
        if name:
            self.lines.insert(0, ("TO", name, WHITE))
        self.text_w = 16 + 2 * max(len(v) for _, v, _ in self.lines)
        self.atlas = {s: make_atlas(s) for s in (1, 2, 3)}
        self.tree = Tree()
        self.sleigh = Sleigh()
        self.x0, self.y0 = self.sleigh.where(DROP)
        self.y0 -= 14

        self.ramp = np.array([[IDX[c] for c in row] for row in RAMP])
        self.pick = rng.integers(0, 4, (ROWS, COLS))
        self.snow = [(rng.random(), rng.random(), int(rng.integers(1, 5)), int(rng.integers(1, 4)), rng.random() * 6)
                     for _ in range(230)]
        self.sparks = [(rng.random() * 2 * pi, 60 + 230 * rng.random(), [RED, GOLD, GREEN, WHITE, BLUE][i % 5])
                       for i in range(110)]
        ys, xs = np.mgrid[0:SH, 0:SW].astype(np.float32)
        drift = 432 + 5 * np.sin(xs / 70) + 3 * np.sin(xs / 23)
        fall = np.clip(1 - np.abs(xs - CX) / 420, 0, 1)
        self.ground = (np.clip((ys - drift) / 8, 0, 1) * (0.15 + 0.75 * fall))[..., None] * np.float32([255, 235, 215])
        self.ground = self.ground.astype(np.uint8)

    def scene(self, t):
        im = self.ground.copy()
        fade = 1 - ease((t - 15.0) / 0.9)
        lx, ly, la = letter_pos(t, self.x0, self.y0)
        front = 0.0
        if t > DROP:
            front = clamp((ly - TOP + 30) / (REST_Y - TOP + 30)) * 0.62
            front += 0.38 * ease((t - LAND) / 0.5)
        front *= fade

        self.tree.draw(im, t, front)
        gifts(im, 0.55 + 0.45 * front)
        self.sleigh.draw(im, t)

        if DROP < t < OPEN + 0.12:
            for i in range(1, 16):
                tt = t - i * 0.045
                if tt < DROP:
                    break
                px, py, _ = letter_pos(tt, self.x0, self.y0)
                dot(im, px + 9 * sin(i * 2.1), py + 7 * cos(i * 3.7), 3.4 * (1 - i / 17), dim(GOLD, 1 - i / 17))
            pop = 1 + 0.35 * exp(-7 * max(0, t - LAND)) * sin(24 * max(0, t - LAND)) if t > LAND else 1
            envelope(im, lx, ly, la, pop * ease((t - DROP) * 5))

        age = t - LAND
        if 0 < age < 2.2:
            for a, v, c in self.sparks:
                d = v * (1 - exp(-2.6 * age))
                k = 1 - age / 2.2
                dot(im, lx + cos(a) * d * 1.3, ly + sin(a) * d + 48 * age * age, 1 + 2.4 * k, dim(c, k * 1.2))
        return im

    def text(self, out, s, x, y, scale, color):
        atlas = self.atlas[scale]
        w, h = CW * scale, CH * scale
        for c in s:
            if c != " ":
                g = cv2.cvtColor(atlas[IDX[c]], cv2.COLOR_GRAY2BGR)
                out[y:y + h, x:x + w] = cv2.multiply(g, (*color, 0), scale=1 / 255)
            x += w

    def card(self, idx, col, back, t):
        """cell-level part of the card. returns a function that adds the bigger text afterwards"""
        k = min(ease((t - OPEN) / 0.55), 1 - ease((t - SHUT) / 0.5))
        if k <= 0.02:
            return None
        word = self.company
        pw = 2 if len(word) <= 7 else 1
        word_w = (len(word) * 6 - 1) * pw
        hw = int(max(43, word_w // 2 + 6, self.text_w // 2 + 7, len(self.headline) * 3 // 2 + 6) * (0.2 + 0.8 * k))
        hh = int((14 + len(self.lines)) * min(1, 0.25 + 0.75 * k))
        cx, cy = COLS // 2, int(REST_Y / SH * ROWS)
        x0, x1, y0, y1 = cx - hw, cx + hw, cy - hh, cy + hh
        idx[y0:y1, x0:x1] = 0
        col[y0:y1, x0:x1] = 0
        back[y0:y1, x0:x1] = (26, 14, 10)

        ys, xs = np.mgrid[y0:y1, x0:x1]
        edge = (ys < y0 + 2) | (ys >= y1 - 2) | (xs < x0 + 3) | (xs >= x1 - 3)
        cane = ((xs + ys * 1.25 - int(t * 10)) % 10) < 5
        ey, ex = ys[edge], xs[edge]
        idx[ey, ex] = np.where(cane[edge], IDX["#"], IDX["%"])
        col[ey, ex] = np.where(cane[edge][:, None], RED, (235, 240, 255))
        back[ey, ex] = col[ey, ex]

        age = t - OPEN - 0.55
        if age < 0 or t > SHUT:
            return None

        left = cx - word_w // 2
        shine = (t * 70) % 190 - 20
        for i, ch in enumerate(word):
            if age < i * 0.09:
                break
            for r, row in enumerate(BLOCK.get(ch, BLOCK[" "]).split()):
                for q, bit in enumerate(row):
                    if bit == "0":
                        continue
                    yy = y0 + 4 + r * pw
                    xx = left + (i * 6 + q) * pw
                    near = clamp(1 - abs(xx - left + r * 2 - shine) / 9)
                    c = np.array(GOLD) * (1 - near) + 255 * near
                    idx[yy:yy + pw, xx:xx + pw] = IDX[ch]
                    col[yy:yy + pw, xx:xx + pw] = c
                    back[yy:yy + pw, xx:xx + pw] = c

        def finish(out):
            mid = cx * CW
            y = (y0 + 4 + 7 * pw + 1) * CH
            head = self.headline
            n = int(clamp((age - 0.6) / 0.6) * len(head))
            self.text(out, head[:n], mid - len(head) * CW * 3 // 2, y, 3, WHITE)
            y += int(4.2 * CH)
            left_px = mid - self.text_w // 2 * CW
            typed = int(max(0, age - 1.3) * 30)
            for key, val, c in self.lines:
                full = f"{key:<8}"
                self.text(out, full[:typed], left_px, y, 2, (150, 170, 190))
                self.text(out, val[:max(0, typed - 8)], left_px + 16 * CW, y, 2, c)
                if 0 < typed < 8 + len(val):
                    self.text(out, "_", left_px + typed * 2 * CW, y, 2, WHITE)
                typed -= 8 + len(val) + 3
                y += int(2.3 * CH)
        return finish

    def frame(self, t):
        t %= LOOP
        small = cv2.resize(self.scene(t), (COLS, ROWS), interpolation=cv2.INTER_AREA)
        lum = small.max(axis=2).astype(np.float32) / 255
        level = np.clip(np.ceil(lum ** 0.8 * (len(RAMP) - 1) - 0.35), 0, len(RAMP) - 1).astype(int)
        idx = self.ramp[level, self.pick]
        # glyphs already get sparser when it's dark, so push the colour back up
        gain = np.clip((0.62 + 0.5 * lum) / np.maximum(lum, 0.02), 0, 6)
        col = np.clip(small * gain[..., None], 0, 255).astype(np.uint8)

        for fx, fy, vy, wob, ph in self.snow:
            x = int((fx + 0.02 * sin(2 * pi * wob * t / LOOP + ph)) * COLS) % COLS
            y = int((fy + vy * t / LOOP) % 1 * (ROWS - 4))
            if level[y, x] == 0:
                idx[y, x] = IDX["*" if vy > 2 else "."]
                col[y, x] = 105 + 37 * vy

        finish = self.card(idx, col, small, t)
        glyphs = self.atlas[1][idx].transpose(0, 2, 1, 3).reshape(ROWS * CH, COLS * CW)
        big = cv2.resize(col, (COLS * CW, ROWS * CH), interpolation=cv2.INTER_NEAREST)
        out = cv2.multiply(big, cv2.cvtColor(glyphs, cv2.COLOR_GRAY2BGR), scale=1 / 255)
        back = cv2.resize(small, (COLS * CW, ROWS * CH), interpolation=cv2.INTER_NEAREST)
        out = cv2.addWeighted(out, 1, back, 0.24, 0)
        if finish:
            finish(out)

        q = cv2.resize(out, (COLS * CW // 4, ROWS * CH // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.addWeighted(cv2.GaussianBlur(q, (0, 0), 2), 0.5, cv2.GaussianBlur(q, (0, 0), 9), 0.5, 0)
        return cv2.add(out, cv2.resize(glow, (out.shape[1], out.shape[0])))


def play(show, fullscreen):
    win = "merry internship"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    full = fullscreen
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, 1 if full else 0)
    t, last, paused = 0.0, time.perf_counter(), False
    while True:
        now = time.perf_counter()
        if not paused:
            t += now - last
        last = now
        cv2.imshow(win, show.frame(t))
        spent = time.perf_counter() - now
        key = cv2.waitKey(max(1, int(1000 * (1 / FPS - spent)))) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        elif key == ord("r"):
            t = 0.0
        elif key == ord("f"):
            full = not full
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, 1 if full else 0)
    cv2.destroyAllWindows()


def export(show, path):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (COLS * CW, ROWS * CH))
    for i in range(int(LOOP * FPS)):
        vw.write(show.frame(i / FPS))
    vw.release()
    print("saved", path)


def label(limit):
    def check(s):
        if not s.isascii() or not s.isprintable():
            raise argparse.ArgumentTypeError("plain ascii only, it's an ascii animation")
        if len(s) > limit:
            raise argparse.ArgumentTypeError(f"keep it to {limit} characters")
        return s
    return check


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", type=label(28), default="Google")
    ap.add_argument("--role", type=label(50), default="software engineer intern")
    ap.add_argument("--term", type=label(50), default="summer 2027")
    ap.add_argument("--status", type=label(50), default="accepted")
    ap.add_argument("--headline", type=label(40), default="internship offer")
    ap.add_argument("--name", type=label(50), help="adds a TO line with your name")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--export", metavar="FILE.mp4")
    a = ap.parse_args()
    show = Show(a.company, a.role, a.term, a.status, a.headline, a.name)
    if a.export:
        export(show, a.export)
    else:
        play(show, a.fullscreen)
