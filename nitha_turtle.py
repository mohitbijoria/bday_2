"""
A birthday film made entirely with turtle:
  1. an envelope draws itself and "For You" is written on it
  2. a cursor arrives and clicks the seal
  3. the flap opens, a card rises out and grows to fill the screen
  4. her portrait builds itself out of the word "nitha"

Setup:   pip install pillow numpy opencv-python
Run:     python nitha_turtle.py      (start your screen recorder first)
"""
import math
import time
import turtle
import numpy as np
import cv2

# ---------- settings you can change ----------
PHOTO        = "nitha.jpeg"    # her photo, same folder as this script
CROP         = (0.17, 0.04, 0.82, 0.69)  # (left, top, right, bottom) as FRACTIONS of the photo.
                                 # Use None to auto-crop the center square for a different photo.
WORD         = "nitha"
SIZE         = 700               # drawing window size in pixels (square)
BG           = "#180d1c"         # background, deep plum like the website

SHOW_ENVELOPE = True             # False = skip the envelope and go straight to the portrait
SCRIPT_FONT  = "Segoe Script"    # handwriting font. Mac: "Snell Roundhand"
FRAME        = 0.016             # pause per animation frame. Higher = slower envelope part

COLS         = 130               # portrait letters per row. Higher = more detail but slower
MIN_FONT     = 3.5               # smallest letter size (dark areas)
MAX_FONT     = 8.5               # biggest letter size (bright areas)
BRIGHTNESS   = 0.5               # lower = brighter picture (0.4 very bright, 0.7 darker)
DETAIL       = 3.5               # local contrast: higher = sharper eyes, smile, hair
COLOR_BOOST  = 1.3               # higher = more vivid colors
MIN_BRIGHT   = 0.12              # skip cells dimmer than this
VIGNETTE     = 1.05              # lower = edges fade more, higher = shows more of the photo
SHOW_TURTLE  = True              # show the little turtle moving while the portrait draws
BATCH        = 20                # letters per screen refresh. Lower = slower, smoother
FONT_NAME    = "Georgia"
# ---------------------------------------------

# ---- colors for the envelope ----
GOLD, PLUM_TEXT, CARD = "#d8b46a", "#4a2250", "#2a1530"
INSIDE, FLAP_IN, FLAP = "#c98fa3", "#b57a91", "#eab8c5"
POCKET_L, POCKET_R, POCKET_B = "#f3d3d9", "#efc9d1", "#f8e6e8"

# ---- load and prepare the portrait first, so any problem shows up right away ----
img = cv2.imread(PHOTO)
if img is None:
    raise SystemExit(f"Could not find {PHOTO}. Put it in the same folder as this script.")
H, W = img.shape[:2]
if CROP:
    img = img[int(CROP[1] * H):int(CROP[3] * H), int(CROP[0] * W):int(CROP[2] * W)]
    s = min(img.shape[:2])
    img = img[:s, :s]
else:
    s = min(H, W)
    img = img[(H - s) // 2:(H + s) // 2, (W - s) // 2:(W + s) // 2]
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
lab[:, :, 0] = cv2.createCLAHE(clipLimit=DETAIL, tileGridSize=(6, 6)).apply(lab[:, :, 0])
img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(float)
hsv[:, :, 1] = np.clip(hsv[:, :, 1] * COLOR_BOOST, 0, 255)
img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
img = cv2.resize(img, (COLS, COLS), interpolation=cv2.INTER_AREA)
rgb = (img / 255.0) ** BRIGHTNESS          # lift shadows so dark hair still shows
lum = rgb @ np.array([0.299, 0.587, 0.114])

# ---- window ----
screen = turtle.Screen()
screen.setup(SIZE + 20, SIZE + 20)          # square window = square video
screen.getcanvas().master.resizable(False, False)
screen.bgcolor(BG)
screen.title("Nitha")
screen.tracer(0)

def new_turtle():
    t = turtle.Turtle()
    t.hideturtle()
    t.penup()
    t.speed(0)
    return t

def frame(pause=None):
    screen.update()
    time.sleep(FRAME if pause is None else pause)

def lerp(a, b, u): return a + (b - a) * u
def ease(u): return u * u * (3 - 2 * u)

def mix(c1, c2, u):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(lerp(a[i], b[i], u)) for i in range(3))

def poly(t, pts, fill=None, line=None, width=2):
    """Draw a closed shape, optionally filled and/or outlined."""
    t.penup()
    t.goto(pts[0])
    t.pensize(width)
    t.pencolor(line or fill)
    if fill:
        t.fillcolor(fill)
        t.begin_fill()
    t.pendown()
    for p in pts[1:]:
        t.goto(p)
    t.goto(pts[0])
    if fill:
        t.end_fill()
    t.penup()

def circle_pts(cx, cy, r, n=40):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]

def heart_pts(cx, cy, k):
    pts = []
    for i in range(40):
        a = 2 * math.pi * i / 40
        x = 16 * math.sin(a) ** 3
        y = 13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)
        pts.append((cx + x * k, cy + y * k))
    return pts

def run_envelope():
    EX0, EX1, EY0, EY1 = -220, 220, -150, 140      # envelope edges
    MID = (0, -5)                                   # where the front folds meet
    CLOSED_APEX, OPEN_APEX = -20, 270               # flap tip: closed / fully open
    CW, CH = 170, 115                               # card half-width / half-height

    back, dyn, cur, pen = new_turtle(), new_turtle(), new_turtle(), new_turtle()

    def card_draw(c):
        sc, yc = c["sc"], c["yc"]
        poly(dyn, [(-CW * sc, yc - CH * sc), (CW * sc, yc - CH * sc),
                   (CW * sc, yc + CH * sc), (-CW * sc, yc + CH * sc)], c["fill"], GOLD, 3)
        if c.get("text"):
            dyn.pencolor(GOLD)
            dyn.goto(0, yc + 18)
            dyn.write("Happy Birthday", align="center", font=(SCRIPT_FONT, 20, "normal"))
            dyn.goto(0, yc - 52)
            dyn.write("Nitha ", align="center", font=(SCRIPT_FONT, 40, "normal"))

    def scene(apex=CLOSED_APEX, seal=True, text_n=0, card=None, card_front=False):
        dyn.clear()
        if apex > EY1:                                              # open flap sits behind the card
            poly(dyn, [(EX0, EY1), (EX1, EY1), (0, apex)], FLAP_IN, GOLD)
        if card and not card_front:
            card_draw(card)
        poly(dyn, [(EX0, EY1), (EX0, EY0), MID], POCKET_L, GOLD)
        poly(dyn, [(EX1, EY1), (EX1, EY0), MID], POCKET_R, GOLD)
        poly(dyn, [(EX0, EY0), (EX1, EY0), MID], POCKET_B, GOLD)
        if text_n:
            dyn.pencolor(PLUM_TEXT)
            dyn.goto(0, -112)
            dyn.write("For You"[:text_n], align="center", font=(SCRIPT_FONT, 30, "normal"))
        if apex <= EY1:                                             # closed flap sits on top
            poly(dyn, [(EX0, EY1), (EX1, EY1), (0, apex)], FLAP, GOLD)
            if seal:
                poly(dyn, circle_pts(0, apex, 23), GOLD, "#b8923f", 2)
                poly(dyn, heart_pts(0, apex + 1, 0.8), "#8c2f4b", "#8c2f4b", 1)
        if card and card_front:
            card_draw(card)

    def cursor(x, y, k=1.0, ripple=0):
        cur.clear()
        if ripple:
            for r, w in ((ripple, 3), (ripple * 0.55, 2)):
                poly(cur, circle_pts(x, y, r), None, GOLD, w)
        pts = [(0, 0), (0, -26), (6, -20), (10, -30), (15, -28), (11, -18), (19, -18)]
        poly(cur, [(x + px * k, y + py * k) for px, py in pts], "#fff7ee", PLUM_TEXT, 2)

    # 1. the envelope draws itself with a little gold turtle
    time.sleep(0.5)
    pen.shape("turtle"); pen.shapesize(0.8); pen.color(GOLD); pen.pensize(2); pen.showturtle()
    paths = [
        [(EX0, EY0), (EX1, EY0), (EX1, EY1), (EX0, EY1), (EX0, EY0)],
        [(EX0, EY1), (0, CLOSED_APEX), (EX1, EY1)],
        [(EX0, EY0), MID, (EX1, EY0)],
    ]
    for path in paths:
        pen.penup(); pen.goto(path[0]); pen.pendown()
        k = 0
        for a, b in zip(path, path[1:]):
            n = max(1, int(math.dist(a, b) / 7))
            for i in range(1, n + 1):
                pen.goto(lerp(a[0], b[0], i / n), lerp(a[1], b[1], i / n))
                k += 1
                if k % 2 == 0:
                    frame(0.006)
        pen.penup()
    pen.hideturtle()

    # 2. colors fill in, back panel first
    poly(back, [(EX0, EY0), (EX1, EY0), (EX1, EY1), (EX0, EY1)], INSIDE, GOLD)
    scene()
    pen.clear()
    frame(0.4)

    # 3. "For You" is written letter by letter
    for n in range(1, 8):
        scene(text_n=n)
        frame(0.13)
    frame(0.5)

    # 4. the cursor glides in
    P0, C, T = (380, -400), (90, -260), (0, CLOSED_APEX)
    for i in range(70):
        u = ease(i / 69)
        x = (1 - u) ** 2 * P0[0] + 2 * (1 - u) * u * C[0] + u * u * T[0]
        y = (1 - u) ** 2 * P0[1] + 2 * (1 - u) * u * C[1] + u * u * T[1]
        cursor(x, y)
        frame()
    for i in range(24):                                              # a small hover
        a = i / 24 * 2 * math.pi
        cursor(T[0] + 3 * math.sin(a), T[1] + 3 * math.cos(a) - 3 * math.sin(a / 2))
        frame()
    frame(0.2)

    # 5. click: the cursor presses down and a ripple spreads from the seal
    for i in range(8):
        cursor(T[0], T[1] - 3 * ease(i / 7), 1 - 0.1 * ease(i / 7))
        frame()
    for i in range(16):
        cursor(T[0], T[1] - 3 + 3 * ease(min(1, i / 6)), 0.9 + 0.1 * ease(min(1, i / 6)), 8 + 40 * (i / 15))
        frame()

    # 6. flap opens as the cursor slips away
    for i in range(40):
        u = ease(i / 39)
        scene(apex=lerp(CLOSED_APEX, OPEN_APEX, u), seal=False, text_n=7)
        q = i / 39
        cursor(lerp(T[0], 420, q * q), lerp(T[1], -420, q * q))
        frame()
    cur.clear()
    frame(0.3)

    # 7. the card slides out of the envelope
    for i in range(54):
        u = ease(i / 53)
        scene(apex=OPEN_APEX, seal=False, text_n=7,
              card={"yc": lerp(-5, 190, u), "sc": 1, "fill": CARD, "text": True})
        frame()
    frame(0.9)

    # 8. the card grows until it fills the window, melting into the background
    for i in range(46):
        u = ease(i / 45)
        scene(apex=OPEN_APEX, seal=False, text_n=7, card_front=True,
              card={"yc": lerp(190, 0, u), "sc": lerp(1, 4.4, u), "fill": mix(CARD, BG, u), "text": u < 0.15})
        frame()

    for t in (back, dyn, cur, pen):
        t.clear()
        t.hideturtle()
    screen.update()
    time.sleep(0.4)

if SHOW_ENVELOPE:
    run_envelope()

# ---- PORTRAIT ----
t = turtle.Turtle()
t.penup()
if SHOW_TURTLE:
    t.shape("turtle")
    t.color("#d8b46a")
    t.shapesize(0.9)
else:
    t.hideturtle()

cell = SIZE / COLS
count = 0
for r in range(COLS):
    cols = range(COLS) if r % 2 == 0 else range(COLS - 1, -1, -1)
    for c in cols:
        dx, dy = (c + .5) / COLS - .5, (r + .5) / COLS - .5
        fade = max(0.0, min(1.0, 1.6 - ((dx * dx + dy * dy) ** 0.5 * 2 / VIGNETTE) ** 3 * 1.6))
        l = lum[r, c] * fade
        if l < MIN_BRIGHT:
            continue
        x = -SIZE / 2 + (c + 0.5) * cell
        y = SIZE / 2 - (r + 0.5) * cell
        fsize = max(3, int(round(MIN_FONT + (MAX_FONT - MIN_FONT) * min(1, l))))
        red, green, blue = (int(min(1, v * fade) * 255) for v in rgb[r, c])

        t.goto(x, y)
        t.pencolor("#%02x%02x%02x" % (red, green, blue))
        t.write(WORD[count % len(WORD)], align="center", font=(FONT_NAME, fsize, "bold"))

        count += 1
        if count % BATCH == 0:
            screen.update()

screen.update()
t.hideturtle()
screen.update()
turtle.done()