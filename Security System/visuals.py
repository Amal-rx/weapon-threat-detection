import cv2
import numpy as np
import time

# HUD overlay (this file) was generated with AI assistance.

# ─── palette ────────────────────────────────────────────────────────────────
COLOR_BG        = (15,  15,  20)       # near-black
COLOR_GRID      = (0,   60,  40)       # dark green grid
COLOR_SAFE      = (0,  200,  80)       # green
COLOR_GUN       = (0,  180, 255)       # amber-ish cyan
COLOR_THREAT    = (0,   30, 220)       # red  (BGR)
COLOR_WHITE     = (220, 220, 220)
COLOR_DIM       = (80,  80,  80)
COLOR_ACCENT    = (0,  210, 160)       # teal

FONT            = cv2.FONT_HERSHEY_DUPLEX
FONT_MONO       = cv2.FONT_HERSHEY_PLAIN


# ─── helpers ────────────────────────────────────────────────────────────────

def _alpha_rect(img, x1, y1, x2, y2, color, alpha=0.45):
    """Draw a semi-transparent filled rectangle."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _draw_corner_brackets(img, x1, y1, x2, y2, color, thickness=2, length=18):
    """Draw corner-bracket frame instead of a full rectangle."""
    pts = [
        ((x1, y1+length), (x1, y1), (x1+length, y1)),
        ((x2-length, y1), (x2, y1), (x2, y1+length)),
        ((x1, y2-length), (x1, y2), (x1+length, y2)),
        ((x2-length, y2), (x2, y2), (x2, y2-length)),
    ]
    for p in pts:
        cv2.polylines(img, [np.array(p)], False, color, thickness, cv2.LINE_AA)


def _scanline_overlay(img, alpha=0.06):
    """Subtle horizontal scanlines for a monitor feel."""
    h, w = img.shape[:2]
    overlay = np.zeros_like(img)
    overlay[::3, :] = 30          # every 3rd row slightly brighter
    cv2.addWeighted(overlay, alpha, img, 1.0, 0, img)


def _grid_overlay(img, spacing=60, alpha=0.12):
    """Draw a faint tactical grid."""
    h, w = img.shape[:2]
    overlay = img.copy()
    for x in range(0, w, spacing):
        cv2.line(overlay, (x, 0), (x, h), COLOR_GRID, 1)
    for y in range(0, h, spacing):
        cv2.line(overlay, (0, y), (w, y), COLOR_GRID, 1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _score_bar(img, score, max_score=8, x=10, y=None, w=180, h=14):
    """Horizontal score bar at the bottom-left area."""
    if y is None:
        y = img.shape[0] - 60
    filled = int(w * min(score, max_score) / max_score)
    bar_color = COLOR_THREAT if score >= max_score else (COLOR_GUN if score >= 5 else COLOR_SAFE)

    _alpha_rect(img, x, y, x+w, y+h, COLOR_BG, alpha=0.7)
    cv2.rectangle(img, (x, y), (x+filled, y+h), bar_color, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), COLOR_DIM, 1)

    label = f"THREAT SCORE  {score}/{max_score}"
    cv2.putText(img, label, (x, y - 5),
                FONT_MONO, 1.0, COLOR_WHITE, 1, cv2.LINE_AA)


def _status_panel(img, gun_detected, gun_conf, threatening, score):
    """Top-right HUD panel with system status."""
    h, w = img.shape[:2]
    px, py, pw, ph = w - 220, 10, 210, 120
    _alpha_rect(img, px, py, px+pw, py+ph, COLOR_BG, alpha=0.65)
    cv2.rectangle(img, (px, py), (px+pw, py+ph), COLOR_DIM, 1)

    # Header
    cv2.putText(img, "SYS STATUS", (px+8, py+18),
                FONT_MONO, 1.1, COLOR_ACCENT, 1, cv2.LINE_AA)
    cv2.line(img, (px+6, py+22), (px+pw-6, py+22), COLOR_DIM, 1)

    # Gun line
    gun_col  = COLOR_GUN   if gun_detected  else COLOR_DIM
    gun_text = f"GUN  {gun_conf:.0%}" if gun_detected else "GUN  --"
    cv2.putText(img, gun_text, (px+8, py+44),
                FONT_MONO, 1.1, gun_col, 1, cv2.LINE_AA)

    # Threat line
    thr_col  = COLOR_THREAT if threatening else COLOR_DIM
    thr_text = "POSTURE  THREAT" if threatening else "POSTURE  SAFE"
    cv2.putText(img, thr_text, (px+8, py+64),
                FONT_MONO, 1.0, thr_col, 1, cv2.LINE_AA)

    # Score line
    cv2.putText(img, f"SCORE  {score}", (px+8, py+84),
                FONT_MONO, 1.1, COLOR_WHITE, 1, cv2.LINE_AA)

    # Mode
    mode     = "DANGER" if (score >= 8 and threatening) else ("ARMED" if gun_detected else "MONITOR")
    mode_col = COLOR_THREAT if mode == "DANGER" else (COLOR_GUN if mode == "ARMED" else COLOR_SAFE)
    cv2.putText(img, f"MODE  {mode}", (px+8, py+105),
                FONT_MONO, 1.1, mode_col, 1, cv2.LINE_AA)


def _timestamp(img):
    ts = time.strftime("%H:%M:%S")
    h, w = img.shape[:2]
    cv2.putText(img, ts, (w - 90, h - 12),
                FONT_MONO, 1.0, COLOR_DIM, 1, cv2.LINE_AA)


def _crosshair(img):
    """Small centre crosshair."""
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    r = 12
    cv2.line(img, (cx - r, cy), (cx + r, cy), COLOR_ACCENT, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - r), (cx, cy + r), COLOR_ACCENT, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r + 6, COLOR_ACCENT, 1, cv2.LINE_AA)


# ─── gun detection box ───────────────────────────────────────────────────────

def draw_gun_box(img, gun_box, conf, threatening):
    """
    Draw the gun bounding box with corner brackets.
    Red when threatening, cyan when just detected.
    """
    gx1, gy1, gx2, gy2 = [int(v) for v in gun_box]
    color = COLOR_THREAT if threatening else COLOR_GUN

    _draw_corner_brackets(img, gx1, gy1, gx2, gy2, color, thickness=2)

    label = f"GUN  {conf:.0%}"
    label_y = gy1 - 10 if gy1 > 24 else gy2 + 18
    cv2.putText(img, label, (gx1, label_y),
                FONT, 0.55, color, 1, cv2.LINE_AA)


# ─── threat alert ────────────────────────────────────────────────────────────

_blink_state = {"last": 0, "visible": True}

def draw_threat_alert(img):
    """
    Full-screen red vignette + centre blinking THREAT DETECTED banner.
    Blinks at ~2 Hz.
    """
    now = time.time()
    if now - _blink_state["last"] > 0.25:
        _blink_state["visible"] = not _blink_state["visible"]
        _blink_state["last"] = now

    # Red vignette (edge darkening)
    h, w = img.shape[:2]
    vignette = np.zeros_like(img)
    cv2.circle(vignette, (w//2, h//2),
               int(min(h, w) * 0.70), (0, 0, 60), -1)
    cv2.addWeighted(vignette, 0.35, img, 1.0, 0, img)

    if _blink_state["visible"]:
        text  = "!  THREAT DETECTED  !"
        scale = 1.1
        thick = 2
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        tx = (w - tw) // 2
        ty = h // 2 + th // 2

        # shadow
        cv2.putText(img, text, (tx+2, ty+2), FONT, scale, (0, 0, 0), thick+2, cv2.LINE_AA)
        # main
        cv2.putText(img, text, (tx, ty),     FONT, scale, COLOR_THREAT, thick, cv2.LINE_AA)


# ─── main entry point ────────────────────────────────────────────────────────

def draw_frame(frame,
               gun_detected=False,
               gun_box=None,
               gun_conf=0.0,
               threatening=False,
               score=0):
    """
    Composite all HUD elements onto `frame` (in-place).

    Parameters
    ----------
    frame       : np.ndarray  — the BGR camera frame (will be modified)
    gun_detected: bool        — whether a gun was found this tick
    gun_box     : array-like  — [x1,y1,x2,y2] bounding box, or None
    gun_conf    : float       — gun detection confidence 0-1
    threatening : bool        — pose classified as threatening
    score       : int         — current threat score

    Returns
    -------
    frame : np.ndarray  — the annotated frame
    """
    _grid_overlay(frame)
    _crosshair(frame)
    _scanline_overlay(frame)

    if gun_detected and gun_box is not None:
        draw_gun_box(frame, gun_box, gun_conf, threatening)

    _score_bar(frame, score)
    _status_panel(frame, gun_detected, gun_conf, threatening, score)
    _timestamp(frame)

    if score >= 8 and threatening:
        draw_threat_alert(frame)

    return frame