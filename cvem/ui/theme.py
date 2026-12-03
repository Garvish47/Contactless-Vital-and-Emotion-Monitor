"""Flat colours, fixed fonts, fixed geometry. No gradients, no animation.

Every dimension here is a constant rather than something computed from content.
That is the whole mechanism behind "the layout never moves": a tile showing a
number and the same tile showing "---" occupy identical pixels, so a module
going unavailable cannot reflow anything around it.
"""

from __future__ import annotations

# --------------------------------------------------------------------- colours
BG = "#141414"          # window background — one solid colour, everywhere
PANEL = "#1e1e1e"       # tile / container fill
PANEL_EDGE = "#2b2b2b"  # 1px separator, the only "decoration" in the UI
VIDEO_BG = "#0a0a0a"    # behind the video, visible only before the first frame

TEXT = "#e8e8e8"        # primary readout
TEXT_DIM = "#8a8a8a"    # titles, units, captions
TEXT_FAINT = "#5a5a5a"  # placeholder dashes

# State colours. Used only for small text and the 8px status dot — never as a
# fill, so nothing on screen changes size or brightness when a state flips.
OK = "#5ac36a"
WARN = "#d1a13a"
BAD = "#c1554a"
IDLE = "#5a5a5a"
ALERT_BG = "#2a1614"    # alert strip over the video: the one exception to "no fills",
                        # because it overlays the picture and never resizes anything

STATE_COLOURS = {
    "ok": OK, "good": OK, "live": OK, "on": OK,
    "warn": WARN, "weak": WARN, "low": WARN,
    "bad": BAD, "error": BAD, "failed": BAD,
    "idle": IDLE, "off": IDLE, "unavailable": IDLE, "none": IDLE,
}

# ----------------------------------------------------------------------- fonts
# Segoe UI is present on every Windows 10/11 install. Values use a fixed-width
# face so a changing number cannot change the width of its own tile.
FONT_TITLE = ("Segoe UI", 8)
FONT_VALUE = ("Consolas", 17, "bold")
FONT_SUB = ("Segoe UI", 8)
FONT_STATUS = ("Consolas", 9)
FONT_CONTROL = ("Segoe UI", 9)
FONT_SECTION = ("Segoe UI", 8, "bold")
FONT_ALERT = ("Segoe UI", 10, "bold")

# -------------------------------------------------------------------- geometry
VIDEO_W = 640           # native capture size; no scaling cost at 1:1
VIDEO_H = 480

TILE_W = 250
# TILE_H is a floor, not the final height. Fonts are sized in points, so at
# 125-150 % Windows display scaling the three text lines grow while pixel
# sizes do not; a hard 65 px cropped the bottom line (seen 2026-11-29). The
# real height is measured once at startup by widgets.tile_height() and is
# then fixed for the session, so the layout still never moves.
TILE_H = 65
TILE_GAP = 4
TILE_PAD_TOP = 4
TILE_PAD_BOTTOM = 5

PAD = 10
CONTROL_H = 34
STATUS_H = 26

WINDOW_W = PAD * 3 + VIDEO_W + TILE_W
WINDOW_H = PAD * 3 + VIDEO_H + CONTROL_H + STATUS_H

# ----------------------------------------------------------------------- rates
# Deliberately three different clocks. Repainting six tiles at video rate would
# cost ~540 widget updates a second to display values that change at 1 Hz.
#
# VIDEO_FPS is 20 rather than 30 because 30 is not reachable here, and claiming
# it just produces a knob that lies. Measured on this machine:
#
#   paste into the existing PhotoImage   5.30 ms   (rebuilding it instead: 28.26)
#   Image.fromarray                      1.20 ms
#   Tk update                            1.11 ms
#   cv2.cvtColor BGR->RGB                0.28 ms
#   ------------------------------------ 7.90 ms per paint
#
# and Tk's after() on Windows fires a 25 ms request at 31.1 ms mean. 7.9 + 31.1
# already exceeds a 33 ms frame budget before any GIL contention with the
# analyzer thread. 20 fps is comfortably achievable; the display-rate control in
# the Tuning row moves it live if you want to trade smoothness for CPU.
#
# Analysis is unaffected — it runs at the full 30 fps on its own thread, so the
# metrics and the session log see every frame regardless of this number.
VIDEO_FPS = 20.0        # video repaint
TILE_HZ = 2.0           # metric tiles
STATUS_HZ = 1.0         # status bar / diagnostics

PLACEHOLDER = "---"
