"""Tk dashboard for CVEM.

    theme.py      flat colours, fixed fonts, fixed geometry — no animation
    registry.py   TileSpec / ControlSpec — what to show, what to drive (no tkinter)
    widgets.py    the Tk widgets those specs are built into
    dashboard.py  the window: owns the devices, workers and the three paint loops

Replaces the Streamlit app. The reason is measurable rather than aesthetic:
`streamlit-webrtc` put four VP8 codec operations in the path of every frame from
a camera on this machine to a process on this machine, and queued frames it
could not keep up with, so display latency grew for as long as the page stayed
open. See `scripts/bench_ui.py` and `docs/ui_benchmark.md`.
"""
