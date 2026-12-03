"""CVEM — entry point.

    python scripts/fetch_models.py     # once, downloads every model
    python main.py

Wires four independent workers to one lock-guarded SharedState:

    camera capture     ~30 fps   cv2.VideoCapture -> newest-frame slot
    video analyzer     ~30 fps   landmarks, facial emotion (throttled), ROI RGB
    HR worker            1 Hz    rPPG over the RGB buffer + session logging
    speech pipeline    ~31 Hz    mic -> Silero VAD -> ring buffer -> wav2vec2 SER

No module talks to another; they meet only in SharedState.

Both capture paths stay explicit user actions. The microphone opens on its
toggle, as before. The camera now does too: it used to be gated by the browser's
own permission prompt and START button, and removing the browser removed that
gate — so the toggle replaces it. Pass --autostart if you would rather it open
on launch.
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="CVEM dashboard")
    ap.add_argument("--device", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--autostart", action="store_true",
                    help="open the camera on launch instead of waiting for the toggle")
    args = ap.parse_args()

    from cvem.ui.dashboard import Dashboard

    dashboard = Dashboard(camera_device=args.device, autostart=args.autostart)
    try:
        dashboard.run()
    except KeyboardInterrupt:
        pass
    finally:
        dashboard.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
