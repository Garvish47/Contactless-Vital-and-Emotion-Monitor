"""Pre-download every model CVEM needs, so a run can be fully offline.

"Offline" in the requirements means *no network at inference time*. Every model
still has to arrive once. Doing that on first run means the app stalls for
minutes at exactly the wrong moment — a demo, or a machine that has since been
put on a restricted network. Run this after `pip install -r requirements.txt`:

    python scripts/fetch_models.py

Why this script exists rather than just letting the libraries self-download:

EmotiEffLib fetches its ONNX from `github.com/.../blob/...?raw=true`, which
302-redirects to `objects.githubusercontent.com`. That host, along with
`raw.githubusercontent.com`, is blocked or throttled on some networks (measured
2026-08-02 on the development machine: pypi, github.com and huggingface.co all
reachable, both githubusercontent hosts timing out). EmotiEffLib also calls
`urllib.urlretrieve` with no User-Agent and no retry, so the failure surfaces as
a bare ConnectionResetError deep inside model construction.

This script tries the direct URL first and falls back to the jsDelivr CDN, which
serves the same file from the same commit over a different host.
"""

from __future__ import annotations

import os
import sys
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvem.core.config import get_config  # noqa: E402

_UA = {"User-Agent": "CVEM-model-fetch/1.0"}

EMOTIEFFLIB_CACHE = os.path.join(os.path.expanduser("~"), ".emotiefflib")
EMOTIEFFLIB_MIRRORS = (
    "https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/{f}",
    "https://cdn.jsdelivr.net/gh/sb-ai-lab/EmotiEffLib@main/models/affectnet_emotions/onnx/{f}",
    "https://gcore.jsdelivr.net/gh/sb-ai-lab/EmotiEffLib@main/models/affectnet_emotions/onnx/{f}",
)


def _download(url: str, dest: str, timeout: int = 120) -> None:
    req = urllib.request.Request(url, headers=_UA)
    tmp = dest + ".part"
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    os.replace(tmp, dest)


def fetch_face_landmarker() -> None:
    from cvem.landmarks import ensure_model

    path = ensure_model()
    print(f"  face_landmarker.task      {os.path.getsize(path) / 1e6:.1f} MB")


def fetch_emotiefflib() -> None:
    name = get_config().emotion.model_name + ".onnx"
    os.makedirs(EMOTIEFFLIB_CACHE, exist_ok=True)
    dest = os.path.join(EMOTIEFFLIB_CACHE, name)
    if os.path.exists(dest):
        print(f"  {name:<25} cached")
        return

    errors = []
    for template in EMOTIEFFLIB_MIRRORS:
        url = template.format(f=name)
        host = url.split("/")[2]
        try:
            _download(url, dest)
            print(f"  {name:<25} {os.path.getsize(dest) / 1e6:.1f} MB  via {host}")
            return
        except Exception as e:
            errors.append(f"{host}: {type(e).__name__}")
    raise RuntimeError(f"could not fetch {name} from any mirror ({'; '.join(errors)})")


def fetch_silero() -> None:
    from silero_vad import load_silero_vad

    load_silero_vad()
    print("  silero-vad                bundled in wheel (no download)")


def fetch_ser() -> None:
    from cvem.speech.ser import SpeechEmotionRecognizer

    cfg = get_config().speech
    r = SpeechEmotionRecognizer(model_name=cfg.model_name)
    print(f"  {cfg.model_name.split('/')[-1]:<25} ready ({r.backend}, labels={r.labels})")


def main() -> int:
    steps = (
        ("MediaPipe face landmarker", fetch_face_landmarker),
        ("EmotiEffLib facial emotion", fetch_emotiefflib),
        ("Silero VAD", fetch_silero),
        ("Speech emotion (SER)", fetch_ser),
    )
    failed = []
    for title, fn in steps:
        print(f"{title} ...")
        try:
            fn()
        except Exception as e:
            failed.append(title)
            print(f"  FAILED: {type(e).__name__}: {e}")

    if failed:
        print(f"\n{len(failed)} of {len(steps)} failed: {', '.join(failed)}")
        return 1
    print("\nAll models present. CVEM can now run without network access.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
