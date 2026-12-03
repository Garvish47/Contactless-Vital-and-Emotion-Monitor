"""Measure what each UI shell actually costs, on this machine.

The question this answers: is the Streamlit dashboard's CPU going to the widget
layer, or to `streamlit-webrtc`? And once webrtc is gone, does the choice between
a Tk window and an OpenCV window matter enough to trade away real controls?

Every mode runs the *same* video workload — direct camera capture, MediaPipe
landmarks, throttled facial emotion, rPPG ROI sampling, and the 1 Hz HR worker.
Only the shell around it changes:

    headless   capture + analysis, no window at all           (the floor)
    cv2        + an OpenCV window drawing a composed canvas
    tk         + a Tk window with real widgets
    attach     samples an already-running process tree        (for Streamlit)

Usage
-----
    python scripts/bench_ui.py --all                 # headless, cv2, tk in sequence
    python scripts/bench_ui.py --mode tk --seconds 30

    # Streamlit needs its browser, so it is measured by attaching:
    #   1. streamlit run app.py
    #   2. open the page, press START, let the video settle
    #   3. python scripts/bench_ui.py --mode attach --seconds 30

Speech is off by default. It costs the same in every mode, so including it only
adds variance to the comparison — enable with --speech if you want the combined
figure the development memory lists as unmeasured.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

# Thread caps must be set BEFORE numpy/cv2/onnxruntime are imported — every one
# of them reads these at import time and ignores later changes.
if "--threads" in sys.argv:
    _n = sys.argv[sys.argv.index("--threads") + 1]
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_var] = _n

# Import cvem from the project root regardless of where this is invoked.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import psutil

from cvem import rppg
from cvem.analysis import VideoAnalyzer
from cvem.capture import CameraCapture, CameraError
from cvem.contracts import SessionRecord
from cvem.core.config import get_config
from cvem.core.logger import SessionLogger
from cvem.state import SharedState

CORES = os.cpu_count() or 1

# Process-name fragments that make up the "current Streamlit app" for attach
# mode. The browser is included deliberately: with webrtc the page is not a
# viewer of the app, it is half of the video pipeline.
STREAMLIT_MATCH = ("streamlit", "python")
BROWSER_MATCH = ("chrome", "msedge", "firefox", "brave")

# Tags the one line of a child's stdout that carries its result, so MediaPipe's
# native logging on stderr/stdout cannot corrupt the parse.
_RESULT_PREFIX = "@@BENCH_RESULT@@ "


# --------------------------------------------------------------------------- sampling
class ResourceSampler:
    """Samples CPU and RSS of a process tree on a background thread.

    CPU is reported two ways because both are misleading alone: `cpu_of_one_core`
    is what Task Manager shows per-process on Windows scaled to a single core
    (so 400% means four cores saturated), and `cpu_of_machine` is the fraction of
    total capacity, which is what "how much is left for the other modules"
    actually means.
    """

    def __init__(self, procs: list[psutil.Process], interval: float = 0.5) -> None:
        self.procs = procs
        self.interval = interval
        self.samples: list[tuple[float, float]] = []   # (cpu_percent_of_one_core, rss_mb)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _tree(self) -> list[psutil.Process]:
        out: list[psutil.Process] = []
        for p in self.procs:
            try:
                out.append(p)
                out.extend(p.children(recursive=True))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return out

    def start(self) -> None:
        # cpu_percent() is meaningless on its first call — it needs a prior
        # reading to difference against. Prime every process before sampling.
        for p in self._tree():
            try:
                p.cpu_percent(None)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self._thread = threading.Thread(target=self._loop, name="sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            cpu = 0.0
            rss = 0.0
            for p in self._tree():
                try:
                    cpu += p.cpu_percent(None)
                    rss += p.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.samples.append((cpu, rss / (1024 * 1024)))
            self._stop.wait(self.interval)

    def summary(self) -> dict:
        if not self.samples:
            return {"cpu_of_one_core": 0.0, "cpu_of_machine": 0.0, "rss_mb": 0.0, "samples": 0}
        cpus = sorted(s[0] for s in self.samples)
        rss = [s[1] for s in self.samples]
        mean_cpu = sum(cpus) / len(cpus)
        return {
            "cpu_of_one_core": round(mean_cpu, 1),
            "cpu_of_machine": round(mean_cpu / CORES, 1),
            "cpu_p90_of_one_core": round(cpus[int(len(cpus) * 0.9)], 1),
            "rss_mb": round(sum(rss) / len(rss), 1),
            "rss_peak_mb": round(max(rss), 1),
            "samples": len(self.samples),
        }


# --------------------------------------------------------------------------- workload
class Workload:
    """Camera + analysis + HR worker. Identical in every non-attach mode."""

    def __init__(self, device: int, speech: bool, threads: int = 0) -> None:
        self.threads = threads
        self.cfg = get_config()
        self.shared = SharedState()
        self.logger = SessionLogger()
        self.camera = CameraCapture(device=device)
        self.analyzer = VideoAnalyzer(self.camera, self.shared, self.cfg)
        self.speech_pipeline = None
        self._want_speech = speech
        self._stop = threading.Event()

    def start(self) -> None:
        if self.threads:
            # OpenCV keeps its own pool, independent of the OMP_* env vars.
            import cv2

            cv2.setNumThreads(self.threads)
        self.camera.start()
        self.analyzer.start()
        threading.Thread(target=self._hr_loop, name="hr-worker", daemon=True).start()

        if self._want_speech:
            from cvem.speech.pipeline import SpeechPipeline

            self.speech_pipeline = SpeechPipeline(self.shared)
            self.speech_pipeline.start()

    def stop(self) -> None:
        self._stop.set()
        if self.speech_pipeline is not None:
            self.speech_pipeline.stop()
        self.analyzer.close()
        self.camera.stop()

    def counters(self) -> dict:
        """Monotonic totals. Difference two of these to average over a window."""
        return {
            "processed": self.analyzer.processed,
            "captured": self.camera.frame_count,
            "stages": {n: s.counters() for n, s in self.analyzer.stages.items()},
            "t": time.monotonic(),
        }

    def _hr_loop(self) -> None:
        stale = self.cfg.rppg.stale_seconds
        while not self._stop.wait(1.0):
            now = time.monotonic()
            with self.shared.lock:
                samples = list(self.shared.rgb_buffer)
                emotion = self.shared.latest_emotion
            if not samples or now - samples[-1].ts > stale:
                hr = rppg.HRResult(bpm=None, quality="unavailable", ts=now)
            else:
                hr = rppg.estimate_hr(samples)
            with self.shared.lock:
                self.shared.latest_hr = hr
                if hr.bpm is not None:
                    self.shared.hr_trend.append((hr.ts, hr.bpm))
            fresh = emotion and (now - emotion.ts) < 3.0
            self.logger.append(SessionRecord(
                ts=now,
                emotion=emotion.label if fresh else None,
                emotion_confidence=emotion.confidence if fresh else None,
                hr_bpm=hr.bpm, hr_quality=hr.quality,
            ))

    # -- what the shells display -------------------------------------------
    def tiles(self) -> list[tuple[str, str, str]]:
        """(title, value, sub) for each metric tile. Never raises, never empty."""
        now = time.monotonic()
        with self.shared.lock:
            hr = self.shared.latest_hr
            emotion = self.shared.latest_emotion
            speech = self.shared.latest_speech_emotion
            face = self.shared.face_detected

        fresh_e = emotion and (now - emotion.ts) < 3.0
        fresh_s = speech and (now - speech.ts) < self.cfg.speech.stale_seconds
        return [
            ("HEART RATE",
             f"{hr.bpm:.0f} bpm" if hr and hr.bpm is not None else "--- bpm",
             hr.quality if hr else "unavailable"),
            ("FACE EMOTION",
             emotion.label.upper() if fresh_e else "---",
             f"{emotion.confidence * 100:.0f}% conf" if fresh_e else "no signal"),
            ("SPEECH EMOTION",
             speech.label.upper() if fresh_s else "---",
             f"{speech.confidence * 100:.0f}% conf" if fresh_s else "mic off"),
            ("FACE", "YES" if face else "NO",
             f"{self.camera.fps:.1f} fps capture"),
            ("ANALYSIS", f"{self.analyzer.fps:.1f} fps",
             f"{self.analyzer.processed} frames"),
            ("SESSION", f"{self.logger.count()} rows",
             f"drops {self.camera.dropped_reads}"),
        ]


# --------------------------------------------------------------------------- shells
def run_headless(work: Workload, seconds: float, display_fps: float) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(0.1)
    return {"display_frames": 0, "paint_ms": 0.0}


def run_cv2(work: Workload, seconds: float, display_fps: float) -> dict:
    """One OpenCV window; the whole UI is a numpy canvas we paint.

    Paced to `display_fps`. Left unpaced, `waitKey(1)` spins the loop as fast as
    the CPU allows — an early run of this benchmark painted at 120 fps and made
    the shell look 35 % more expensive than Tk purely by doing six times the work.
    """
    import cv2
    import numpy as np

    W, H = 1000, 620
    BG = (24, 24, 24)
    PANEL = (38, 38, 38)
    VID = (12, 12, 12)
    TEXT = (235, 235, 235)
    DIM = (150, 150, 150)
    F = cv2.FONT_HERSHEY_SIMPLEX

    canvas = np.empty((H, W, 3), dtype=np.uint8)
    video_rect = (16, 16, 656, 512)     # x, y, w, h
    tile_x, tile_w, tile_h = 688, 296, 78

    painted = 0
    paint_ms = 0.0
    interval = 1.0 / display_fps
    next_paint = time.monotonic()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        t0 = time.perf_counter()
        canvas[:] = BG

        vx, vy, vw, vh = video_rect
        cv2.rectangle(canvas, (vx, vy), (vx + vw, vy + vh), VID, -1)
        frame = work.analyzer.display_frame()
        if frame is not None:
            img = cv2.resize(frame.image, (vw, vh))
            canvas[vy:vy + vh, vx:vx + vw] = img
        else:
            cv2.putText(canvas, "NO CAMERA", (vx + 16, vy + 32), F, 0.7, DIM, 2)

        for i, (title, value, sub) in enumerate(work.tiles()):
            ty = 16 + i * (tile_h + 8)
            cv2.rectangle(canvas, (tile_x, ty), (tile_x + tile_w, ty + tile_h), PANEL, -1)
            cv2.putText(canvas, title, (tile_x + 12, ty + 22), F, 0.45, DIM, 1)
            cv2.putText(canvas, value, (tile_x + 12, ty + 52), F, 0.8, TEXT, 2)
            cv2.putText(canvas, sub, (tile_x + 12, ty + 70), F, 0.4, DIM, 1)

        cv2.imshow("CVEM bench (cv2)", canvas)
        painted += 1
        paint_ms += (time.perf_counter() - t0) * 1000.0

        # waitKey both pumps the window's events and does the sleeping, so the
        # pacing costs nothing extra.
        next_paint += interval
        wait_ms = max(1, int((next_paint - time.monotonic()) * 1000))
        if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return {"display_frames": painted, "paint_ms": paint_ms / max(painted, 1)}


def run_tk(work: Workload, seconds: float, display_fps: float) -> dict:
    """A Tk window with real widgets, painting the same content."""
    import tkinter as tk
    from tkinter import ttk

    import cv2
    from PIL import Image, ImageTk

    BG = "#181818"
    PANEL = "#262626"
    TEXT = "#ebebeb"
    DIM = "#969696"

    root = tk.Tk()
    root.title("CVEM bench (tk)")
    root.configure(bg=BG)
    root.geometry("1000x620")

    body = tk.Frame(root, bg=BG)
    body.pack(fill="both", expand=True, padx=16, pady=16)

    video_label = tk.Label(body, bg="#0c0c0c", text="NO CAMERA", fg=DIM)
    video_label.grid(row=0, column=0, rowspan=6, sticky="nw")

    tiles: list[tuple[tk.Label, tk.Label, tk.Label]] = []
    for i in range(6):
        cell = tk.Frame(body, bg=PANEL, width=296, height=78)
        cell.grid(row=i, column=1, sticky="new", padx=(16, 0), pady=(0, 8))
        cell.grid_propagate(False)
        title = tk.Label(cell, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 8), anchor="w")
        value = tk.Label(cell, text="", bg=PANEL, fg=TEXT, font=("Segoe UI", 16, "bold"), anchor="w")
        sub = tk.Label(cell, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 8), anchor="w")
        title.pack(fill="x", padx=10, pady=(6, 0))
        value.pack(fill="x", padx=10)
        sub.pack(fill="x", padx=10)
        tiles.append((title, value, sub))

    # Representative controls — the thing the OpenCV shell cannot give for free.
    controls = tk.Frame(root, bg=BG)
    controls.pack(fill="x", padx=16, pady=(0, 12))
    ttk.Button(controls, text="Export").pack(side="left")
    ttk.Combobox(controls, values=["System default"], state="readonly", width=24).pack(side="left", padx=8)
    ttk.Checkbutton(controls, text="Listen").pack(side="left")

    state = {"painted": 0, "photo": None, "paint_ms": 0.0}
    interval = 1.0 / display_fps
    deadline = time.monotonic() + seconds

    def tick() -> None:
        if time.monotonic() >= deadline:
            root.quit()
            return
        t0 = time.perf_counter()

        frame = work.analyzer.display_frame()
        if frame is not None:
            rgb = cv2.cvtColor(cv2.resize(frame.image, (656, 512)), cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            video_label.configure(image=photo, text="")
            state["photo"] = photo      # Tk keeps only a weak reference
            state["painted"] += 1

        for (title, value, sub), (t, v, s) in zip(tiles, work.tiles()):
            title.configure(text=t)
            value.configure(text=v)
            sub.configure(text=s)

        elapsed = time.perf_counter() - t0
        state["paint_ms"] += elapsed * 1000.0
        # Subtract the work just done, so the rate is the target rather than
        # target-minus-work — otherwise Tk is unfairly paced slower than cv2.
        root.after(max(1, int((interval - elapsed) * 1000)), tick)

    root.after(0, tick)
    root.mainloop()
    root.destroy()
    return {
        "display_frames": state["painted"],
        "paint_ms": state["paint_ms"] / max(state["painted"], 1),
    }


# --------------------------------------------------------------------------- attach
def find_processes(matches: tuple[str, ...], exclude_pid: int) -> list[psutil.Process]:
    found = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if p.info["pid"] == exclude_pid:
            continue
        name = (p.info["name"] or "").lower()
        cmd = " ".join(p.info["cmdline"] or []).lower()
        if any(m in name or m in cmd for m in matches):
            found.append(p)
    return found


def run_attach(seconds: float, interval: float) -> dict:
    """Sample a running Streamlit app (server + browser) without touching it."""
    me = os.getpid()
    server = [p for p in find_processes(("streamlit",), me)]
    if not server:
        # `streamlit run` often shows as plain python.exe; fall back to any
        # python process whose command line mentions app.py.
        server = [p for p in find_processes(("app.py",), me)]
    browser = find_processes(BROWSER_MATCH, me)

    if not server:
        print("  ! no Streamlit process found. Start it with: streamlit run app.py")
        return {}

    print(f"  server processes: {[p.pid for p in server]}")
    print(f"  browser processes: {len(browser)} matched"
          f"{' (includes unrelated tabs — treat as an upper bound)' if len(browser) > 6 else ''}")

    s_sampler = ResourceSampler(server, interval)
    b_sampler = ResourceSampler(browser, interval) if browser else None
    s_sampler.start()
    if b_sampler:
        b_sampler.start()
    time.sleep(seconds)
    s_sampler.stop()
    if b_sampler:
        b_sampler.stop()

    # The server figure is the one that compares like-for-like with the other
    # modes: in every case it is the CPU of the Python process doing the vision
    # work. The browser figure cannot be attributed cleanly — process_iter sees
    # every tab the user has open, not just the dashboard — so it is reported
    # separately and never folded into the headline number.
    out = {"server": s_sampler.summary()}
    if b_sampler:
        out["browser"] = b_sampler.summary()
        out["browser"]["process_count"] = len(browser)
        out["browser"]["caveat"] = "all browser processes, not only the dashboard tab"
    return out


# --------------------------------------------------------------------------- driver
def measure_here(mode: str, args) -> dict:
    """Run one mode *in this process* and measure it. Called in the child."""
    if mode == "attach":
        return {"mode": mode, "resources": run_attach(args.seconds, args.interval)}

    work = Workload(args.device, args.speech, args.threads)
    try:
        work.start()
    except CameraError as e:
        return {"mode": mode, "error": str(e)}

    # Warm-up covers the MediaPipe and ONNX model loads, which are one-off and
    # would otherwise dominate the average.
    time.sleep(args.warmup)

    sampler = ResourceSampler([psutil.Process(os.getpid())], args.interval)
    before = work.counters()
    sampler.start()
    shell = {"headless": run_headless, "cv2": run_cv2, "tk": run_tk}[mode]
    extra = shell(work, args.seconds, args.display_fps)
    sampler.stop()
    after = work.counters()

    # Every rate below is a true average over the measurement window: counters
    # differenced across it, divided by the elapsed time actually observed.
    elapsed = after["t"] - before["t"]
    stage_ms = {}
    for name, (total_ms, runs) in after["stages"].items():
        prev_ms, prev_runs = before["stages"][name]
        d_runs = runs - prev_runs
        stage_ms[name] = round((total_ms - prev_ms) / d_runs, 2) if d_runs else 0.0

    result = {
        "mode": mode,
        "resources": sampler.summary(),
        "elapsed": round(elapsed, 2),
        "capture_fps": round((after["captured"] - before["captured"]) / elapsed, 1),
        "analysis_fps": round((after["processed"] - before["processed"]) / elapsed, 1),
        "display_fps": round(extra["display_frames"] / elapsed, 1),
        "display_fps_target": args.display_fps,
        "paint_ms": round(extra["paint_ms"], 2),
        "frames_processed": after["processed"] - before["processed"],
        "dropped_reads": work.camera.dropped_reads,
        "stage_ms": stage_ms,
    }
    work.stop()
    return result


def run_mode(mode: str, args) -> dict:
    """Run one mode in a fresh subprocess and collect its result.

    Isolation is not fussiness. Running several modes in one process leaves each
    one holding the previous mode's MediaPipe graph and XNNPACK thread pool, and
    a first attempt at this benchmark reported Tk using *less* CPU than the
    headless floor because of it.
    """
    # attach touches no models and starts no camera, so it needs no isolation.
    if args.in_child or mode == "attach":
        return measure_here(mode, args)

    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--mode", mode, "--in-child",
        "--seconds", str(args.seconds), "--warmup", str(args.warmup),
        "--interval", str(args.interval), "--device", str(args.device),
        "--display-fps", str(args.display_fps), "--threads", str(args.threads),
    ]
    if args.speech:
        cmd.append("--speech")

    import subprocess

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.seconds + args.warmup + 180)
    for line in proc.stdout.splitlines():
        if line.startswith(_RESULT_PREFIX):
            return json.loads(line[len(_RESULT_PREFIX):])
    return {
        "mode": mode,
        "error": f"child produced no result (exit {proc.returncode})",
        "stderr": proc.stderr[-500:],
    }


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def aggregate(runs: list[dict]) -> dict:
    """Median across rounds of one mode, keeping the spread visible."""
    ok = [r for r in runs if "error" not in r and r.get("resources")]
    if not ok:
        return runs[0]
    # attach results are nested per-tree (server/browser/combined), not flat.
    if "cpu_of_one_core" not in ok[0]["resources"]:
        return ok[0]

    cpus = [r["resources"]["cpu_of_one_core"] for r in ok]
    out = dict(ok[0])
    out["resources"] = dict(ok[0]["resources"])
    out["resources"]["cpu_of_one_core"] = round(_median(cpus), 1)
    out["resources"]["cpu_of_machine"] = round(_median(cpus) / CORES, 1)
    out["resources"]["rss_mb"] = round(_median([r["resources"]["rss_mb"] for r in ok]), 1)
    out["cpu_spread"] = [round(min(cpus), 1), round(max(cpus), 1)]
    out["rounds_ok"] = len(ok)
    for key in ("analysis_fps", "display_fps", "capture_fps", "paint_ms"):
        if key in ok[0]:
            out[key] = round(_median([r[key] for r in ok]), 1)
    out["stage_ms"] = {
        name: round(_median([r["stage_ms"][name] for r in ok if name in r.get("stage_ms", {})]), 2)
        for name in ok[0].get("stage_ms", {})
    }
    return out


def print_report(results: list[dict]) -> None:
    print("\n" + "=" * 78)
    print(f"CVEM UI benchmark — {CORES} logical cores")
    print("=" * 78)
    header = (f"{'mode':<12}{'CPU (1 core)':>14}{'CPU (machine)':>15}{'RAM MB':>10}"
              f"{'analysis':>10}{'display':>10}{'paint':>9}")
    print(header)
    print("-" * 78)
    for r in results:
        if "error" in r:
            print(f"{r['mode']:<12}  error: {r['error']}")
            continue
        res = r.get("resources", {})
        if "server" in res:      # attach mode
            for part in ("server", "browser"):
                if part not in res:
                    continue
                p = res[part]
                note = f"  ({p['process_count']} procs, all tabs)" if part == "browser" else ""
                print(f"{('streamlit:' + part):<12}{p['cpu_of_one_core']:>13.1f}%"
                      f"{p['cpu_of_machine']:>14.1f}%{p['rss_mb']:>10.1f}{'-':>10}{'-':>10}{'-':>9}{note}")
            continue
        if not res:
            continue
        spread = r.get("cpu_spread")
        tag = f"  [{spread[0]}-{spread[1]}%]" if spread and spread[0] != spread[1] else ""
        print(f"{r['mode']:<12}{res['cpu_of_one_core']:>13.1f}%{res['cpu_of_machine']:>14.1f}%"
              f"{res['rss_mb']:>10.1f}{r.get('analysis_fps', 0):>9.1f}f{r.get('display_fps', 0):>9.1f}f"
              f"{r.get('paint_ms', 0):>7.1f}ms{tag}")
    print("-" * 78)

    baseline = next((r for r in results if r["mode"] == "headless"), None)
    if baseline and baseline.get("resources"):
        floor = baseline["resources"]["cpu_of_one_core"]
        print(f"\nShell cost above the headless floor ({floor:.1f}% of one core):")
        for r in results:
            if r["mode"] in ("headless", "attach") or not r.get("resources"):
                continue
            delta = r["resources"]["cpu_of_one_core"] - floor
            print(f"    {r['mode']:<12}{delta:>+8.1f}% of one core"
                  f"   ({delta / CORES:+.1f}% of machine)")

    for r in results:
        if r.get("stage_ms"):
            print(f"\n{r['mode']} per-stage cost (mean ms/frame):")
            for name, ms in r["stage_ms"].items():
                print(f"    {name:<12}{ms:>8.2f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["headless", "cv2", "tk", "attach"], default="headless")
    ap.add_argument("--all", action="store_true", help="run headless, cv2 and tk in sequence")
    ap.add_argument("--seconds", type=float, default=30.0, help="measurement window per mode")
    ap.add_argument("--warmup", type=float, default=12.0, help="seconds to discard while models load")
    ap.add_argument("--interval", type=float, default=0.5, help="sampling interval")
    ap.add_argument("--device", type=int, default=0, help="camera index")
    ap.add_argument("--display-fps", type=float, default=30.0,
                    help="cap every shell to this repaint rate, so the comparison is like-for-like")
    ap.add_argument("--threads", type=int, default=0,
                    help="cap the native thread pools (OpenMP/OpenCV) to N. 0 leaves them alone. "
                         "MediaPipe and ONNX parallelise internally, which is where the CPU "
                         "actually goes — far more than the UI shell does")
    ap.add_argument("--speech", action="store_true", help="also run the speech pipeline")
    ap.add_argument("--json", type=str, default=None, help="write raw results to this path")
    ap.add_argument("--rounds", type=int, default=1,
                    help="repeat the whole set N times round-robin and take the median, "
                         "which cancels the thermal drift that makes a single pass unreliable")
    ap.add_argument("--in-child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.in_child:
        # One mode, measured in this process; the parent reads the tagged line.
        print(_RESULT_PREFIX + json.dumps(measure_here(args.mode, args)))
        return

    modes = ["headless", "cv2", "tk"] if args.all else [args.mode]

    # Round-robin rather than all-rounds-of-one-mode-then-the-next: the CPU cools
    # and throttles over a multi-minute run, and grouping by mode would charge
    # that drift entirely to whichever mode ran last.
    rounds: list[list[dict]] = []
    for r in range(args.rounds):
        this_round = []
        for mode in modes:
            print(f"  round {r + 1}/{args.rounds}  {mode} ...", flush=True)
            this_round.append(run_mode(mode, args))
        rounds.append(this_round)

    results = [aggregate([rd[i] for rd in rounds]) for i in range(len(modes))]
    print_report(results)

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"cores": CORES, "rounds": rounds, "median": results}, f, indent=2)
        print(f"\nraw results -> {args.json}")


if __name__ == "__main__":
    main()
