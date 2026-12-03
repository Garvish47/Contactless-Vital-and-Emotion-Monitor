# UI benchmark — why the dashboard was rewritten

Measured 3 August 2026 on the project machine (i5-11320H, 4 cores / 8 threads,
Windows 11, Python 3.13.5, OpenCV 5.0.0). Reproduce with `scripts/bench_ui.py`.

The question was narrow: the Streamlit dashboard was consuming CPU the other
modules needed, and its camera feed accumulated visible latency the longer it
ran. Was the cost in the widget layer, or somewhere else?

---

## 1. The widget layer was never the problem

Three rounds, round-robin, median reported, each mode in its own process, both
shells paced to exactly 30 fps display:

| shell | CPU (1 core) | CPU (machine) | RAM | analysis | display | paint/frame |
|---|---|---|---|---|---|---|
| headless (no UI at all) | 203.4 % | 25.4 % | 448 MB | 29.3 fps | — | — |
| OpenCV window | 218.0 % | 27.2 % | 461 MB | 29.5 fps | 29.9 fps | 6.1 ms |
| Tk window | 208.5 % | 26.1 % | 462 MB | 30.0 fps | 29.8 fps | 7.7 ms |

The analysis floor is ~2 cores. Both shells add single digits of one core on top,
and the two are **not separable**: headless alone ranged 168 %→227 % across three
rounds of identical work, and Tk measured *lower* than OpenCV while doing a
provably more expensive paint. The only cleanly-measured difference is paint
cost — 6.1 ms vs 7.7 ms, which at 30 fps is ~5 % of one core, **0.6 % of the
machine**.

**Conclusion: pick the shell on functionality, not cost.** Tk was chosen because
it has real widgets, and the control set is expected to grow with each module.

### Measurement mistakes worth recording

Three earlier versions of this benchmark produced confident, wrong answers:

1. **Unpaced display.** `cv2.waitKey(1)` spun the OpenCV loop at 120 fps against
   Tk's 19.7, making OpenCV look 35 % more expensive purely by doing six times
   the work. Both are now capped to the same rate.
2. **Snapshot metrics.** `fps` and `stage_ms` read from rolling deques, so
   sampling them once at the end reported the last two seconds, not the run.
   Landmarks appeared to swing 5→20 ms between modes. Now differenced from
   cumulative counters across the measurement window.
3. **Shared process.** All modes ran in one process, so each inherited the
   previous mode's MediaPipe graph and XNNPACK thread pool (RSS climbing
   449→474→483 MB). This is what made Tk appear to use *less* CPU than the
   headless floor. Each mode now runs in a fresh subprocess.

All figures here are also inflated by background load — the machine was not
idle during measurement. Per-process deltas survive that; absolute values do not.

---

## 2. Where the cost actually was

| | CPU (1 core) | CPU (machine) | RAM |
|---|---|---|---|
| Streamlit server (video live) | 96.3 % | 12.0 % | **2,563 MB** |
| New pipeline (Tk) | 208.5 % | 26.1 % | **462 MB** |

Streamlit's server used *half* the CPU — because it was not keeping up.
`streamlit-webrtc` with `async_processing=True` hands frames to the callback
through an unbounded queue. When landmarks + emotion cannot finish inside a frame
interval, frames are not dropped, they **stack**, and the delay grows for as long
as the page is open. Low CPU plus growing latency is the signature of a backlog,
not of efficiency.

Every frame also crossed four codec operations — browser VP8 encode → aiortc
decode → callback → re-encode → browser decode — to travel between two processes
on the same machine, plus a browser process (measured at 180 % of one core across
48 processes, though that figure includes unrelated tabs and is an upper bound).

`cvem/capture.py` removes the queue entirely: the capture thread keeps only the
**newest** frame and overwrites the previous one, so a slow consumer skips frames
rather than falling behind. Latency is bounded at one frame by construction. This
is the same drop-on-backlog rule `cvem/speech/pipeline.py` already applied to
audio windows.

---

## 3. The camera backend, which mattered more than the UI

`CameraCapture` originally preferred `CAP_DSHOW`, chosen because it reached its
first frame in 47 ms against MSMF's ~250 ms. That measured the wrong thing.
Measured later the same afternoon, raw OpenCV with no CVEM code involved:

| backend | sustained | `read()` median | `CAP_PROP_FPS` | `CAP_PROP_BUFFERSIZE` |
|---|---|---|---|---|
| DSHOW | **1.0 fps** | **1011.6 ms** | -1 | **-1 — ignored** |
| MSMF | **29.8 fps** | 31.3 ms | 30.0 | **1 — honoured** |

Two findings, the second more serious than the first:

- DirectShow settled into 1 fps on this machine, having earlier probed fine.
- **DirectShow accepts `CAP_PROP_BUFFERSIZE` and silently ignores it.** Since
  that property is what bounds latency to one frame, the module's central
  guarantee was not actually in force under the backend it preferred.

The order is now MSMF first, and — because a hardcoded preference is a guess
about someone else's driver stack that was wrong on the machine it was written
on within a single afternoon — `_open()` now **validates** each backend: it
measures the delivered rate and rejects anything under 10 fps, falling through to
the next. The winning backend and whether the buffer cap took effect are both
shown in the Camera tile, so a silent fallback is visible.

---

## 4. Display rate

Tk cannot reach 30 fps here, so the UI does not claim to. Per paint:

| step | ms |
|---|---|
| `PhotoImage.paste` into the existing buffer | 5.30 |
| `Image.fromarray` | 1.20 |
| Tk `update` | 1.11 |
| `cv2.cvtColor` BGR→RGB | 0.28 |
| **total** | **7.90** |

Rebuilding the `PhotoImage` each frame instead of pasting into it costs
**28.26 ms** — 3.5× more — so the buffer is reused.

Tk's `after()` on Windows fires a 25 ms request at **31.1 ms** mean. 7.9 + 31.1
already exceeds a 33 ms frame budget before any GIL contention with the analyzer
thread. `theme.VIDEO_FPS` is therefore 20, with a live slider in the Tuning row.

**Analysis is unaffected by this** — it runs at the full camera rate on its own
thread, so the metrics and the session log see every frame regardless of how
often the picture is repainted.

---

## 5. Reproducing

```bash
python scripts/bench_ui.py --all --rounds 3 --seconds 20    # the three local shells
python scripts/bench_ui.py --mode tk --threads 1            # with native pools capped
python scripts/bench_ui.py --mode attach --seconds 30       # a running Streamlit app
```

`--rounds` runs round-robin and takes the median; grouping by mode instead would
charge all thermal drift to whichever mode ran last. `attach` reports the server
and browser trees separately and never folds them into one number, because
`process_iter` cannot tell the dashboard's tab from any other.
