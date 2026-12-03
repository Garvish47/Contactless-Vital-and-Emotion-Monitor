# CVEM Camera Module — Minimum Architecture

**Purpose of this doc:** pin *only* the decisions that are expensive to change later. Everything here is justified by concrete rework-prevention. No exhaustive design — we iterate on working software after Slice 0.

The two things that genuinely cause rework if gotten wrong:
1. **The data contracts** between stages (everything depends on them).
2. **The streamlit-webrtc threading hand-off** (the documented gotcha — wrong from the start = a rewrite).

This doc fixes both, then gets out of the way.

---

## 1. Process / Thread Model

streamlit-webrtc runs the per-frame callback in a **forked background thread**. You cannot call `st.*` from it, and its locals don't reach the main script. So:

```
┌────────────────────────────────────────────────────────────┐
│ Main Streamlit thread (the script)                          │
│  • reads SharedState under a lock                           │
│  • renders metric widgets + HR trend chart                  │
│  • auto-reruns ~1 Hz (st_autorefresh)                       │
└───────────────▲────────────────────────────────────────────┘
                │ reads (lock)
        ┌───────┴────────┐  SharedState (lock-guarded)
        │  latest emotion │  latest HR + quality │ HR trend deque
        └───────▲────────┘
                │ writes (lock)
┌───────────────┴────────────────────────────────────────────┐
│ video_frame_callback  (forked thread, per frame, ~24 fps)   │
│  • MediaPipe Face Landmarker → landmarks/ROI                │
│  • emotion model  (THROTTLED ~5 Hz, not every frame)        │
│  • append ROI mean-RGB sample to rgb_buffer (thread-safe)   │
│  • draw light overlay; return frame for browser             │
└───────────────┬────────────────────────────────────────────┘
                │ appends RGB samples
┌───────────────▼────────────────────────────────────────────┐
│ HR worker  (separate thread, wakes ~1 Hz)                   │
│  • read rgb_buffer window → POS/CHROM → bandpass → FFT peak │
│  • compute quality gate → write HR+quality to SharedState   │
└────────────────────────────────────────────────────────────┘
```

**Rework-prevention rationale:**
- **One camera, opened once** by streamlit-webrtc; both emotion and rPPG consume the *same* frames. Opening the camera twice is a classic rewrite trigger — avoided by design.
- **Emotion is throttled** (~5 Hz), not run every frame — keeps the callback under frame budget on CPU. Decoupling its rate now means no refactor when it turns out EfficientNet-B0 can't hit 24 Hz.
- **HR is a separate ~1 Hz worker** reading a buffer, never inline per-frame — matches the windowed nature of rPPG and keeps the callback light.
- **All cross-thread state goes through one `SharedState` behind one lock.** Single, obvious synchronization point.

---

## 2. Data Contracts (the load-bearing decision)

Plain dataclasses, defined once in `cvem/contracts.py`. Every module produces/consumes these; nothing else crosses module boundaries.

```python
@dataclass
class EmotionResult:
    label: str                # "neutral" | "happy" | "sad" | "angry" | "surprised" | "fearful"
    confidence: float         # 0..1
    ts: float                 # epoch seconds

@dataclass
class HRResult:
    bpm: float | None         # None when unavailable
    quality: str              # "good" | "weak" | "unavailable"
    ts: float

@dataclass
class RGBSample:
    ts: float
    r: float; g: float; b: float   # spatial-mean of the rPPG ROI for one frame

@dataclass
class SessionRecord:            # one logged row
    ts: float
    emotion: str | None
    emotion_confidence: float | None
    hr_bpm: float | None
    hr_quality: str
```

**SharedState** (the only thing the dashboard reads):
```python
class SharedState:
    lock: threading.Lock
    latest_emotion: EmotionResult | None
    latest_hr: HRResult | None
    hr_trend: deque[tuple[float, float]]   # (ts, bpm), bounded
```

If these stay stable, modules can be rewritten independently. That is the whole point of writing them down.

---

## 3. Module Layout

```
CVEM/
├── app.py                  # streamlit-webrtc entry point (dashboard + callback wiring)
├── requirements.txt
├── config.yaml             # optional; defaults baked in for MVP
├── cvem/
│   ├── contracts.py        # the dataclasses above  (Slice 0)
│   ├── state.py            # SharedState + lock      (Slice 0)
│   ├── landmarks.py        # MediaPipe wrapper → landmarks/ROI  (Slice 1)
│   ├── emotion.py          # EmotiEffLib wrapper → EmotionResult (Slice 2)
│   ├── rppg.py             # ROI RGB buffer + POS/CHROM → HRResult (Slice 3)  ← custom core
│   ├── quality.py          # SQI / motion gate (Slice 3)
│   └── core/               # modality-agnostic infra (config.py, logger.py)
└── docs/
```

> **Superseded in part.** `config.py` and `logger.py` moved to `cvem/core/` when the speech
> module landed — they are shared by every modality, not owned by the camera. `contracts.py` and
> `state.py` deliberately stayed put. Cross-modality interfaces are pinned separately in
> [fusion_contract.md](fusion_contract.md); this document remains authoritative for the camera
> threading model.

Each module exposes one small function/class returning a contract type. Wrappers stay thin; `rppg.py`+`quality.py` are the only substantial custom code.

---

## 4. rPPG Buffering (fixes the one real algorithm risk early)

- `rgb_buffer`: thread-safe bounded deque, length = `window_seconds * fps` (e.g. 10 s × 24 ≈ 240).
- HR worker every ~1 s: take the window → detrend → bandpass 0.7–4.0 Hz → POS (primary) / CHROM (alt) → FFT/Welch peak → BPM → temporal smoothing.
- Quality gate from peak prominence + landmark/head-pose motion → `good/weak/unavailable`.
- Below a fill threshold or under high motion → `bpm=None, quality="unavailable"`.

This is fixed now because the window/threading contract (not the exact filter constants) is what's expensive to change. Constants are tuning, done against live software.

---

## 5. Build Slices (working software at every step)

| Slice | Delivers (demoable) | New code |
|---|---|---|
| **0 — Walking skeleton** | `requirements.txt` installs cleanly; `streamlit run app.py` shows the **live webcam in the browser** + empty metric panel. Proves the hardest infra (WebRTC + threading + deps) before any ML. | `app.py`, `contracts.py`, `state.py` |
| **1 — Landmarks** | Face mesh / ROI box overlaid on the live video. | `landmarks.py` |
| **2 — Emotion** | Live emotion label + confidence in the panel. | `emotion.py` |
| **3 — Heart rate** | Live HR (BPM) + quality state + trend chart. | `rppg.py`, `quality.py` |
| **4 — Logging** | Session JSON written + export button. | `logger.py` |

Slice 0 is the only step that must precede feature work — it de-risks the dependency stack and the threading model, which are the two things that could force a rewrite. Slices 1–4 are pure addition; each is independently testable in front of a real camera.

---

## 6. What we deliberately are NOT specifying yet

- Exact filter constants, smoothing windows, emotion-label smoothing — **tuned against live software**, not on paper.
- Config schema details — defaults hardcoded for MVP (C9 is optional).
- Alerting, respiration, fusion — post-MVP / later phases.
- Error-handling polish beyond "don't crash on no-face / camera-loss."

These are intentionally left to iteration because writing them down now would not reduce risk — it would only delay the first working build.
