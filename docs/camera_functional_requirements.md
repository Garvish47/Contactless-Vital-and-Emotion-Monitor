# CVEM — Camera-Centric Module

## Functional Requirements & Architecture Direction (v1)

**Scope of this document:** the *camera-only* version of CVEM — everything achievable from a **single webcam**, with **no radar and no microphone**. This is the lowest-risk, zero-extra-hardware entry point: one sensor yields both a **vital sign** (heart rate via rPPG) and **affect** (facial emotion).

**Status:** requirements + reuse strategy only. **No implementation in this document.**

**Guiding principle:** *compose mature open-source projects; write the minimum glue; build custom only where reuse genuinely doesn't fit.* All OSS status below was verified as of **2026-06-22**.

---

## 1. Core User-Facing Capabilities

From the user's perspective, the camera module must:

1. **Show a live webcam view** of the subject with light on-screen overlays (face mesh / ROI box).
2. **Display the subject's facial emotion** in real time (label + confidence), e.g. neutral / happy / sad / angry / surprised / fearful.
3. **Display an estimated heart rate** (BPM) derived contactlessly from the face, with a **source/quality indicator** so the user knows when to trust it.
4. **Show whether the signal is reliable** — a clear "good / weak / unavailable" state for HR (rPPG is fragile under motion/poor light).
5. **Run entirely locally** — nothing leaves the machine; the user can trust it is private.
6. **Log a session** and let the user export it (timestamped JSON) for later review.
7. *(Optional)* **Alert** when HR or a sustained negative-affect condition crosses a configurable threshold.

Everything else (radar HR/BR, speech emotion, cross-modal fusion) is **explicitly out of scope** for this camera phase and returns in later phases.

---

## 2. Minimum Viable Feature Set (MVP)

The MVP is the smallest build that is honestly demonstrable end-to-end:

> **Live webcam → face landmarks → (a) facial emotion label + (b) rPPG heart-rate estimate with a quality gate → live local dashboard → JSON session log.**

That's it. If a subject sits in decent light and the dashboard shows their emotion updating and their heart rate rising after light exercise — with a quality indicator — the MVP is met. BR, alerting, config UI, and fusion are **post-MVP**.

---

## 3. Essential vs. Optional (at a glance)

| Capability | MVP? | Priority |
|---|---|---|
| C1 Webcam capture & frame pipeline | ✅ Essential | Critical |
| C2 Face detection + landmarks (+blendshapes, head pose) | ✅ Essential | Critical |
| C3 Facial emotion recognition | ✅ Essential | High |
| C4 rPPG heart-rate estimation | ✅ Essential | High |
| C5 HR signal-quality / validity gating | ✅ Essential (minimal form) | High |
| C7 Live local dashboard | ✅ Essential | High |
| C8 Session logging (JSON export) | ✅ Essential (simple form) | Medium |
| C9 Configuration management | ◻ Optional (hardcode defaults for MVP) | Medium |
| C6 Respiration rate from camera | ◻ Post-MVP / stretch | Low |
| C10 Threshold alerting | ✅ Built 2 Dec 2026 (`cvem/alerts.py`) | Low |
| C11 Cross-modal emotion fusion/agreement | ⛔ Deferred (needs speech modality) | N/A this phase |

---

## 4. Inputs, Outputs, Workflows

### 4.1 Inputs
- **Primary:** live webcam stream (UVC USB or integrated), target ≥ 24 fps, ≥ 640×480, RGB.
- **Config (optional):** YAML with fps target, rPPG window length, bandpass cutoffs, quality threshold, alert thresholds.
- **Environmental assumptions (for valid output):** single cooperative subject, seated, facing camera, reasonably even lighting, limited motion.

### 4.2 Outputs
- **On-screen (live):** video with face-mesh/ROI overlay; emotion label + confidence; HR (BPM) + quality state; rolling HR trend chart.
- **Persisted:** per-session JSON log — timestamped records of `{emotion, emotion_confidence, hr_bpm, hr_quality}` plus session metadata. No raw video/audio is stored (privacy).

### 4.3 Primary workflow (happy path)
```
1. User launches the camera app.
2. App opens the webcam; MediaPipe begins detecting the face.
3. Per frame:
     a. Extract landmarks (+ blendshapes / head pose).
     b. Emotion model → emotion label + confidence.
     c. rPPG: sample ROI RGB → sliding-window buffer.
4. Every ~1 s:
     a. rPPG window → POS/CHROM → bandpass → FFT peak → HR (BPM).
     b. Compute HR signal-quality index → gate (good/weak/unavailable).
5. Dashboard updates: video overlay + emotion + HR + quality + trend chart.
6. Logger appends a timestamped record.
7. On stop: session JSON is finalised / exportable.
```

### 4.4 Degraded / exception flows
- **No face detected** → hold last emotion with decay; HR marked `unavailable`; dashboard shows "no subject".
- **Excessive motion / poor light** → HR quality drops to `weak`/`unavailable`; emotion may continue (more motion-robust than rPPG).
- **Camera lost** → dashboard shows "camera disconnected"; pipeline keeps running, recovers on reconnect (NFR: graceful degradation).

---

## 5. Hardware & Software Assumptions

**Hardware**
- Standard laptop (4+ cores, Ubuntu 22.04), **the committed target** per the de-scoped SRS.
- One UVC webcam (integrated or USB; existing — no procurement).
- No GPU required; everything must run real-time on CPU.

**Software**
- Python 3.10+ in a `venv`.
- All dependencies permissively licensed (MIT / Apache-2.0 / BSD). **GPL and usage-restricted (RAIL) projects are avoided** so the capstone code stays unencumbered — this rules out pyVHR (GPL-3.0) and rPPG-Toolbox (RAIL) as *dependencies* (they remain usable as offline references).

---

## 6. Non-Functional Constraints

| Type | Constraint |
|---|---|
| **Performance** | Pipeline sustains ≥ 24 fps video; MediaPipe ≤ ~35 ms/frame on CPU; dashboard refresh ≤ 1 s. |
| **Latency (vitals)** | HR is a **windowed estimate** — it stabilises within ≤ ~15 s of a steady signal. This is *separate* from UI refresh latency and must be presented as such (a deliberate fix to v1.0's conflated 500 ms budget). |
| **Reliability** | Runs ≥ 1 hour without restart; no crash on sensor loss (graceful degradation). |
| **Privacy** | No network transmission of any kind; no raw video/audio persisted; only derived metrics logged locally. Hard constraint, not a toggle. |
| **Resourcing** | ≤ ~85% CPU on 4 cores; ≤ ~3 GB RAM. |
| **Honesty** | HR/emotion are **research/educational, trend-level** outputs — explicitly **not** medical-grade. No ±BPM accuracy claim (per the qualitative-validation decision). |
| **Deployment** | Single command launch on the laptop; local-only. Browser-based dashboard acceptable (localhost). |

---

## 7. Capability Cards — Reuse Analysis

For each capability: *Can OSS solve it? Which project(s)? How much glue? In the MVP?*

> **Verified OSS-status legend** (as of 2026-06-22): ✅ actively maintained · ⚠️ usable but stale/solo · ⛔ avoid as a dependency.

---

### C1 — Webcam Capture & Frame Pipeline
- **OSS solves it?** Yes, fully.
- **Project:** **OpenCV** (`opencv-python` 4.13.x, ✅ Apache-2.0). `cv2.VideoCapture` + frame ops. *(If the dashboard is streamlit-webrtc, capture is handled by the browser/WebRTC layer instead.)*
- **Glue:** Minimal — capture loop + frame fan-out to the two consumers (emotion + rPPG) so the camera opens once. ~30–50 lines.
- **MVP:** ✅ Yes.

### C2 — Face Detection + Landmarks + Blendshapes + Head Pose
- **OSS solves it?** Yes, fully — this is a solved problem.
- **Project:** **MediaPipe Face Landmarker** (`mediapipe` 0.10.35, ✅ Apache-2.0, Google AI Edge). Gives **478 landmarks + 52 blendshapes + 4×4 head-pose matrix**, ~30 fps on CPU.
- **Glue:** ~15 lines (model setup + per-frame `detect_for_video`). It also supplies the **ROI** that C4 (rPPG) needs and the **blendshapes** that are a lightweight emotion option for C3.
- **MVP:** ✅ Yes. This is the shared ML engine for the whole module.

### C3 — Facial Emotion Recognition
- **OSS solves it?** Yes.
- **Projects (ranked):**
  1. **EmotiEffLib** (`emotiefflib`, ✅ Apache-2.0, v1.1.1 Sep 2025) — *the actively maintained successor to HSEmotion*, same author (Savchenko). EfficientNet-B0 ONNX, ~14–30 MB, tens of ms/frame on CPU, no TensorFlow. **Recommended primary.**
  2. **MediaPipe blendshapes → scikit-learn SVM** — *lightest possible*; reuses C2's 52 blendshapes, no extra DL framework, but you must train the small mapping yourself. Strong fallback / interpretability option.
  3. DeepFace (✅ but heavy TensorFlow), Py-Feat (⚠️ no release since Jun 2024, heaviest, gives Action Units), FER (✅ revived Oct 2025, TF/Keras) — only if you specifically want their extras (age/gender, AUs).
- **Glue:** ~30–60 lines to wrap EmotiEffLib around the MediaPipe face crop + smooth/label.
- **MVP:** ✅ Yes (EmotiEffLib).

### C4 — rPPG Heart-Rate Estimation  ← *the one unavoidable custom piece*
- **OSS solves it cleanly?** **No — not as a drop-in real-time dependency.** The mature toolkits are **offline/benchmark** frameworks with heavy, version-pinned deps and restrictive licenses: **pyVHR** (⛔ GPL-3.0, PyTorch/CUDA, dormant) and **rPPG-Toolbox** (⛔ RAIL license, PyTorch, train/test only — no live mode).
- **What to actually do:** **Implement POS (Wang 2017) + optionally CHROM (de Haan 2013) from scratch over the MediaPipe forehead/cheek ROI.** The core projection math is ~15–20 lines; the full pipeline (ROI mean-RGB → detrend → bandpass 0.7–4 Hz → POS/CHROM → FFT/Welch peak → BPM + smoothing) is **~150–250 lines**.
- **Reuse as reference/fallback (MIT):** **`yarppg`** (✅ MIT, MediaPipe-based, `process_frame()`-per-frame design — cleanly embeddable) and **`advanced-rppg`** (✅ MIT, POS/CHROM/GREEN + real-time GUI). Keep one installed as a **sanity-check oracle** against your own numbers.
- **Glue/custom:** **~150–250 lines of genuinely custom code** — the highest-effort item in the module, and the right place to spend it (full control over latency/windowing, no license baggage, defensible/explainable for the viva).
- **MVP:** ✅ Yes.

### C5 — HR Signal-Quality / Validity Gating
- **OSS solves it?** Partially — quality indices live *inside* the rPPG libraries, not as standalone packages.
- **Approach:** Custom, small — derive an SQI from spectral peak prominence + motion (landmark jitter / head-pose delta) to label HR `good / weak / unavailable`.
- **Glue/custom:** ~40–80 lines, reusing SciPy. Borrow the SQI idea from `yarppg`/`advanced-rppg`.
- **MVP:** ✅ Yes (minimal form) — without it, the HR number is dishonest.

### C6 — Respiration Rate from Camera
- **OSS solves it?** Weakly; no clean maintained real-time package.
- **Approach:** Custom — track chest/shoulder vertical motion (optical flow or pose) or low-frequency rPPG modulation → 0.1–0.5 Hz band.
- **Glue/custom:** Moderate (~100+ lines), motion-sensitive and noisy.
- **MVP:** ◻ **No** — post-MVP / stretch. (Radar is the intended BR source later.)

### C7 — Live Local Dashboard
- **OSS solves it?** Yes.
- **Projects (ranked for *this* video+charts use case):**
  1. **streamlit-webrtc** (✅ MIT, 0.72.2 Jun 2026) — **least code** for browser webcam + per-frame overlays + sidebar live charts, pure Python. **One gotcha:** the frame callback runs in a forked thread → push metrics to the main script via a `threading.Lock`-guarded container/queue for the charts. On localhost, the usual WebRTC STUN/HTTPS friction disappears. **Recommended for MVP.**
  2. **Gradio + FastRTC** (✅ Apache-2.0/MIT; *most institutionally maintained* — Hugging Face) — easy video streaming, but per-frame-synced charts aren't a first-class pattern. Best "low bus-factor" choice if maintenance risk worries you.
  3. **OpenCV desktop window** (✅) — fewest lines for video+overlays, **but no charts** (hand-render the trend). Good fallback if the web layer becomes a hassle.
  4. **Flask + SocketIO + Chart.js** (✅) — full control, **most code** (MJPEG route + HTML/JS/SocketIO both ends). This was the v1.0 SRS choice; flag the trade-off — it's the heaviest path.
- **Glue:** streamlit-webrtc ≈ tens of lines (complexity is the threading model, not volume).
- **MVP:** ✅ Yes (streamlit-webrtc). *Note: this diverges from the SRS's Flask commitment — see §9.*

### C8 — Session Logging (JSON Export)
- **OSS solves it?** Yes — stdlib suffices.
- **Project:** Python `json` / `logging` (stdlib). Optionally SQLite (stdlib) later.
- **Glue:** ~50–100 lines (record schema + rolling buffer + export).
- **MVP:** ✅ Yes (simple form).

### C9 — Configuration Management
- **OSS solves it?** Yes — `PyYAML` + `pydantic` or a `dataclass`.
- **Glue:** ~30–60 lines.
- **MVP:** ◻ Optional — hardcode sensible defaults for the MVP; add config when thresholds need tuning.

### C10 — Threshold Alerting
- **OSS solves it?** No need — trivial custom logic.
- **Glue:** ~30 lines (debounced threshold checks → dashboard banner).
- **MVP:** ◻ Post-MVP. **Built 2 Dec 2026** as `cvem/alerts.py` (debounced both ways; strip over the video). See `README.md` and `DEVELOPMENT_MEMORY.md`.

### C11 — Cross-Modal Emotion Fusion / Agreement
- **Status:** ⛔ **Deferred.** In a camera-only build there is a single emotion modality (face), so there is nothing to fuse yet. The rule-based face↔speech agreement logic from the SRS returns when the **speech** module is added. *(Head-pose/engagement could optionally enrich the facial signal now, but that is not fusion.)*
- **MVP:** No.

---

## 8. Where Custom Code Is Truly Unavoidable

Composing OSS covers most of the module. Genuinely custom work is confined to:

1. **rPPG core pipeline (C4)** — ~150–250 lines. No maintained, permissively-licensed, real-time drop-in exists; the math is small and owning it is an asset.
2. **HR signal-quality gating (C5)** — ~40–80 lines. Needed for honesty; not packaged standalone.
3. **Orchestration glue** — the per-frame loop, the one-camera fan-out to emotion+rPPG, the thread-safe hand-off to the dashboard, and the logger. This is "wiring," not algorithms — a few hundred lines total.
4. *(Later)* respiration (C6) and config/alerting (C9/C10) — small, deferrable.

Everything else (capture, landmarks, emotion, dashboard) is **reuse with thin wrappers**.

---

## 9. Recommended Stack & One Open Decision

**Proposed camera-module stack (all ✅ maintained, all permissive):**

| Concern | Choice | License |
|---|---|---|
| Capture / frame ops | OpenCV | Apache-2.0 |
| Landmarks / blendshapes / head pose | MediaPipe Face Landmarker | Apache-2.0 |
| Facial emotion | EmotiEffLib (ONNX) | Apache-2.0 |
| rPPG HR | **custom POS/CHROM** (yarppg / advanced-rppg as reference) | MIT (refs) |
| Quality gating | custom (SciPy) | — |
| Dashboard | streamlit-webrtc | MIT |
| Logging / config | stdlib `json`/`logging`, PyYAML | PSF/MIT |

**One decision to confirm before the architecture spec:** the dashboard.
- **Path A — streamlit-webrtc** (my recommendation): least code, fastest to a live video+charts MVP, but **diverges from the SRS's committed Flask-SocketIO + Chart.js stack**, and carries a solo-maintainer + WebRTC-threading caveat.
- **Path B — Flask-SocketIO + Chart.js** (SRS-consistent): more code (MJPEG video route + hand-written frontend), but keeps the document trail consistent and gives total control.

I'll default to **Path A** for MVP speed unless you'd rather stay aligned with the SRS (Path B). I'll raise this as the first question when we move to the architecture/design step.

---

## 10. Out of Scope (this phase)

- mmWave radar HR/BR (returns as the primary vital source later).
- Speech capture / speech-emotion (returns as the second affect modality).
- Cross-modal fusion (needs ≥ 2 modalities).
- Any cloud, network, or remote-storage feature.
- Clinical-grade accuracy / medical claims.
```
