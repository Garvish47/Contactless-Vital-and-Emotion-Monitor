# CVEM — Contactless Vital & Emotion Monitor (Camera Module)

Contactless **heart rate** (remote photoplethysmography) and **facial emotion** from a single webcam, shown on a live local dashboard. Runs entirely on a laptop — **nothing leaves the machine**.

This is the camera-centric phase of the broader CVEM capstone (later phases add mmWave-radar vitals and speech-emotion). It is a privacy-preserving, zero-extra-hardware MVP: one ordinary webcam yields both a vital sign and an affect estimate.

> **Not a medical device.** Heart rate and emotion here are research/educational, trend-level signals — not calibrated or clinical measurements.

---

## What it does

- 🎥 **Live webcam** in the browser with on-frame overlays (478-point face mesh + forehead ROI).
- 😀 **Facial emotion** — label + confidence, updated ~5 Hz (EmotiEffLib EfficientNet-B0, ONNX, CPU).
- ❤️ **Heart rate (rPPG)** — BPM estimated from subtle facial colour changes, with a **good / weak / unavailable** quality gate and a live **trend chart**.
- 📝 **Session logging** — one metrics row per second, exportable as JSON. **No video or audio is ever stored.**
- 🔒 **Fully local** — no network calls, no cloud, no telemetry.

---

## How it works

```
                         ┌────────── webcam (cv2.VideoCapture, newest-frame) ──────┐
                         │                                                          │
   per frame (~30 fps)   ▼                                                          │
   ┌──────────────────────────────────────────┐                                    │
   │ MediaPipe Face Landmarker                 │  478 landmarks → face bbox + ROI   │
   └───────────┬───────────────────┬───────────┘                                    │
               │ face crop         │ forehead ROI mean-RGB                          │
               ▼ (~5 Hz)           ▼ (every frame)                                  │
   ┌───────────────────┐   ┌──────────────────────┐                                 │
   │ EmotiEffLib (ONNX)│   │ rgb_buffer (deque)    │                                 │
   │ → emotion+conf    │   └──────────┬────────────┘                                 │
   └─────────┬─────────┘              │                                              │
             │            ┌───────────▼───────────────┐  ~1 Hz background worker     │
             │            │ rPPG: POS → bandpass →     │                             │
             │            │ Welch peak → BPM + quality │                             │
             │            └───────────┬───────────────┘                             │
             ▼                        ▼                                              │
        ┌─────────────────────────────────────────────┐    ┌──────────────────────┐ │
        │ SharedState (single lock-guarded hand-off)   │───▶│ Dashboard panel      │◀┘
        └──────────────────────┬──────────────────────┘    │ HR · emotion · chart │
                               ▼                            │ export JSON          │
                     ┌──────────────────┐                   └──────────────────────┘
                     │ SessionLogger    │  1 Hz rows → JSON
                     └──────────────────┘
```

Capture, analysis, HR and speech each run on their own thread, so all cross-thread data passes through one lock-guarded `SharedState`. Heavy/windowed work (HR) runs in a separate ~1 Hz worker, not per frame. See [`docs/architecture.md`](docs/architecture.md).

**Nothing queues.** The capture thread keeps only the newest frame and overwrites the previous one; a consumer that falls behind skips frames rather than accumulating a backlog, so display latency is bounded at one frame however slow analysis gets. The previous Streamlit + `streamlit-webrtc` dashboard queued instead, and its latency grew for as long as the app stayed open — see [`docs/ui_benchmark.md`](docs/ui_benchmark.md) for the measurements that motivated the rewrite.

---

## Project structure

```
CVEM/
├── main.py                 # entry point: `python main.py`
├── config.yaml             # all tunable values (rPPG, quality, emotion, alerts, speech, fusion)
├── requirements.txt
├── cvem/
│   ├── core/               # modality-agnostic infrastructure shared by camera/speech/radar
│   │   ├── config.py       # loads config.yaml into typed config with safe defaults
│   │   ├── inference_log.py# per-inference JSONL diagnostics
│   │   └── logger.py       # SessionLogger → timestamped JSON (metrics only); monotonic→epoch boundary
│   ├── contracts.py        # dataclasses crossing module boundaries (EmotionResult, ModalityEstimate, …)
│   ├── state.py            # SharedState — the single cross-thread sync point
│   ├── capture.py          # CameraCapture — owns the device, publishes the newest frame only
│   ├── analysis.py         # VideoAnalyzer — landmarks/emotion/rPPG stages, individually toggleable
│   ├── workers.py          # HRWorker — 1 Hz rPPG estimate + alerts + session logging
│   ├── alerts.py           # AlertEngine — debounced HR / negative-affect threshold alerts (FR-13)
│   ├── landmarks.py        # MediaPipe Face Landmarker wrapper → landmarks, face bbox, rPPG ROI
│   ├── emotion.py          # EmotiEffLib wrapper → facial emotion label + confidence + distribution
│   ├── rppg.py             # custom rPPG: ROI RGB → POS → bandpass → Welch → BPM
│   ├── quality.py          # HR signal-quality gate (SNR + buffer fill → good/weak/unavailable)
│   ├── speech/             # mic → Silero VAD → ring buffer → wav2vec2 SER → EMA
│   ├── radar/              # mmWave radar vitals (deferred 2026-12-01; simulator + dataset replay kept)
│   ├── eeg/                # NeuroSky MindWave EEG → artifact gate → arousal vs session baseline
│   ├── fusion/             # every modality → valence × arousal → discordance → affect state
│   └── ui/                 # Tk dashboard
│       ├── theme.py        # flat colours, fixed fonts, fixed geometry
│       ├── registry.py     # TileSpec / ControlSpec — what to show, what to drive
│       ├── widgets.py      # the Tk widgets those specs build into
│       └── dashboard.py    # the window: owns devices, workers, and the three paint loops
├── scripts/
│   ├── fetch_models.py     # one-shot prefetch of every model
│   └── bench_ui.py         # UI/capture benchmark (see docs/ui_benchmark.md)
├── tests/
│   ├── test_rppg_synthetic.py   # validates the HR estimator on synthetic signals
│   └── test_speech_pipeline.py  # ring buffer, EMA, VAD gating, thread lifecycle
├── models/                 # auto-downloaded model files (created on first run)
└── docs/                   # SRS, functional requirements, architecture  (see docs/README.md)
```

---

## Requirements

- **Hardware:** a laptop (4+ cores recommended) with a UVC webcam. No GPU required; everything runs real-time on CPU.
- **Software:** Windows 11 (current development target), Python 3.13. The UI is Tk, which ships with Python on Windows and macOS; on Linux install `python3-tk`.
- **Network:** needed **once** on first run to auto-download the MediaPipe, EmotiEffLib and speech models; not used thereafter.

---

## Setup

```powershell
cd CVEM
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/fetch_models.py     # once — downloads every model
python main.py                     # add --autostart to open the camera on launch
```

Press **Capture** to start the camera and **Listen** to open the microphone. Both
are explicit actions: the camera used to be gated by the browser's own permission
prompt and START button, and removing the browser removed that gate, so the
toggle replaces it. Nothing records until you say so.

For a reliable heart-rate reading: **sit still, face the camera, ensure even lighting.** HR needs ~6–10 s of stable signal before the first estimate appears.

### Reading the dashboard

| Element | Meaning |
|---|---|
| Green mesh / cyan box | Face landmarks and face bounding box |
| Yellow **rPPG ROI** box | Forehead patch the heart-rate estimate samples |
| **Fused affect** tile | `CALM` / `EXCITEMENT` / `STRESS` / `HIDDEN ANXIETY` / `NO LABEL`, with valence, arousal and confidence; or why there is no state yet (e.g. `HR baseline 40%`) |
| **Discordance** tile | `D` = physiological arousal − expressed arousal, the modalities that counted, and the hidden-anxiety timer (`hidden anxiety? 3/8 s`) |
| **Heart rate** tile | BPM + quality tag (`good` / `weak` / `unavailable`) |
| **Face emotion** tile | Facial emotion label + confidence |
| **Speech emotion** tile | Speech emotion label + confidence, or why it is unavailable |
| **Camera** tile | Measured fps and which backend won (`MSMF` / `DSHOW`) |
| **Analysis** tile | Measured fps and how many stages are enabled |

Every tile keeps its place and its size. A module that is off, still warming up,
or broken shows `---` with the reason underneath — it never disappears, and the
video panel never resizes, so losing a feature cannot reflow the window.

### Controls

| Row | What it does |
|---|---|
| **Camera** | Start/stop capture, pick the device, rescan for hardware |
| **Modules** | Enable/disable landmarks, emotion, rPPG and the overlay independently — the way to shed CPU on demand |
| **Speech** | Open/close the microphone, pick the input device |
| **Fusion** | `Re-baseline all`: new subject, restart the HR and EEG baselines (sit still and quiet for 60 s) |
| **Tuning** | `Emotion every N frames` (the cheapest lever on CPU load), display fps, export session JSON |

Controls are declared as data in `dashboard.py::_control_groups()`; adding one is
an entry in that list, not a change to any layout code.

---

## Tests

The one custom algorithm (the rPPG HR estimator) has a synthetic self-test — no camera needed:

```bash
python tests/test_rppg_synthetic.py        # or: python -m pytest tests/
```

It feeds known pulse rates (54 / 72 / 96 BPM) with jittery frame rate and noise, and asserts recovery within ±6 BPM. Run it after editing any DSP constant.

---

## Tuning (config.yaml)

All tunable values live in **`config.yaml`** — no code edits needed. Edit it and restart the app (the synthetic test should still pass after DSP changes). Any omitted key falls back to a built-in default.

rPPG is finicky in the real world; if live HR is noisy or reads `weak`/`unavailable` too often, start here:

| What to tweak | `config.yaml` key | Effect / direction |
|---|---|---|
| Forehead ROI position & size | `roi.x`, `roi.y` | Bigger patch = more signal but more motion sensitivity. Position it on clean skin. |
| Analysis window length | `rppg.window_seconds` | Longer = steadier but slower-reacting HR; shorter = faster but noisier. |
| Time before first reading | `rppg.min_seconds` | Seconds of data before any HR is shown. |
| Internal resample rate | `rppg.target_fps` | Set near your camera's real fps (usually ~30). |
| Plausible HR range | `rppg.hr_band` | Hz band searched; `[0.7, 4.0]` = 42–240 BPM. Narrow to reject out-of-range peaks. |
| Quality strictness | `quality.snr_good`, `quality.snr_weak` | Raise to demand a cleaner signal; lower to show more (less trustworthy) readings. |
| Min buffer fill to trust | `quality.min_fill` | Fraction of the window populated before any HR is trusted. |
| Emotion model / update rate | `emotion.model_name`, `emotion.every_n_frames` | Swap the EmotiEffLib model; higher N = less CPU, slower emotion updates. |
| Alert thresholds | `alerts.hr_max`, `alerts.hr_min`, `alerts.sustained_seconds` | HR above/below these for `sustained_seconds` raises the red **ALERT** strip over the video. |
| Alert debounce / sources | `alerts.clear_seconds`, `alerts.hr_qualities`, `alerts.affect_states`, `alerts.enabled` | How long a condition must be gone before the alert clears; which HR qualities may alert (`[good]` = stricter); which fused states count as sustained negative affect (`[]` = HR alerts only). |

---

## Limitations (by design)

- **rPPG accuracy** degrades with motion, uneven/low light, low or variable frame rate, and varies across skin tones. Treat HR as a trend, not a measurement.
- **Facial emotion** is most reliable for clearly-posed expressions; negative-valence emotions (sad/fear) are commonly confused — a known FER limitation.
- **Single cooperative subject**, seated and facing the camera, is assumed.
- Validation is **qualitative/trend-based** — there are deliberately no calibrated accuracy claims (see SRS v2).

---

## Roadmap

**Built (camera MVP):** capture · landmarks · facial emotion · rPPG HR + quality gate · live dashboard · session logging.

**Built (speech):** mic capture · Silero VAD · 4 s sliding window · wav2vec2 SER · EMA smoothing · per-inference JSONL diagnostics.

**Built (UI):** Tk dashboard on direct `cv2.VideoCapture`, replacing Streamlit + `streamlit-webrtc`.

**Deferred in this phase:**
- Respiration rate from camera (motion / rPPG-derived)

**Later project phases:**
- ~~mmWave-radar HR/BR as the primary vital source~~ deferred on 1 Dec 2026 (part not sourced); breathing rate deferred with it
- EEG arousal (NeuroSky MindWave Mobile 2) as the radar replacement: built, see `docs/eeg_module.md`
- Rule-based fusion into valence × arousal with the discordance index and hidden anxiety: built 2 Dec 2026, see `docs/fusion_contract.md` §13
- Threshold alerting (SRS FR-13): built 2 Dec 2026 in `cvem/alerts.py`. Sustained high/low HR and sustained stress or hidden anxiety raise a one-line strip over the top of the video, and each logged row carries `alerts`

---

## Tech stack & licenses

All dependencies are permissively licensed (no GPL/usage-restricted deps):

| Component | Project | License |
|---|---|---|
| Capture / frame ops | OpenCV (`opencv-python`) | Apache-2.0 |
| Face landmarks / blendshapes / pose | MediaPipe Face Landmarker | Apache-2.0 |
| Facial emotion | EmotiEffLib + ONNX Runtime | Apache-2.0 / MIT |
| rPPG signal processing | NumPy + SciPy (custom POS) | BSD |
| Speech VAD / emotion | Silero VAD, SpeechBrain wav2vec2, PyTorch | MIT / Apache-2.0 / BSD |
| Microphone capture | sounddevice (PortAudio) | MIT |
| Dashboard | Tk (Python stdlib) + Pillow | PSF / MIT-CMU |
| Logging / config | Python stdlib, PyYAML | PSF / MIT |

rPPG references consulted (not dependencies): `yarppg`, `advanced-rppg` (both MIT).

---

## Documentation

See [`docs/`](docs/) — the de-scoped SRS, the camera functional-requirements document, and the minimum architecture spec. Index: [`docs/README.md`](docs/README.md).

---

## Credits

**CVEM Capstone — Group CPG 285**, Computer Science & Engineering, Thapar Institute of Engineering and Technology (TIET), Patiala.
Garvish · Lalit Mohan Goyal · Krish Kansal · Kartik Gupta · Bhomik Chugh.
Under the guidance of **Dr. Rajkumar Tekchandani**.
