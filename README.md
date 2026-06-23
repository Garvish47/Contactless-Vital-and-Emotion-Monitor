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
                         ┌─────────────── webcam (streamlit-webrtc) ───────────────┐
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

The per-frame callback runs in a forked background thread (streamlit-webrtc), so all cross-thread data passes through one lock-guarded `SharedState`. Heavy/windowed work (HR) runs in a separate ~1 Hz worker, not per frame. See [`docs/architecture.md`](docs/architecture.md).

---

## Project structure

```
CVEM/
├── app.py                  # Streamlit + webrtc entry point: capture, overlays, dashboard, workers
├── config.yaml             # all tunable values (rPPG, quality, emotion, alerts)
├── requirements.txt
├── cvem/
│   ├── config.py           # loads config.yaml into typed config with safe defaults
│   ├── contracts.py        # dataclasses crossing module boundaries (EmotionResult, HRResult, …)
│   ├── state.py            # SharedState — the single cross-thread sync point
│   ├── landmarks.py        # MediaPipe Face Landmarker wrapper → landmarks, face bbox, rPPG ROI
│   ├── emotion.py          # EmotiEffLib wrapper → facial emotion label + confidence
│   ├── rppg.py             # custom rPPG: ROI RGB → POS → bandpass → Welch → BPM
│   ├── quality.py          # HR signal-quality gate (SNR + buffer fill → good/weak/unavailable)
│   └── logger.py           # SessionLogger → timestamped JSON (metrics only)
├── tests/
│   └── test_rppg_synthetic.py   # validates the HR estimator on synthetic signals
├── models/                 # auto-downloaded model files (created on first run)
└── docs/                   # SRS, functional requirements, architecture  (see docs/README.md)
```

---

## Requirements

- **Hardware:** a laptop (4+ cores recommended) with a UVC webcam. No GPU required; everything runs real-time on CPU.
- **Software:** Linux (Ubuntu 22.04 target), Python 3.10+.
- **Network:** needed **once** on first run to auto-download the MediaPipe and EmotiEffLib models; not used thereafter.

---

## Setup

```bash
cd CVEM
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the local URL it prints, click **START** on the video widget, and allow camera access. On first launch it downloads the face-landmark and emotion models (a few MB).

For a reliable heart-rate reading: **sit still, face the camera, ensure even lighting.** HR needs ~6–10 s of stable signal before the first estimate appears.

### Reading the dashboard

| Element | Meaning |
|---|---|
| Green mesh / cyan box | Face landmarks and face bounding box |
| Yellow **rPPG ROI** box | Forehead patch the heart-rate estimate samples |
| **Heart rate** card | BPM + quality tag (`good` / `weak` / `unavailable`) |
| **Emotion** card | Facial emotion label + confidence |
| Trend chart | Recent heart-rate history |
| **logged rows** / **Export session JSON** | Session record count + download button |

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
| Alert thresholds | `alerts.hr_max`, `alerts.hr_min`, `alerts.sustained_seconds` | Bounds for threshold alerting (consumed once C10 lands). |

---

## Limitations (by design)

- **rPPG accuracy** degrades with motion, uneven/low light, low or variable frame rate, and varies across skin tones. Treat HR as a trend, not a measurement.
- **Facial emotion** is most reliable for clearly-posed expressions; negative-valence emotions (sad/fear) are commonly confused — a known FER limitation.
- **Single cooperative subject**, seated and facing the camera, is assumed.
- Validation is **qualitative/trend-based** — there are deliberately no calibrated accuracy claims (see SRS v2).

---

## Roadmap

**Built (camera MVP):** capture · landmarks · facial emotion · rPPG HR + quality gate · live dashboard · session logging.

**Deferred in this phase:**
- Respiration rate from camera (motion / rPPG-derived)
- Config file UI and threshold alerting
- Cross-modal emotion fusion (needs a second modality)

**Later project phases:**
- mmWave-radar HR/BR as the primary vital source (rPPG becomes the fallback)
- Speech-emotion modality
- Rule-based fusion / agreement across modalities

---

## Tech stack & licenses

All dependencies are permissively licensed (no GPL/usage-restricted deps):

| Component | Project | License |
|---|---|---|
| Capture / frame ops | OpenCV (`opencv-python`) | Apache-2.0 |
| Face landmarks / blendshapes / pose | MediaPipe Face Landmarker | Apache-2.0 |
| Facial emotion | EmotiEffLib + ONNX Runtime | Apache-2.0 / MIT |
| rPPG signal processing | NumPy + SciPy (custom POS) | BSD |
| Dashboard | streamlit-webrtc + Streamlit | MIT / Apache-2.0 |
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
