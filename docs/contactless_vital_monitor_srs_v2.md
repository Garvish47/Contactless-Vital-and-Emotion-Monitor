# Contactless Vital and Emotion Monitor (CVEM)

**Using Multimodal Sensor Fusion and Edge Processing**

**Software Requirements Specification (SRS) — Revised, De-Scoped Edition**

| | |
|---|---|
| **Document Type** | Capstone Project SE Documentation |
| **Document Version** | 2.2 (de-scoped revision of v1.0; §0.1 revisits two v2.0 decisions; §0.4 replaces radar with EEG) |
| **Project Domain** | Healthcare, Affective Computing, Edge AI |
| **Primary Stack** | Python, OpenCV, MediaPipe, Librosa, SciPy, Flask |
| **Primary Target** | Standard laptop (Ubuntu 22.04, 4+ cores) — Raspberry Pi 5 as stretch goal |
| **Processing Mode** | Edge-based, privacy-preserving, contactless |
| **Team** | CPG 285 — Lalit Mohan Goyal, Krish Kansal, Garvish, Kartik Gupta, Bhomik Chugh |
| **Guide** | Dr. Rajkumar Tekchandani, CSE Dept., TIET |

---

## 0. Revision Summary — What Changed from v1.0 and Why

This edition deliberately narrows scope to what is buildable, demonstrable, and defensible within a capstone timeline. The changes are intentional de-risking decisions, not omissions.

| # | Area | v1.0 (original) | v2.0 (this document) | Rationale |
|---|------|-----------------|----------------------|-----------|
| 1 | **Vitals sensing** | mmWave radar as the *sole* source of HR/BR, asserted to ±5 BPM / ±2 br/min | Radar is **primary** but a **camera-based rPPG path runs in parallel as an HR fallback** | Radar was the highest technical risk with no literature backing. A software rPPG fallback (reusing the existing webcam) guarantees the system can still show a vital sign if radar integration stalls. |
| 2 | **Accuracy claims** | Hard numeric accuracy targets (±5 BPM, ±2 br/min, F1 ≥ 0.75) with ECG/spirometer references | **Qualitative / trend-based validation.** No hard ±BPM claims; success = plausible values that *track real changes* (e.g., HR rises after exertion) | The ECG/spirometer references were never procured. Trend-based validation is honest and achievable without clinical instrumentation. |
| 3 | **Emotion fusion** | Learned "context classifier" producing *calm / stress / excitement / hidden anxiety* | **Per-modality emotion shown separately + a transparent rule-based fused label** (agree → confident; disagree → flagged). "Hidden anxiety" removed | No dataset or algorithm existed for the learned classifier, and "hidden anxiety" had no methodological basis. Rule-based fusion needs no training data and survives scrutiny. |
| 4 | **Deployment target** | "Raspberry Pi 5 *or* laptop", 65 W, sub-500 ms, all modalities at 30 fps | **Laptop committed**; Pi 5 is an explicit stretch goal. Performance specs tuned to laptop reality | Running MediaPipe + radar DSP + Librosa + Flask concurrently at full rate on a Pi 5 was optimistic. A laptop makes the timing budget realistic. |
| 5 | **Vital latency model** | Single "≤ 500 ms end-to-end" applied to everything, including radar HR | Latency is **split**: UI/display refresh vs. vital-sign *settling window*. Radar/rPPG HR is explicitly a windowed estimate | HR extraction by FFT needs a multi-second window for frequency resolution; conflating it with display latency was physically inconsistent. |

---

## 0.1 Revision Summary — v2.0 → v2.1 (2 August 2026)

Two v2.0 decisions are revisited here. **Both v2.0 rulings were correct on the evidence
available when written**; both were contingent on missing capabilities that have since been
committed. They are reversed openly, with cause, rather than quietly re-appearing in code.

| # | Area | v2.0 ruling | v2.1 (this revision) | Why the v2.0 objection no longer holds |
|---|------|-------------|----------------------|-----------------------------------------|
| 6 | **"Hidden anxiety"** | **Removed.** Rationale: *"No dataset or algorithm existed for the learned classifier, and hidden anxiety had no methodological basis."* | **Reinstated, redefined.** Not an emotion category and not a learned classifier — a **deterministic discordance measure** `D = arousal_physiological − arousal_expressed`, fired only on a sustained conjunction of high physiological arousal with non-negative expressed valence. Specified in [`fusion_contract.md`](fusion_contract.md) §5. | v2.0's objection targeted a *learned context classifier trained on data that did not exist*. That classifier **stays cancelled**. The replacement needs no training data: it is a rule over a valence–arousal projection, grounded in the circumplex model, computed from two disjoint sensor sets. The methodological basis v2.0 correctly found absent is now written down and inspectable. |
| 7 | **Vitals accuracy claims** | Downgraded to **trend-based validation only** ("HR rises after exertion"). Rationale: *"The ECG/spirometer references were never procured."* | **Numeric agreement restored for HR only.** A pulse oximeter / ECG chest strap is now procured, so HR is validated against a reference instrument. **BR remains trend-based** (no respiration belt); emotion remains validated against self-report and EEG, never against a clinical standard. | The objection was procurement, not method. Procurement changed for HR. It did **not** change for BR, and v2.0's ruling therefore stands unaltered for BR — one restored reference does not license reinstating v1.0's full accuracy table. |

### 0.2 What v2.0 rulings are explicitly **unchanged**

Recorded so that the reversals above are not read as a general softening of v2.0's de-scoping:

- **The learned "context classifier" remains cancelled** (v2.0 row 3, first half). Fusion is deterministic and inspectable.
- **Per-modality display remains primary** — face emotion and speech emotion are always shown separately, with the face-vs-speech agreement flag from UC-10. The physiological axis is added *beneath* that presentation, not in place of it.
- **BR accuracy remains trend-based** (v2.0 row 2, for BR).
- **Laptop remains the committed target**, Pi 5 a stretch goal (v2.0 row 4).
- **The split latency model stands** (v2.0 row 5); [`fusion_contract.md`](fusion_contract.md) §6 gives its per-modality numbers.

### 0.3 Contactless boundary (clarification, not a change)

EEG and the pulse oximeter / ECG strap procured for §0.1 row 7 are **evaluation instrumentation
only**. They are used to establish ground truth in lab trials and are **never part of the
runtime pipeline**. The deployed system reads a webcam, a microphone, and an mmWave radar, and
nothing that touches the subject. Were a contact sensor to enter the runtime path, the word
*Contactless* in this document's title would become false. See [`fusion_contract.md`](fusion_contract.md) §10.

> **Superseded for EEG by §0.4 (1 December 2026).** The boundary above still holds for the
> pulse oximeter / ECG strap. EEG now enters the runtime path.

---

## 0.4 Revision Summary — v2.1 → v2.2 (1 December 2026)

The mmWave radar part could not be sourced in time. The team already has a **NeuroSky MindWave
Mobile 2** EEG headset, and EEG was listed as a prospective goal, so EEG takes radar's place as
the third sensor. Recorded here so the change reads as a decision, not drift.

| # | Area | v2.1 ruling | v2.2 (this revision) | Why |
|---|------|-------------|----------------------|-----|
| 8 | **Radar (FR-07, FR-08, FR-09)** | Radar is the primary HR source and the only BR source. | **Deferred.** No radar hardware in the build. HR comes from camera rPPG alone (FR-08b becomes the primary path). **Breathing rate is deferred** with it: no camera-based substitute is built. The radar code (simulator, DSP, public-dataset replay, [`radar_module.md`](radar_module.md)) stays in the repository, disabled in `config.yaml`, as completed and evaluated work. | Hardware sourcing failed at the last minute. Dropping BR is preferred to adding an unplanned camera-respiration method this late. |
| 9 | **EEG in the runtime path** | Evaluation-only instrument (§0.3). | **Runtime arousal input (FR-09c).** A single forehead channel (Fp1) feeds the fusion engine's *arousal* axis only, z-scored against a per-session baseline. It never feeds valence. Specified in [`eeg_module.md`](eeg_module.md). | Camera and microphone alone give one physiological signal (rPPG HR). EEG adds a second, independent arousal signal, which is what the discordance measure (§0.1 row 6) needs. |
| 10 | **"Contactless"** | Every runtime sensor is contactless. | **No longer strictly true:** the EEG headset touches the forehead and ear. Camera, microphone and the HR path remain contactless; the system runs without the headset (fusion drops EEG when it is absent). | Accepted by the team on 1 December 2026; the title is kept. |

**Unchanged by v2.2:** everything in §0.2, the evaluation-only status of the pulse oximeter /
ECG strap, and HR validation against it.

---

## 1. Product Perspective

The **Contactless Vital and Emotion Monitor (CVEM)** is a standalone, edge-local system at the intersection of biomedical signal processing, affective computing, and privacy-preserving edge intelligence. It is an alternative to contact-based wearables and cloud-dependent monitoring platforms.

All processing happens on local hardware. **No biometric data leaves the device** — this privacy-by-design property is the project's core differentiator and is preserved unchanged from v1.0.

### 1.1 Stakeholder Context

- **End Users:** users seeking wellness insight, telehealth participants, HCI researchers.
- **Operators:** facility staff or researchers running a session.
- **Administrators:** system integrators / IT.

> **Note on framing.** v2.0 positions CVEM as a *contactless wellness and affect demonstrator with trend-level vital sensing*, not a clinical-grade diagnostic device. This framing is honest about what the capstone can validate.

### 1.2 System Context Block Diagram (textual)

```
                         HARDWARE SENSOR LAYER
   ┌───────────────┬────────────────────┬───────────────────────┐
   │ Webcam (USB)  │ Microphone (USB)   │ mmWave FMCW Radar      │
   │               │                    │ (TI IWR6843) [PRIMARY] │
   └──────┬────────┴─────────┬──────────┴───────────┬───────────┘
          │ video            │ audio                │ radar frames
          ▼                  ▼                      ▼
                         PROCESSING LAYER
   ┌───────────────────┬──────────────────┬────────────────────┐
   │ OpenCV+MediaPipe  │ Librosa+PyAudio  │ SciPy/NumPy DSP     │
   │ • Facial emotion  │ • Speech emotion │ • Radar HR/BR (FFT) │
   │ • rPPG HR [FALLBK]│                  │                    │
   └─────────┬─────────┴────────┬─────────┴─────────┬──────────┘
             ▼                  ▼                   ▼
                 RULE-BASED FUSION & AGREEMENT LAYER
   ┌──────────────────────────────────────────────────────────┐
   │ • Vitals selector: radar HR if valid, else rPPG HR        │
   │ • Emotion agreement: face vs speech → confidence / flag   │
   └──────────────────────────────┬───────────────────────────┘
                                  ▼
                      OUTPUT & VISUALISATION LAYER
   ┌──────────────────────────────────────────────────────────┐
   │ Flask-SocketIO dashboard: HR, BR, Face emotion,           │
   │ Speech emotion, Fused label + confidence, JSON log        │
   └──────────────────────────────────────────────────────────┘
```

---

## 2. Scope — In / Out (Explicit)

### 2.1 In Scope
- Real-time facial expression recognition (MediaPipe + lightweight classifier).
- Real-time speech-emotion recognition (Librosa features + classifier).
- Contactless **HR** via mmWave radar (primary) **and** camera rPPG (fallback).
- Contactless **BR** via mmWave radar (primary). rPPG-derived respiration is a *stretch* item only.
- Rule-based fusion: vitals source selection + face/speech emotion agreement.
- Local Flask dashboard, JSON session logging, configurable thresholds.
- Qualitative / trend-based validation.

### 2.2 Out of Scope (explicitly excluded in v2.0)
- Clinical-grade accuracy claims or medical certification.
- Learned multimodal "context" emotion classifier.
- "Hidden anxiety" or any latent affect-state detection.
- Speech-derived HR/BR (the literature thread is acknowledged but **not** part of the build — radar and rPPG own vitals; speech owns emotion).
- Guaranteed real-time operation on Raspberry Pi 5 (stretch goal only).
- Cloud connectivity of any kind.

---

## 3. Use Cases (Revised)

| UC | Name | Actor | Notes vs v1.0 |
|----|------|-------|---------------|
| UC-01 | Initiate Monitoring Session | End User | Unchanged. Now also launches the rPPG thread. |
| UC-02 | View Vitals (HR/BR) | End User | HR may originate from radar **or** rPPG; dashboard labels the active source. |
| UC-03 | View Emotions | End User | Now shows **face emotion and speech emotion separately**, plus fused label. |
| UC-04 | Configure System | Operator | Unchanged. |
| UC-05 | Export Session Data | End User | Unchanged (JSON). |
| UC-06 | Detect Heart Rate (Radar) | Edge Device | Now emits a *validity flag*; if invalid, fusion falls back to rPPG. |
| UC-06b | **Detect Heart Rate (rPPG)** *(new)* | Edge Device | Camera-based HR from facial ROI; used as fallback / cross-check. |
| UC-07 | Detect Breathing Rate (Radar) | Edge Device | Emits validity flag; no fallback in core scope. |
| UC-08 | Facial Expression Recognition | Edge Device | Unchanged. |
| UC-09 | Speech Emotion Analysis | Edge Device | Unchanged. |
| UC-10 | **Rule-Based Fusion & Agreement** *(revised)* | Edge Device | Was "Sensor Fusion & Classification". Now deterministic, no ML state model. |

### 3.1 Selected Specifications

**UC-06b: Detect Heart Rate via rPPG (new, fallback)**
- **Pre-conditions:** Camera active; face detected; adequate lighting.
- **Main Flow:**
  1. MediaPipe locates facial ROI (forehead + cheeks).
  2. Mean RGB of ROI sampled per frame into a sliding window (~10 s).
  3. POS/CHROM algorithm derives a pulse signal from the colour traces.
  4. Bandpass filter (0.7–4.0 Hz) + FFT → dominant frequency → HR (BPM).
  5. Signal-quality index computed; HR + quality pushed to fusion.
- **Exception:** Face lost / motion artifact → HR marked low-quality; previous value held with decay.

**UC-10: Rule-Based Fusion & Agreement (revised)**
- **Vitals selection:** `HR_out = radar_HR if radar_valid else rPPG_HR (if rPPG_quality ≥ τ) else "unavailable"`.
- **Emotion agreement:** if face and speech labels map to the same valence group → `confidence = high`; if they conflict → display both and `confidence = low / conflicting`.
- No learned model, no hidden state — fully inspectable.

---

## 4. Functional Requirements (Revised)

| FR | Category | Requirement | Priority |
|----|----------|-------------|----------|
| FR-01 | Video Input | Capture webcam frames at ≥ 24 fps (target 30). | Critical |
| FR-02 | Facial Analysis | Extract 468 MediaPipe FaceMesh landmarks per processed frame. | Critical |
| FR-03 | Facial Emotion | Classify facial expression into ≥ 6 categories: neutral, happy, sad, angry, surprised, fearful. | High |
| FR-04 | Audio Input | Capture 16 kHz mono audio (PyAudio), 2 s window, 50 % overlap. | Critical |
| FR-05 | Speech Features | Extract MFCC, chroma, spectral contrast, ZCR via Librosa. | High |
| FR-06 | Speech Emotion | Classify speech into ≥ 4 categories: neutral, happy, angry, sad (stress optional). | High |
| FR-07 | Radar Acquisition | ~~Read FMCW radar frames over USB-UART for vital-band processing.~~ **Deferred in v2.2 (§0.4 row 8).** | — |
| FR-08 | Heart Rate (Radar) | ~~Estimate HR (40–180 BPM) from radar as the primary source, with a per-estimate validity flag.~~ **Deferred in v2.2.** | — |
| FR-08b | **Heart Rate (rPPG)** | Estimate HR from facial rPPG. **Primary and only HR source in v2.2**; was the radar fallback. | High |
| FR-09 | Breathing Rate | ~~Estimate BR (8–30 br/min) from radar with a validity flag.~~ **Deferred in v2.2** with radar. | — |
| FR-09c | **EEG Arousal** | Read single-channel EEG (NeuroSky MindWave Mobile 2, ThinkGear over Bluetooth serial), reject contact/blink/muscle artifacts, and estimate arousal against a per-session baseline, with a validity flag and reason. Feeds the fusion arousal axis only. | High |
| FR-10 | Vitals Selection | Deterministically select the reported HR source (radar → rPPG → unavailable) and label it on the dashboard. | High |
| FR-11 | Emotion Fusion | Compute a rule-based fused emotion label + confidence from facial and speech labels; surface disagreement explicitly. | High |
| FR-12 | Dashboard | Render a local real-time dashboard (streamlit-webrtc for the camera phase; framework may evolve in later phases) showing HR (+source), BR, facial emotion, speech emotion, fused label + confidence. | High |
| FR-13 | Alerting | Visual alert when HR exceeds a configurable threshold, or when a sustained negative-affect agreement is detected. **Built 2 Dec 2026** (`cvem/alerts.py`): HR above `alerts.hr_max` / below `hr_min`, and fused `stress` / `hidden_anxiety`, each sustained. No BR alert while radar is deferred. | Medium |
| FR-14 | Local Storage | Log all session data locally as timestamped JSON; no external transmission. | High |
| FR-15 | Configuration | Runtime configuration of thresholds, fps, and the rPPG quality cutoff via a config file. | Medium |

> **Removed from v1.0:** the four-state contextual classifier (calm/stress/excitement/hidden anxiety) and its implied training requirement.

---

## 5. Non-Functional Requirements (Revised)

| NFR | Category | Requirement | Priority |
|-----|----------|-------------|----------|
| NFR-01 | Performance (UI) | Dashboard metric refresh latency ≤ 1 s on the target laptop. | High |
| NFR-02 | Privacy | No biometric data leaves the device; no network transmission of raw or derived sensor data. | Critical |
| NFR-03 | Reliability | Operate continuously for ≥ 1 hour without restart or noticeable degradation. *(was 8 h)* | Medium |
| NFR-04 | Usability | Primary metrics visible on a single screen without scrolling; no training required. | High |
| NFR-05 | Maintainability | Each processing module independently modifiable; modules communicate only via queues. | High |
| NFR-06 | Extensibility | New modalities can be added without rewriting the fusion layer. | Medium |
| NFR-07 | Portability | Runs on any Linux laptop with Python 3.10+ and compatible USB hardware. | High |
| NFR-08 | Robustness | The system degrades gracefully: loss of any one sensor reduces capability but does not crash the pipeline. | High |
| NFR-09 | Observability | A "signal degraded / source unavailable" indicator appears within ~2 s of any sensor or quality failure. | High |
| NFR-10 | Resourcing | Run within the thermal/compute envelope of a standard 4-core laptop. *(65 W Pi target deferred to stretch)* | Medium |

---

## 6. Performance Requirements (Revised — Achievable, Trend-Based)

| PR | Metric | Target (laptop) | Warn |
|----|--------|-----------------|------|
| PR-01 | Video frame rate | ≥ 24 fps at 640×480 | < 20 fps |
| PR-02 | MediaPipe landmark latency | ≤ 35 ms/frame | > 50 ms |
| PR-03 | **HR behaviour (radar/rPPG)** | HR **tracks** real changes (rises after exertion, settles at rest); reported as a windowed estimate | Fails to track a clear induced change |
| PR-04 | **BR behaviour (radar)** | BR **tracks** voluntary breathing-rate changes in a seated subject | No discernible response to paced breathing |
| PR-05 | Audio processing window | ≤ 150 ms per window | > 250 ms |
| PR-06 | rPPG / radar settling window | HR estimate stabilises within ≤ 15 s of a steady signal | > 25 s |
| PR-07 | Dashboard refresh | ≤ 1 s | > 2 s |
| PR-08 | CPU utilisation | ≤ 85 % on 4 cores | sustained 100 % |
| PR-09 | Memory | ≤ 3 GB RAM | > 4 GB |
| PR-10 | Facial emotion sanity | Correctly distinguishes clearly-posed happy / neutral / angry in a live demo | Confuses clearly-posed expressions |

> **Deliberately no ±BPM / F1 thresholds.** Per the chosen validation strategy, claims are about *responsiveness and plausibility*, not calibrated accuracy. This is the single most important honesty change from v1.0.

---

## 7. System Architecture (Revised)

```
OS: Ubuntu 22.04 (laptop)  ·  Python 3.10+  ·  venv
┌──────────────┬──────────────┬──────────────┬──────────────┐
│ Thread 1     │ Thread 2     │ Thread 3     │ Thread 4     │
│ Video        │ Audio        │ Radar        │ Dashboard    │
│ • OpenCV cap │ • PyAudio    │ • PySerial   │ • Flask      │
│ • MediaPipe  │ • Librosa    │ • SciPy FFT  │ • SocketIO   │
│ • Facial emo │ • Speech emo │ • HR/BR      │              │
│ • rPPG HR    │              │   + validity │              │
└──────┬───────┴──────┬───────┴──────┬───────┴──────┬───────┘
       └──────── thread-safe queue.Queue ring buffers ────────┘
                              ▼
        Main Thread: Rule-Based Fusion + Agreement
        • vitals source selection   • emotion agreement
        • JSON session logger       • REST/SocketIO endpoints
```

The video thread carries **two** consumers of the same frames — facial emotion and rPPG — to avoid opening the camera twice.

---

## 8. Module-wise Breakdown (Revised)

| ID | Module | Responsibilities | LOC est. |
|----|--------|------------------|----------|
| M-01 | `video_capture` | Frame acquisition, ROI extraction, frame fan-out (emotion + rPPG) | ~200 |
| M-02 | `facial_analysis` | Landmark extraction, expression classification | ~300 |
| M-03 | `rppg_estimator` *(new)* | ROI colour sampling, POS/CHROM, bandpass+FFT, HR + quality index | ~250 |
| M-04 | `audio_capture` | Microphone stream, windowing | ~150 |
| M-05 | `speech_emotion` | Feature extraction, emotion prediction | ~250 |
| M-06 | `radar_driver` | UART frame read, raw buffer | ~200 |
| M-07 | `vital_estimator` | Radar bandpass, FFT, HR/BR + validity flag | ~300 |
| M-08 | `fusion_engine` *(simplified)* | Vitals source selection + emotion agreement (rule-based) | ~200 |
| M-09 | `dashboard_server` | Flask routes, SocketIO, REST API | ~300 |
| M-10 | `data_logger` | JSON logging, session export | ~150 |
| M-11 | `config_manager` | Config parse, runtime updates | ~100 |
| | | **Total estimated LOC** | **~2400** |

Net change vs v1.0: `fusion_engine` shrinks (no ML/state model); `rppg_estimator` added.

---

## 9. Fusion Logic (Fully Specified)

**9.1 Vitals selection (pseudo-code)**
```
if radar_HR.valid:
    hr, src = radar_HR.value, "radar"
elif rppg_HR.quality >= QUALITY_CUTOFF:
    hr, src = rppg_HR.value, "rppg"
else:
    hr, src = None, "unavailable"
br = radar_BR.value if radar_BR.valid else None
```

**9.2 Emotion agreement (pseudo-code)**
```
vf = valence_group(face_emotion)     # {positive, neutral, negative}
vs = valence_group(speech_emotion)
if face or speech missing:
    fused, conf = present_one_or_none(), "single-modality"
elif vf == vs:
    fused, conf = vf, "high"
else:
    fused, conf = f"{face_emotion} / {speech_emotion}", "conflicting"
```

This is deterministic, needs no training data, and every dashboard value is explainable — directly addressing the v1.0 weakness where fusion semantics were undefined.

---

## 10. Validation Approach (Qualitative / Trend-Based)

| Test | Procedure | Pass condition |
|------|-----------|----------------|
| V-1 HR responsiveness | Subject at rest, then 30 light squats, then rest | Reported HR visibly rises post-exertion and recovers |
| V-2 HR source fallback | Cover/disable radar mid-session | Dashboard switches HR source to rPPG and labels it |
| V-3 BR responsiveness | Subject does paced slow then fast breathing | BR estimate moves in the expected direction |
| V-4 Facial emotion | Subject poses happy / neutral / angry | Correct label for clearly-posed expressions |
| V-5 Speech emotion | Subject reads neutral vs angry-toned lines | Plausible label shift |
| V-6 Agreement logic | Force face/speech disagreement | Dashboard flags "conflicting", confidence = low |
| V-7 Privacy | Monitor network traffic during a session | No outbound biometric data |
| V-8 Graceful degradation | Unplug each sensor in turn | System keeps running, shows "source unavailable" |

No ECG, spirometer, or clinical reference is required — and none is claimed.

---

## 11. Finalized Technology Stack (Revised)

| Layer | Technology | Purpose |
|-------|-----------|---------|
| OS/Runtime | Ubuntu 22.04, Python 3.10+, venv | Edge host (laptop) |
| Vision | OpenCV 4.8+, MediaPipe 0.10+ | Capture, landmarks |
| rPPG | OpenCV + NumPy/SciPy (custom POS/CHROM); `yarppg`/`advanced-rppg` (MIT) as reference | Camera-based HR fallback |
| Audio | PyAudio 0.2.x, Librosa 0.10+ | Capture, features |
| Signal Proc. | NumPy 1.24+, SciPy 1.11+ | FFT, filtering |
| Comms | PySerial 3.5+ | Radar UART |
| Web | streamlit-webrtc (camera phase); Flask-SocketIO + Chart.js retained as a later-phase option | Real-time local dashboard |
| Persistence | JSON / SQLite, Python `logging` | Session logs |
| Dev | Git, pytest, black | VCS, test, lint |

---

## 12. Procurement (Revised)

| # | Component | Spec | Qty | Est. Cost (INR) |
|---|-----------|------|-----|-----------------|
| 1 | mmWave FMCW radar | TI IWR6843ISK / AWR1843 | 1 | 9,500–19,000 |
| 2 | USB-to-UART adapter | CP2105 / CH343 | 1 | 475–1,425 |
| 3 | USB webcam | Logitech C920 / C270 | 1 | 2,850–7,600 |
| 4 | USB microphone | Snowball / integrated | 1 | 0–4,750 |
| 5 | Edge laptop | Existing 4-core laptop, Ubuntu | 1 | 0 (existing) |
| 6 | Storage | Existing SSD | 1 | 0 (existing) |
| | | **Estimated total (new hardware)** | | **~12,825–32,775** |

> Removed: Raspberry Pi 5, dedicated power supply, USB hub, monitor (laptop covers these for v2.0), and any implied ECG/spirometer. rPPG adds **no** hardware cost — it reuses the webcam. *Raspberry Pi 5 returns only if the stretch goal is pursued.*

---

## 13. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Radar vitals don't work in time | High | High | **rPPG fallback** guarantees an HR demo; radar becomes "best-effort headline". |
| rPPG noisy under motion/light | Medium | Medium | Quality index gates output; ROI averaging; demo under controlled lighting. |
| Speech emotion poor on spontaneous speech | Medium | Medium | Demo with read prompts; report as indicative, not diagnostic. |
| Laptop can't sustain all threads | Low | Medium | Frame-rate / window tuning; specs already conservative (PR table). |
| Timeline slip on integration | Medium | High | Radar spike first (see §14); each module independently demoable. |

---

## 14. Revised Timeline (Radar-First, De-Risked)

| Phase | Weeks | Key outcome |
|-------|-------|-------------|
| 0. Radar + rPPG spike | 1–3 | Either radar produces a plausible HR **or** rPPG does — vitals de-risked early |
| 1. Facial + speech emotion | 3–7 | Two emotion modules running live |
| 2. Walking skeleton | 5–8 | Camera → MediaPipe → dummy fusion → Flask dashboard end-to-end |
| 3. Fusion + dashboard | 8–12 | Rule-based fusion, source labelling, agreement, alerts |
| 4. Integration + logging | 11–15 | All threads, JSON logging, config |
| 5. Qualitative validation | 14–18 | V-1…V-8 demonstrated |
| 6. Docs + final demo | 17–20 | Final report, demo |

The defining change: **Phase 0 proves vitals are possible before any further investment**, instead of discovering radar problems late.

---

## 15. Assumptions and Constraints

- Single cooperative subject, seated, facing the camera, under reasonable lighting.
- Indoor, relatively quiet acoustic environment for speech.
- Radar at short, fixed range to a stationary torso.
- The system is a **wellness/affect demonstrator with trend-level vitals**, explicitly not a medical device.
- All processing remains on-device; privacy is a hard constraint, not a feature toggle.

---

## References

(Carried from v1.0, plus rPPG sources to be added during the Phase-0 spike.)

1. Sommerville, I. (2015). *Software Engineering* (10th ed.). Pearson.
2. IEEE Std 830-1998. *Recommended Practice for Software Requirements Specifications.*
3. Texas Instruments (2023). *IWR6843 Single-Chip 60-GHz mmWave Sensor.*
4. Lugaresi, C., et al. (2019). *MediaPipe: A Framework for Perceiving and Processing Reality.*
5. McFee, B., et al. (2015). *librosa: Audio and Music Signal Analysis in Python.*
6. Wang, W., et al. (2017). *Algorithmic Principles of Remote PPG (POS).* IEEE TBME. *(to anchor the rPPG module)*
7. Khan, M., et al. (2022). *Contactless Vitals Monitoring Using mmWave Radar: A Survey.* IEEE Sensors Journal.
