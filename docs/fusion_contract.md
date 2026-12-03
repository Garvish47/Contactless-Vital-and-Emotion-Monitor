# CVEM Fusion Contract

**Purpose of this doc:** pin the interfaces between modalities *before* the second modality
exists, so that speech, radar, and rPPG can be built independently and still compose.
Same discipline as [architecture.md](architecture.md): fix only what is expensive to change
later, justify each fix by the rework it prevents, then get out of the way.

Three things cause rework if gotten wrong here:

1. **The common space** every modality projects into (without it, nothing can be combined).
2. **The decision rule for discordance** (an average cannot express it — see §5).
3. **The multi-rate timing contract** (modalities run at 5 Hz, 1 Hz/4 s, and 1 Hz/10 s; "now"
   means something different to each).

This doc fixes those three. Constants are tuning, done against live software.

---

> **Update, 1 December 2026 (SRS v2.2 §0.4).** The radar could not be sourced and is deferred,
> together with breathing rate. A NeuroSky MindWave Mobile 2 EEG headset replaces it as the
> third sensor and is now a **runtime arousal modality** (`"eeg"`), reversing §10's ruling for
> EEG. Everything below that mentions radar still describes the interface radar would use; the
> EEG-specific additions are in §2.4, §3, §6, §9 and §10, and the module spec is
> [`eeg_module.md`](eeg_module.md).

## 0. Relationship to SRS v2.0 — a documented reversal

[`contactless_vital_monitor_srs_v2.md`](contactless_vital_monitor_srs_v2.md) §0 row 3 **removed
"hidden anxiety"**, on the grounds that "no dataset or algorithm existed for the learned
classifier, and hidden anxiety had no methodological basis." Row 2 likewise dropped hard numeric
accuracy claims because "the ECG/spirometer references were never procured."

**Both objections were correct when written.** This document reinstates the capability, and it
does so only because the two things that were missing are now being supplied:

| v2.0 objection | What changed |
|---|---|
| "No algorithm existed" | §5.2 defines one: a **discordance index** `D = A − A_expressed`, deterministic, no training data required. The v2 concern was aimed at a *learned* context classifier; this is not that. |
| "No methodological basis" | §1.1 grounds it in the valence–arousal circumplex, with the axes fed by disjoint sensor sets. Hidden anxiety is expressed-vs-physiological **incongruence**, not a fifth emotion category. |
| "References were never procured" | A pulse oximeter / ECG chest strap, an EEG headset, and post-trial self-report are now in scope as **evaluation-only** instrumentation (§10). |

**What is *not* reinstated:** the v1.0 learned context classifier. It stays dead. Fusion remains
deterministic and inspectable, exactly as v2.0 argued it should be.

**What v2.0 keeps:** the per-modality display and the face-vs-speech agreement flag (v2 UC-10)
survive unchanged as UI elements. This document adds a physiological axis *underneath* them; it
does not replace them.

> **Action required:** SRS v2.0 needs a §0 row recording this reversal, with today's date and
> the rationale above. An examiner who reads v2 and then sees `hidden_anxiety` in the code will
> otherwise conclude the team lost track of its own scope. A *documented* reversal with stated
> cause reads as engineering judgement; an *undocumented* one reads as drift.

---

## 1. The common space (the load-bearing decision)

All modalities project onto **two continuous axes**, each in `[-1, +1]`:

| Axis | Meaning | Fed by |
|---|---|---|
| **valence** | expressed affect — pleasant ↔ unpleasant | face, speech |
| **arousal** | physiological activation — calm ↔ activated | rPPG (HR/HRV), EEG (since 2026-12-01); radar (HR/BR) deferred |

The four states in FR-11 are the quadrants of this plane:

```
                    arousal +1
                        │
         stress         │      excitement
    (neg. valence,      │    (pos. valence,
     high arousal)      │     high arousal)
                        │
 ───────────────────────┼─────────────────────── valence
   -1                   │                   +1
                        │
      (unlabelled)      │        calm
                        │    (pos. valence,
                        │     low arousal)
                        │
                    arousal -1
```

**hidden anxiety** is *not* a fifth quadrant. It is the case where the **arousal axis and the
valence axis disagree about activation** — physiology says activated, expression says calm or
positive. See §5.

### 1.1 Hard constraint: arousal is physiology-only

Facial and vocal emotion labels *do* carry arousal information (fear and anger are high-arousal
categories). **We deliberately do not use it for the fused arousal value.**

Rationale — this is the whole project. If a calm face contributed to the arousal estimate, a
calm face sitting on top of elevated heart rate would pull fused arousal *down*, partially
cancelling the very signal the system exists to detect. Letting expression vote on arousal makes
hidden anxiety self-masking.

Expressed arousal is still computed, but it is used **only** as the reference term in the
discordance index (§5.2). It never enters `AffectState.arousal`.

---

## 2. Modality → axis projections

### 2.1 Face (EmotiEffLib, 8 AffectNet classes, ~5 Hz)

Seed coordinates, `config.yaml`-tunable. Values are initialised from standard circumplex
placements and are expected to move during calibration — they are **defaults, not findings**.

| Label | valence | arousal\* |
|---|---|---|
| neutral | 0.00 | −0.10 |
| happy | +0.80 | +0.50 |
| sad | −0.70 | −0.40 |
| angry | −0.70 | +0.70 |
| fearful | −0.70 | +0.80 |
| surprised | +0.10 | +0.75 |
| disgust | −0.60 | +0.30 |
| contempt | −0.40 | +0.10 |

\* used only for expressed-arousal / discordance (§1.1), never for fused arousal.

Projection is the **probability-weighted mean**, not the argmax coordinate:

```
v_face = Σ_k  p_k · valence[k]        # p = full softmax distribution over the 8 labels
```

Argmax throws away exactly the information that distinguishes a confident neutral from a
three-way tie, which is what the reliability weight needs. **See §8 — `emotion.py` currently
returns only the top label and must be changed to return `p`.**

### 2.2 Speech (SpeechBrain wav2vec2-IEMOCAP, 4 classes, 1 Hz over a 4 s window)

IEMOCAP's 4-class head emits `angry / happy / neutral / sad`. Reuse the same coordinates from
the table above — one shared `affect_map` in config, so the two emotion modalities cannot drift
apart. Same probability-weighted mean:

```
v_speech = Σ_k  p_k · valence[k]
```

Note the label sets differ in size (8 vs 4) and that is fine — **they never need to be aligned
with each other**, only projected into the same 2-D space. This is what the original
`Ê = Σ wᵢeᵢ` formula could not do.

### 2.3 Physiology → arousal (radar + rPPG, 1 Hz)

Absolute BPM is meaningless across subjects. Arousal is computed against a **per-session
personal baseline**:

```
z_hr    = (hr    − baseline_hr)    / baseline_hr_sd
z_rmssd = (rmssd − baseline_rmssd) / baseline_rmssd_sd
z_br    = (br    − baseline_br)    / baseline_br_sd

a_phys  = clamp( w_hr·z_hr  +  w_hrv·(−z_rmssd)  +  w_br·z_br ,  −1, +1 )
```

RMSSD enters **negated**: parasympathetic withdrawal under arousal *reduces* HRV.

**Baseline protocol** (pin this now — it is a data-collection decision, not a code decision):
each session opens with a `baseline.capture_seconds` quiet period, subject seated and silent.
Mean and SD over that window define the reference. Sessions without a clean baseline produce
`arousal = None`, never a guessed one.

Radar and rPPG both produce HR. They are **separate `ModalityEstimate`s**, not pre-averaged.
Their agreement is a free quality signal and their disagreement is a degradation detector; both
are lost if they are merged upstream of the fusion engine.

> **Reconciling with SRS v2 UC-10.** v2 specifies a *selector*:
> `HR_out = radar_HR if radar_valid else rPPG_HR else "unavailable"`. That stays, and it governs
> the **HR number shown on the dashboard** — one authoritative vital, source labelled, exactly as
> v2 requires. The selector operates on the *display* path only. The *fusion* path consumes both
> estimates independently, because two agreeing-or-disagreeing sensors are worth more to the
> arousal axis and to the degradation ablation than one selected winner. No conflict: one rule
> for what the user sees, another for what the engine reasons over.

### 2.4 EEG → arousal (single forehead channel, 1 Hz over a 2 s epoch, 10 s median)

```
index   = ln(beta_power / alpha_power)              # Fp1, 13-30 Hz over 8-13 Hz
a_eeg   = clamp( (index − baseline_mean) / baseline_sd / arousal_z_scale ,  −1, +1 )
```

Same baseline principle as §2.3: z-scored against the subject's own quiet period at the start
of the session, and `None` until that baseline exists. EEG is physiology, so it is allowed on
the arousal axis by §1.1. It **never** contributes to valence: frontal alpha asymmetry needs a
left/right pair that the MindWave does not have, and is unreliable on dry consumer electrodes
anyway. NeuroSky's proprietary eSense "attention"/"meditation" values are logged for comparison
and are never fused.

---

## 3. Reliability weights

Every modality reports `reliability ∈ [0, 1]` alongside its estimate. Sources:

| Modality | Reliability derived from |
|---|---|
| face | face detected, bbox area, landmark stability, prediction entropy |
| speech | VAD active fraction over the window, prediction entropy |
| rPPG | existing spectral SNR + buffer fill — [quality.py](../cvem/quality.py) already computes this |
| radar | frame CRC/validity rate, spectral peak prominence (deferred) |
| eeg | share of artifact-free epochs in the 10 s smoothing window; 0 (excluded) while contact is poor, during blinks or talking, or before the baseline |

`quality.py`'s existing `good / weak / unavailable` gate is the template. Extend the same idea
per modality; do not invent a second quality vocabulary.

---

## 4. Fusion rule

Per axis, reliability-weighted mean over **fresh, non-excluded** modalities:

```
V = Σ_i r_i · v_i / Σ_i r_i        over i ∈ {face, speech}
A = Σ_j r_j · a_j / Σ_j r_j        over j ∈ {radar, rppg, eeg}
```

Gating — mirrors the HR quality gate, same philosophy of refusing to guess:

- A modality whose estimate is older than `max_age_seconds[modality]` is **excluded** (weight 0).
- If `Σ r < min_axis_weight` on an axis, that axis is `None`.
- If either axis is `None`, `state = "unavailable"`. **The system never reports a state it
  cannot support.**

---

## 5. State decision and discordance

### 5.1 Quadrant

```
if A ≥ arousal_high  and V ≥ valence_neutral_lo   →  candidate: hidden_anxiety  (see 5.3)
if A ≥ arousal_high  and V <  valence_neutral_lo  →  stress
if A <  arousal_high and V ≥ valence_neutral_lo   →  calm
if A <  arousal_high and V <  valence_neutral_lo  →  (unlabelled — low arousal, negative valence)
```

`excitement` is the high-arousal / clearly-positive case: `A ≥ arousal_high` and
`V ≥ valence_positive_hi`. It and `hidden_anxiety` share a quadrant and are separated by
*how positive* the expression is and by §5.3's sustain requirement — excitement is
congruent activation, hidden anxiety is masked activation.

### 5.2 Discordance index

Report a continuous measure, not only a flag — the evaluation needs something to correlate
against a reference:

```
A_expressed = Σ_i r_i · a_i / Σ_i r_i      over i ∈ {face, speech}   # §2.1 arousal column
D           = A − A_expressed                                        # physiological minus expressed
```

`D > 0` means the body is more activated than the face and voice admit. `D` is the project's
headline output. It is defined even when no state label fires.

### 5.3 Hidden anxiety fires only on a conjunction

```
hidden_anxiety  ⟺   A ≥ arousal_high
                AND V ≥ valence_neutral_lo
                AND D ≥ discordance_min
                AND r_valence ≥ r_min  AND  r_arousal ≥ r_min
                AND all of the above held continuously for sustain_seconds
```

An average of "calm expression" and "high arousal" returns something bland in the middle. The
conjunction plus the sustain requirement is what makes the state expressible at all — this is
the correction to the SRS's `Ê = Σ wᵢeᵢ`, and it is the reason this document exists.

The reliability floor is not optional: a discordance claim built on a weak face read and a noisy
HR estimate is noise with a label on it.

---

## 6. Timing contract

**All internal timestamps are `time.monotonic()`.** Epoch time appears only at the logging
boundary in `logger.py`.

> ⚠️ The existing camera code uses `time.time()` throughout ([app.py](../app.py),
> [contracts.py](../cvem/contracts.py)). This must be migrated. Two clocks in a fusion engine is
> a class of bug that costs days to find. Convert once, at the logger.

Every modality reports its **window**, not just an instant:

| Modality | Rate | Window | Effective lag (window centre) |
|---|---|---|---|
| face | ~5 Hz | single frame | ~0.2 s |
| speech | 1 Hz | 4 s | ~2 s |
| rPPG | 1 Hz | 10 s | ~5 s |
| radar HR | 1 Hz | ~8 s | ~4 s |
| EEG | 1 Hz | 2 s epoch, 10 s median | ~5 s |

The fusion engine runs at `fusion.rate_hz` (1 Hz) and consumes, per modality, the most recent
estimate whose `window_end` falls inside `[t − max_age, t]`. It records which modalities
contributed and reports its own effective lag.

**Already handled — keep it that way.** SRS v2 §0 row 5 split v1's single "≤ 500 ms end-to-end"
into UI/display refresh vs. vital-sign *settling window*, correctly noting that FFT-based HR needs
a multi-second window. The table above is the concrete per-modality version of that split. Do not
let v1's flat 500 ms figure creep back into the final report.

---

## 7. Data contracts (add to `cvem/contracts.py`)

```python
@dataclass
class SpeechEmotionResult:
    label: str                      # argmax, for display
    confidence: float               # 0..1
    probabilities: dict[str, float] # full distribution — fusion needs this
    vad_active_fraction: float      # 0..1, drives reliability
    window_start: float             # time.monotonic()
    window_end: float
    ts: float

@dataclass
class ModalityEstimate:
    """The ONLY thing any modality hands the fusion engine."""
    modality: str                   # "face" | "speech" | "radar" | "rppg"
    valence: float | None           # [-1, 1]
    arousal: float | None           # [-1, 1]
    reliability: float              # 0..1
    window_start: float             # time.monotonic()
    window_end: float
    ts: float

@dataclass
class AffectState:
    valence: float | None
    arousal: float | None
    discordance: float | None       # D from §5.2
    state: str                      # calm|excitement|stress|hidden_anxiety|unavailable
    confidence: float               # min(r_valence, r_arousal)
    contributing: tuple[str, ...]   # which modalities were fresh enough to count
    ts: float
```

If these stay stable, every modality behind them can be rewritten independently. That is the
entire point of writing them down before building the second one.

---

## 8. Changes to existing code — **done, 2 August 2026**

All five landed before the speech module started, which is the only reason they were cheap:

1. ✅ **[emotion.py](../cvem/emotion.py)** — `predict()` now returns
   `(label, confidence, probabilities)`; the softmax vector is no longer discarded.
2. ✅ **[contracts.py](../cvem/contracts.py)** — `SpeechEmotionResult`, `ModalityEstimate`,
   `AffectState` added; `EmotionResult` gained `probabilities`; `SessionRecord` extended with
   speech/affect columns (all defaulted, so existing call sites still work).
3. ✅ **Timestamps → `time.monotonic()`** across `app.py` and the contracts.
   [core/logger.py](../cvem/core/logger.py) is the sole conversion point: it anchors both clocks
   at session start and emits `ts` (epoch) plus `ts_monotonic` per row.
4. ✅ **[config.yaml](../config.yaml)** — `speech`, `fusion`, `baseline`, `affect_map` sections,
   with typed loaders and defaults in [core/config.py](../cvem/core/config.py).
5. ✅ **`cvem/core/`** — `config.py` and `logger.py` extracted (Phase 0 of the handoff).
   `contracts.py` and `state.py` deliberately stayed in `cvem/`.

Verified: rPPG self-test passes unchanged (54/72/96 BPM), all modules import, logger clock
round-trip drifts 0.000 s against wall-clock.

~~**Still open for the speech module to do:** `SharedState` needs a `latest_speech_emotion` slot
and an audio ring buffer.~~ **Closed.** The slot landed with the speech module (2 Aug 2026). The
audio ring buffer was deliberately kept *inside* `SpeechPipeline` (`cvem/speech/window.py`) rather
than in `SharedState`, so the object the dashboard reads never holds recoverable speech (NFR-02).
The last piece, projecting `SpeechEmotionResult` into a `ModalityEstimate`, landed with the
fusion engine (§13).

---

## 9. Config schema (skeleton)

```yaml
fusion:
  rate_hz: 1.0
  max_age_seconds: {face: 3.0, speech: 5.0, radar: 8.0, rppg: 8.0, eeg: 4.0}
  min_axis_weight: 0.30
  arousal_high: 0.50
  valence_neutral_lo: -0.15
  valence_positive_hi: 0.40
  discordance_min: 0.40
  sustain_seconds: 8.0
  r_min: 0.50
  physiology_weights: {hr: 0.50, hrv: 0.35, br: 0.15}

baseline:
  capture_seconds: 60
  require_clean_baseline: true    # no baseline -> arousal is None, never guessed

affect_map:                       # shared by face AND speech — one source of truth
  happy:     {valence:  0.80, arousal:  0.50}
  neutral:   {valence:  0.00, arousal: -0.10}
  # ... remaining labels per §2.1
```

---

## 10. Runtime vs evaluation-only instrumentation

> **Amended 1 December 2026 (SRS v2.2 §0.4).** EEG moved from the right column to the left: it
> is now a runtime arousal modality and does produce a `ModalityEstimate` (arousal only). The
> team accepted that the runtime is then not strictly contactless. The oximeter / ECG strap and
> self-report stay evaluation-only. The EMG confound below is handled at runtime by the EEG
> validity gate, which reports "muscle" and drops EEG from fusion while the subject talks.

**Original boundary (2 August 2026).** The product is contactless; the validation is not.

| Runtime (shipped, contactless) | Evaluation-only (lab bench, never in the pipeline) |
|---|---|
| camera → face emotion + rPPG | pulse oximeter / ECG chest strap → HR + HRV reference |
| microphone → speech emotion | EEG headset → arousal/valence reference |
| mmWave radar → HR + BR | self-report (SAM / PANAS) after each trial |

EEG and the oximeter **must not** acquire a `ModalityEstimate` or appear in the fusion engine.
The moment a contact sensor enters the runtime path, the word "Contactless" in the project title
becomes false and the thesis is undefended.

Two known confounds to design around, not discover later:

- **EEG is EMG-contaminated during speech and facial expression.** Jaw movement and brow
  activity inject muscle artifact into exactly the frontal channels used for valence. Plan trials
  with silent segments, or accept EEG as an arousal reference only.
- **A fingertip pulse oximeter does not give usable HRV.** Consumer units smooth and rarely
  expose beat-to-beat RR intervals. RMSSD in §2.3 requires an ECG strap that exposes RR.

---

## 11. Deliberately not specified yet

- **Exact circumplex constants** — §2.1 values are seeds, calibrated against live software and
  self-report, not settled on paper.
- **Per-subject calibration beyond the §2.3 baseline** — parked until there is data.
- **A learned projection** (replacing the hand-set `affect_map` with a fitted model) — future
  work, and honestly out of scope for the time available.
- **Radar BR band and frame parsing** — belongs in the radar module's own doc.
- ~~**Alert integration**~~ — done 2 Dec 2026: `cvem/alerts.py` raises an alert for
  `hidden_anxiety` (immediately, since §5.3 already sustained it) and for `stress` held for
  `alerts.sustained_seconds`. See §13.

Writing these down now would not reduce risk. It would only delay the speech module.

---

## 13. Implementation (2 December 2026)

Built as `cvem/fusion/`: `projection.py` (each modality → `ModalityEstimate`), `baseline.py`
(per-session HR/BR baseline), `engine.py` (§4–5, pure and clock-free) and `worker.py` (the 1 Hz
thread). The dashboard shows a **Fused affect** tile and a **Discordance** tile, and every logged
row carries `affect_state`, `valence`, `arousal`, `discordance`, `expressed_arousal`,
`affect_confidence` and `affect_contributing`. Tests: `tests/test_fusion.py`.

Decisions this document left open, and what was chosen. All are tuning unless stated.

| Question | Decision |
|---|---|
| Face / speech reliability (§3) | `certainty = 1 − H_norm²` over the mapped labels (1 for one-hot, 0 for uniform, ≈0.66 for one label at 0.7 of eight). Speech multiplies by `min(1, vad_active_fraction / fusion.speech_full_vad_fraction)`. Face bbox size and landmark stability are not used yet. |
| rPPG reliability | `fusion.rppg_reliability`: good 0.9, weak 0.5, unavailable excluded. |
| rPPG arousal | rPPG gives HR only (no beat-to-beat RR, so no RMSSD). `a = clamp(w_hr · z_hr)` with the §2.3 weights **not** renormalised, so +1 SD above baseline gives 0.5 = `arousal_high`. `baseline.hr_sd_floor_bpm` (3 bpm) stops a very steady baseline from turning noise into activation. |
| Baseline capture (§2.3) | The first `capture_seconds` *accepted* samples: rPPG HR of quality `good` only, and paused while the microphone hears speech ("seated and silent"). An interrupted baseline takes longer instead of using half the data. **Re-baseline all** restarts it (and the EEG one). `require_clean_baseline: false` lets arousal start after 10 samples, for demos only. EEG keeps its own baseline (§2.4). |
| Axis reliability `r_valence`, `r_arousal` | `min(1, Σ rᵢ)` over the modalities used. More agreeing evidence, more confidence. `confidence = min(r_valence, r_arousal)`. |
| Expressed arousal | Same gate as the axes (`min_axis_weight`). Face/speech arousal is routed only here, enforced by modality name (`contracts.VALENCE_MODALITIES` / `AROUSAL_MODALITIES`), so §1.1 cannot be broken by a projection bug. |
| Excitement vs hidden anxiety (§5.1/§5.3) | Hidden anxiety additionally needs `V < valence_positive_hi`. A clearly positive expression over high arousal is congruent activation, i.e. excitement. |
| States the four labels do not cover | New state `unlabelled`: low arousal with negative valence (§5.1), and high arousal with neutral-ish valence that is not (yet) sustained discordance. The Discordance tile shows the hidden-anxiety conjunction counting up (`hidden anxiety? 3/8 s`). |
| "Continuously" (§5.3) | Every 1 Hz update must satisfy the conjunction; one failing update, or a gap of more than 3 s between updates, restarts the clock. |
| Where fusion runs (§6) | Its own thread at `fusion.rate_hz`, reading `SharedState`. The HR worker logs the fused state only while it is fresh (≤ 2 fusion periods old). |
| Effective lag (§6) | `AffectState.lag_seconds` = now − reliability-weighted mean window centre of the modalities used. |

`AffectState` gained defaulted fields (`expressed_arousal`, `reliability_valence`,
`reliability_arousal`, `held_seconds`, `lag_seconds`, `reason`); the §7 fields are unchanged.

Not done yet: the §12 degradation ablation (fixed-weight vs reliability-weighted), calibration of
the §2.1 constants against self-report.

**Alerts (added later, 2 Dec 2026).** `cvem/alerts.py` consumes `AffectState` (only while fresh)
and raises the `affect` alert for any state in `alerts.affect_states` (default `stress`,
`hidden_anxiety`). `stress` must hold for `alerts.sustained_seconds`; `hidden_anxiety` alerts on
the first update that carries it, because the engine has already held the conjunction for
`fusion.sustain_seconds` and a second hold would only put the banner behind the tile. The engine
itself is unchanged.

---

## 12. Definition of done for the contribution

The build is not the contribution. These are:

1. **Discordance works end to end** — `D` computed live from ≥2 independent modalities per axis.
2. **A degradation ablation** — dim lighting, babble noise, head rotation; show reliability-weighted
   fusion degrades more gracefully than fixed-weight fusion. This is the graph the project needs.
3. **Reference agreement** — contactless HR vs oximeter/ECG; `D` and arousal vs EEG and self-report.
4. **A pre-registered protocol** — subject count, conditions, references, and success criteria
   written down *before* collection. Cheapest credibility available; also what stops a null
   result from turning into post-hoc storytelling.

On (3): SRS v2 §0 row 2 downgraded vitals validation to trend-based ("HR rises after exertion")
*because no reference instrument existed*. With an oximeter/ECG strap procured, numeric HR
agreement is back on the table and v2 row 2 should be revised alongside row 3. Reinstate the
numeric claim **for HR only** — BR still has no reference instrument unless a respiration belt is
bought, and emotion never will have one in the clinical sense. Do not let one restored reference
tempt a blanket restoration of v1.0's accuracy table.

Four modalities at 70 % with no ablation is a weaker capstone than three at 95 % with all four
of the above. **Once the ablation starts, feature scope freezes** and new modalities become
Future Work, in writing.
