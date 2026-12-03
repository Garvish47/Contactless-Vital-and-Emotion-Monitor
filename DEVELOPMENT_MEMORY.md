# CVEM Development Memory

Rolling record of what changed and why. Newest session first. Intended to let
another engineer understand the state of the project without reading every diff.

---

# Session — 2 December 2026 (cleanup + picker colours)

**Objective:** Close three stale debt/TODO items and make the dropdown pickers
readable on the dark theme.

## Completed

- **Stale venvs:** checked for `.venv-DEAD-linux312/` and
  `cvem/.venv-DEAD-msys311/`. Neither exists any more (nor anywhere within four
  levels of the project). Nothing deleted; the live `.venv/` untouched. The
  `.venv-DEAD-*/` line in `.gitignore` is now inert and was left in place.
- **HR worker stop path:** already done. `HRWorker` (`cvem/workers.py`) has
  `start()` / `stop()` with a join, and `Dashboard.shutdown()` calls it. The
  Technical Debt entry was stale, now marked resolved.
- **Microphone picker:** already exists (`mic_device` CHOICE control, options
  from the async device scan). TODO and the "no device picker yet" assumption
  marked done.
- **Picker text colour (fix):** `cvem/ui/dashboard.py` style setup. The ttk
  `clam` theme maps readonly comboboxes to a light grey field via
  `style.map`, which overrides `style.configure`, so the light `TEXT`
  foreground sat on near-white. Added an explicit `style.map("TCombobox", ...)`
  for readonly/disabled field, text, selection and arrow colours, and
  option-database entries for the open dropdown list
  (`*TCombobox*Listbox.*`), which ttk styles do not reach. Applies to every
  picker (camera, microphone, EEG source, scenarios).

## Files Modified

| Path | Change |
|---|---|
| `cvem/ui/dashboard.py` | Combobox state map + dropdown list colours. |
| `DEVELOPMENT_MEMORY.md` | This entry; stale debt/TODO items marked resolved. |

## Verification performed

- Full suite: **139 passed** (Python 3.13, Linux, copy of this tree).
- Rendered a readonly combobox under Xvfb with the old and new styling: old
  shows a light grey field with invisible text; new shows the dark panel with
  readable text. Not yet eyeballed on Windows.

## Rollback Notes

Remove the `style.map("TCombobox", ...)` call, the extra `configure` keys and
the five `root.option_add` lines in `Dashboard.build()`.

---

# Session — 2 December 2026 (threshold alerting)

**Objective:** Build threshold alerting (SRS FR-13, camera requirements C10), the
last missing core feature. `alerts:` had been in `config.yaml` since the camera
MVP with nothing reading it.

---

## Completed

- `cvem/alerts.py`: `AlertEngine`, pure and clock-free, three alerts:
  `hr_high` / `hr_low` on the HR the HR tile shows, and `affect` on sustained
  `stress` or `hidden_anxiety` from the fusion engine.
- Runs inside the HR worker's 1 Hz tick, publishes `SharedState.active_alerts`,
  and logs the active kinds per row as `SessionRecord.alerts` (e.g. `"hr_high,affect"`).
- Dashboard: a one-line **ALERT** strip laid over the top 24 px of the video,
  most severe first (`ALERT  HR 132 > 120 bpm  ·  STRESS`). It is placed, not
  packed, so the window height does not change; with no alert it is removed.
- 20 new tests (`tests/test_alerts.py`); full suite 139/139 (was 119/119).
- No BR alert: radar and breathing rate are deferred.

## Files Created

| Path | Reason |
|---|---|
| `cvem/alerts.py` | `AlertEngine`, `Alert`, `banner_text`. |
| `tests/test_alerts.py` | Sustain, single spikes, dropouts, clear/hysteresis, quality filter, affect states, config, log field. |

## Files Modified

- **`cvem/core/config.py`, `config.yaml`**: `AlertConfig` gains `enabled`,
  `clear_seconds` (3), `hr_qualities` (`good`, `weak`) and `affect_states`
  (`stress`, `hidden_anxiety`; `[]` turns the affect alert off).
- **`cvem/workers.py`**: HR worker owns an `AlertEngine`, feeds it the selector
  output and the fused state (only while fresh), publishes and logs the result.
- **`cvem/state.py`**: `active_alerts`.
- **`cvem/contracts.py`**: `SessionRecord.alerts` (defaulted).
- **`cvem/ui/widgets.py`, `theme.py`, `dashboard.py`**: `AlertBanner`,
  `ALERT_BG`, `FONT_ALERT`, refreshed on the 2 Hz tile clock.
- Docs: `README.md`, `docs/README.md`, SRS FR-13, camera FR C10,
  `fusion_contract.md` §11 and §13.
- **Not touched:** `cvem/fusion/engine.py`, `cvem/fusion/worker.py`,
  `tests/test_fusion.py` (a caption fix for those may be applied by hand).

## Architecture Decisions

**1. Debounced both ways.** An alert raises only after its condition has held
for `sustained_seconds` (one reading never raises one), and clears only after
the condition has been absent for `clear_seconds`, so HR hovering at 120 cannot
make the strip flicker. A missing reading neither breaks nor extends a hold
unless the gap is over 3 s, so a one-second rPPG dropout does not restart a
ten-second clock. An alert whose data stops arriving clears after
`clear_seconds`: an alert about a reading nobody is taking is not true now.

**2. HR alerts use what the HR tile shows** (vitals selector output), with
`good` and `weak` allowed by default, so the strip never contradicts the tile.
Set `alerts.hr_qualities: [good]` if weak readings cause false alarms.

**3. Hidden anxiety alerts immediately, stress after `sustained_seconds`.**
The fusion engine already holds the hidden-anxiety conjunction for
`fusion.sustain_seconds` (8 s). Holding it again would put the strip 10 s behind
the Fused affect tile. `stress` (negative expression with raised physiological
arousal, i.e. the "negative-affect agreement" FR-13 names) has no hold of its
own in fusion, so it gets one here.

**4. Hosted in the HR worker, not its own thread.** It is a few comparisons a
second on data that worker already holds, and the worker already logs. If the
HR worker stops, the dashboard hides the strip rather than showing a stale one.

**5. Strip over the video, not a new row.** The window is near full height.
The strip is a `place()`d label over the video's top edge (the only filled
colour in the theme, deliberately), so raising or clearing an alert moves
nothing.

## Verification performed

- `python -m pytest`: 139 passed, on a copy of the project in a Linux container
  (Python 3.13). Not run in the Windows `.venv`.
- `AlertBanner` exercised under Xvfb with a real `VideoPanel`: shows over the
  frame, window size unchanged, hides cleanly. **The full dashboard was not
  opened**, so one live run on Windows is still needed.

## Known Limitations

- `hr_min` (40) is below what rPPG can read (band starts at 42 bpm), so the low
  alert can only fire from radar, which is deferred. Kept for when it returns.
- No sound, no acknowledgement/latching: an alert lasts as long as its
  condition. A past alert is visible only in the exported log (`alerts` column).
- Thresholds are fixed numbers, not relative to the session baseline.

## Rollback Notes

Delete `cvem/alerts.py` and `tests/test_alerts.py`; remove the `AlertEngine`
lines from `workers.py`, `AlertBanner` from `widgets.py` and `dashboard.py`.
The config, contract and state additions are defaulted and can stay.

---

# Session — 2 December 2026

**Objective:** Build the fusion engine (docs/fusion_contract.md §4–5): every live
modality projected into valence × arousal, the discordance index `D`, and the
sustained hidden-anxiety rule, shown on the dashboard and logged. Also close the
§8 "still open" item for speech.

> Note: this file has no entries for the radar (29 Nov) and EEG (1 Dec) sessions.
> Their records are in `docs/radar_module.md` and `docs/eeg_module.md`.

---

## Completed

- `cvem/fusion/` package: projections, per-session physiological baseline, the
  engine, and a 1 Hz worker.
- Speech → `ModalityEstimate` (`project_speech`). The `SharedState` slot already
  existed; the audio ring buffer deliberately stays inside the pipeline (NFR-02),
  so §8's open item is closed without moving it.
- Dashboard: **Fused affect** and **Discordance** tiles at the top of the column,
  a **Fusion → Re-baseline all** button, and a `fusion` item in the status bar.
- Session log: every row now carries the fused state while it is fresh.
- 25 new tests; full suite 119/119 (was 94/94).

## Files Created

| Path | Reason |
|---|---|
| `cvem/fusion/__init__.py` | Package map. |
| `cvem/fusion/projection.py` | Face / speech / rPPG / radar / EEG → `ModalityEstimate`. Probability-weighted circumplex mean, entropy-based certainty. EEG reuses `eeg.estimator.as_modality_estimate`. |
| `cvem/fusion/baseline.py` | `PhysioBaseline`: mean/SD over the first `baseline.capture_seconds` accepted samples, SD floor, refuses repeats and pre-reset samples. |
| `cvem/fusion/engine.py` | `FusionEngine`: staleness gate, weighted mean per axis, `min_axis_weight`, `A_expressed`, `D`, quadrant labels, sustain clock. Pure, clock-free. |
| `cvem/fusion/worker.py` | `FusionWorker`: reads `SharedState` at `fusion.rate_hz`, feeds baselines, publishes `latest_affect` / `latest_estimates` / `affect_trend`. |
| `tests/test_fusion.py` | Projections, baseline, gating, §1.1, quadrants, sustain, worker + logging. |

## Files Modified

- **`cvem/contracts.py`**: `AFFECT_STATES` gains `unlabelled`; new
  `VALENCE_MODALITIES` / `AROUSAL_MODALITIES`; `AffectState` gains defaulted
  `expressed_arousal`, `reliability_valence`, `reliability_arousal`,
  `held_seconds`, `lag_seconds`, `reason`; `SessionRecord` gains defaulted
  `expressed_arousal`, `affect_confidence`, `affect_contributing`.
- **`cvem/state.py`**: `latest_affect`, `latest_estimates`, `affect_trend`.
- **`cvem/core/config.py`, `config.yaml`**: `fusion.speech_full_vad_fraction`,
  `fusion.rppg_reliability`, `fusion.radar_reliability`,
  `baseline.hr_sd_floor_bpm`, `baseline.br_sd_floor_bpm`.
- **`cvem/workers.py`**: HR worker logs the fused state when ≤ 2 fusion periods old.
- **`cvem/ui/dashboard.py`**: fusion worker lifecycle, two tiles, button, status
  item. The **Session** tile was removed to keep the column height down: its row
  count was already in the status bar, and dropped reads moved there (`drop`).
- Docs: `fusion_contract.md` (§4 includes EEG, §8 closed, new §13), `eeg_module.md`
  §10, `docs/README.md`, `README.md`.

## Architecture Decisions

**1. Fusion runs on its own thread, not inside the HR worker.** The HR worker
already logs once a second and was the obvious host, but then `fusion.rate_hz`
would be meaningless and fusion would stall whenever rPPG did. The HR worker
reads `latest_affect` and logs it only while fresh, so a stopped fusion thread
shows as empty columns, not as a repeated stale state.

**2. §1.1 is enforced by modality name in the engine, not by the projections.**
Face and speech hand over their circumplex arousal in `ModalityEstimate.arousal`
(the contract's shape), and the engine routes anything from `face`/`speech` to
`A_expressed` only. A projection bug cannot leak expression into fused arousal.

**3. Hidden anxiety needs `V < valence_positive_hi`.** §5.3's conjunction alone
would call a beaming face over a fast heart "hidden anxiety". §5.1 says the two
share a quadrant and are separated by how positive the expression is, so a
clearly positive expression is excitement.

**4. `unlabelled` is a state.** §5.1 already had an unlabelled quadrant, and
high arousal with neutral expression that has not held for `sustain_seconds`
needs a name that is not a guess. The tile shows `NO LABEL` plus the point on the
plane, and the Discordance tile shows the hidden-anxiety timer counting.

**5. The HR baseline is counted in accepted samples and pauses during speech.**
rPPG `good` readings only, none while VAD hears speech. An interrupted baseline
finishes later instead of averaging over half a minute. Until it exists, arousal
from rPPG is `None` and the tile says `HR baseline NN%`.

**6. rPPG arousal is HR only, and uses the contract's weights un-renormalised.**
There is no HRV from a spectral rPPG estimate. `a = clamp(0.5 · z_hr)`, so +1 SD
above baseline already reaches `arousal_high`. With the 3 bpm SD floor that is
+3 bpm or more. Expect to tune `physiology_weights.hr` and the floor on real data.

## Verification performed

- `python -m pytest`: 119 passed (94 existing unchanged + 25 new), run on a copy
  of the project in a Linux container with Python 3.13. Not run in the Windows
  `.venv`.
- Dashboard tile functions exercised headless with stubbed Tk/camera imports for
  every state (`unavailable` with baseline progress, calm, the sustain counter,
  hidden anxiety, stress). **The Tk window itself was not opened**, so the tile
  column height and the new tiles' look need one live run.

## Known Limitations

- Face reliability ignores bbox size and landmark stability (§3 lists them); the
  analyzer does not publish them yet.
- Every constant (certainty exponent, reliabilities, SD floors, weights) is a
  seed. The §12 ablation and calibration against self-report are not done.
- ~~`hidden_anxiety` is not wired to `alerts:`~~ done later the same day, see the alerting session above.
- The real MindWave session is still deferred, so EEG has only been fused from the
  simulator in tests.

## Rollback Notes

Delete `cvem/fusion/` and `tests/test_fusion.py`; in `dashboard.py` remove the
`FusionWorker` lines, the two tiles, the Fusion group and the status item (and
restore the Session tile). Contract, state and config additions are all
defaulted and can stay.

---

# Session — 3 August 2026

**Objective:** Replace the Streamlit dashboard with a lightweight UI, to give the
processing budget back to the modules. Streamlit was visibly contending for CPU,
and its camera feed accumulated latency the longer it ran.

---

## Completed

- Benchmarked the UI question before answering it (`scripts/bench_ui.py`, `docs/ui_benchmark.md`).
- Replaced `streamlit-webrtc` with a direct `cv2.VideoCapture` thread that never queues.
- Built a Tk dashboard with fixed-geometry containers and a data-driven control registry.
- Found and fixed a camera-backend fault that predated this work and was silently disabling the latency guarantee.
- Deleted `app.py`; dropped `streamlit`, `streamlit-webrtc` and `av`.

## Files Created

| Path | Reason |
|---|---|
| `cvem/capture.py` | `CameraCapture` — owns the device on its own thread, publishes only the newest frame. |
| `cvem/analysis.py` | `VideoAnalyzer` — the old webrtc frame callback, with per-stage toggles, per-stage failure isolation, and a published annotated frame. |
| `cvem/workers.py` | `HRWorker` — the 1 Hz rPPG + logging loop, previously a `@st.cache_resource`-returning-bool with no stop path. |
| `cvem/ui/theme.py` | Flat colours, fixed fonts, fixed geometry constants. |
| `cvem/ui/registry.py` | `TileSpec` / `ControlSpec` — declarative, imports no tkinter. |
| `cvem/ui/widgets.py` | `VideoPanel`, `Tile`, `ControlBar`, `StatusBar`. |
| `cvem/ui/dashboard.py` | The window: owns devices and workers, three paint loops. |
| `main.py` | Entry point. |
| `scripts/bench_ui.py` | UI/capture benchmark: headless / cv2 / tk / attach-to-Streamlit. |
| `docs/ui_benchmark.md` | Every measurement, including the ones that were wrong first. |

## Files Deleted

| Path | Reason |
|---|---|
| `app.py` | Replaced by `main.py` + `cvem/ui/`. Recoverable via `git show HEAD:app.py` (the working-tree copy had uncommitted speech wiring, all of which is reproduced in the new UI). |

## Dependencies

**Removed:** `streamlit`, `streamlit-webrtc`, `av`.
**Added:** `pillow` (was transitive; `ImageTk` is now load-bearing), `psutil` (benchmark only, not imported at runtime).

---

## Architecture Decisions

**1. The UI toolkit was chosen on functionality, because cost was not separable.**
Measured over three round-robin rounds, each mode in its own process, both shells
paced to the same display rate: headless 203.4 % of one core, OpenCV 218.0 %,
Tk 208.5 %. The headless floor alone varied 168 %→227 % across identical rounds,
so the shell deltas sit inside the noise; the only clean difference is paint cost
(6.1 ms vs 7.7 ms — about 0.6 % of the machine). Tk was chosen for real widgets,
since the control set will grow with each module.

**2. The saving came from deleting webrtc, not from deleting Streamlit's widgets.**
Every frame previously crossed four VP8 codec operations to travel between two
processes on the same machine. Direct capture is one memcpy.

**3. Latency is bounded by refusing to queue.**
`streamlit-webrtc` with `async_processing=True` queues frames the callback cannot
keep up with, so delay grows without bound — this is the accumulating lag that
prompted the rewrite, and it is why the Streamlit server measured *lower* CPU
(96.3 % of one core) than the replacement: it was only processing a fraction of
the frames. `CameraCapture` keeps one frame and overwrites it. Same drop-on-backlog
rule the speech pipeline already used for audio windows.

**4. Containers are fixed-geometry and readings are total.**
Every tile has an explicit size with `grid_propagate(False)`, and every `read()`
returns a `Reading` for the no-data case rather than returning nothing. A module
that is off, loading or broken shows `---` plus a reason in exactly the same
pixels. The video panel is built at its final size, so losing the camera swaps in
a placeholder instead of collapsing and reflowing the window.

**5. Controls are data, not layout.**
`dashboard.py::_control_groups()` returns `ControlSpec`s; `ControlBar` builds
whatever it is given, one row per group. Adding a knob for a new module is a list
entry. This was explicitly requested — the control set is expected to churn.

**6. Three paint clocks, not one.**
Video 20 Hz, tiles 2 Hz, status 1 Hz. Repainting six tiles at video rate would be
~540 widget writes a second to display values that change once a second.

---

## Two faults found that predated this work

**The camera backend was chosen on the wrong measurement, and silently disabled
the latency guarantee.** `CameraCapture` initially preferred `CAP_DSHOW` because
it reached its first frame in 47 ms against MSMF's ~250 ms. Measured properly the
same afternoon, raw OpenCV with no project code involved:

| backend | sustained | `read()` median | `CAP_PROP_BUFFERSIZE` |
|---|---|---|---|
| DSHOW | **1.0 fps** | **1011.6 ms** | **-1 — accepted then ignored** |
| MSMF | **29.8 fps** | 31.3 ms | **1 — honoured** |

DirectShow accepts `CAP_PROP_BUFFERSIZE` and does nothing with it. Since that
property is what bounds latency to one frame, the module's central guarantee was
not in force under its own preferred backend. Order is now MSMF-first, and
`_open()` **validates** each backend by measuring its delivered rate and rejecting
anything under 10 fps — a hardcoded preference is a guess about someone else's
driver stack, and this one was wrong on the machine it was written on within a
single afternoon. The winning backend is shown in the Camera tile.

**Enumerating microphones on a timer wedged the UI.** `list_input_devices()`
documents that it opens a stream per device and that callers should cache it. The
first version of `ControlBar.sync()` called every control's `options()` on each
1 Hz refresh, so the app opened and closed an audio stream per microphone every
second while the speech pipeline wanted the same hardware. `sync()` now reads
cached values only; `refresh_options()` is explicit and runs on a worker thread.

---

## Measurements

| What | Result |
|---|---|
| Capture, sustained | 30.0 fps, 0 dropped reads |
| Analysis, machine otherwise quiet | 29.2 fps |
| Analysis, under heavy background load | 11.5 fps — capture still 30 fps, still 0 dropped reads |
| Per-stage wall time | landmarks 14.7 ms · emotion 21.7 ms (every 6th frame) · overlay 1.7 ms · rPPG 0.10 ms |
| Video paint | 7.90 ms total (`paste` 5.30 · `fromarray` 1.20 · Tk update 1.11 · cvtColor 0.28) |
| Rebuilding PhotoImage instead of `paste` | 28.26 ms — 3.5× worse, so the buffer is reused |
| Tk `after(25 ms)` actual | 31.1 ms mean — 30 fps display is unreachable, hence `VIDEO_FPS = 20` |
| RAM: Streamlit server vs new pipeline | 2,563 MB vs 462 MB |

The degradation row is the important one: under contention the feed kept running
at full rate and analysis simply skipped frames, which is the designed behaviour.

---

## Known Limitations

- Display is 20 fps, not 30. Tk's timer granularity plus a 7.9 ms paint makes 30
  unreachable; analysis is unaffected and still sees every frame.
- `list_cameras()` cannot enumerate properly through OpenCV — it opens indices 0-4
  and keeps whatever answers. Slow, so it runs once at startup on a worker thread.
- CPU with camera *and* speech running together is still unmeasured (carried over).
- The benchmark's absolute CPU figures are inflated by background load; only the
  per-process deltas are trustworthy.

---

## Rollback Notes

1. `git show HEAD:app.py > app.py`
2. Restore `streamlit`, `streamlit-webrtc`, `av` in `requirements.txt`; `pip install -r requirements.txt`.
3. Delete `main.py`, `cvem/ui/`, `cvem/capture.py`, `cvem/analysis.py`, `cvem/workers.py`.

`SharedState`, `contracts.py` and every module under `cvem/` behind them are
unchanged, so the old app runs against them as before. Note that the restored
`app.py` is the last *committed* version and predates the speech wiring.

---

# Session — 2 August 2026

**Objective:** Stand up the speech emotion modality end to end (Phase 0–5 of
`Speech_Module_Handoff.md`), on top of the contracts fixed in
`docs/fusion_contract.md`.

---

## Completed

- Rebuilt the development environment from scratch (no working venv existed on this machine).
- Verified the pre-existing camera stack still runs on a much newer dependency set.
- Benchmarked both candidate SER models and settled the model choice with measurements.
- Built the speech module: capture → VAD → windowing → SER → EMA → SharedState → UI.
- Added per-inference JSONL diagnostics, an offline model prefetch script, and 8 unit tests.
- Verified end to end: synthetic tests, real microphone, and known-label speech WAVs.

---

## Files Created

| Path | Reason |
|---|---|
| `cvem/speech/__init__.py` | Package docstring / layer map. |
| `cvem/speech/window.py` | `AudioWindowBuffer` + `AudioWindow`. The pure, testable core: a bounded ring of chunks paired with their VAD verdicts. |
| `cvem/speech/capture.py` | `MicCapture` — sounddevice 16 kHz mono float32, bounded queue, drop-oldest on overflow. |
| `cvem/speech/vad.py` | `SpeechDetector` — Silero VAD, enforces the 512-sample chunk rule and exposes `reset()` for its LSTM state. |
| `cvem/speech/ser.py` | `SpeechEmotionRecognizer` — the project's only import site for speechbrain/transformers. Two backends, one interface. |
| `cvem/speech/pipeline.py` | `SpeechPipeline` + `EmaSmoother`. Owns both threads, the gate, smoothing and publication. |
| `cvem/core/inference_log.py` | `InferenceLog` — append-only rotating JSONL for per-inference debugging. |
| `scripts/fetch_models.py` | One-shot prefetch of all four models so runtime needs no network. |
| `tests/test_speech_pipeline.py` | 8 tests: ring buffer, EMA, VAD gating, thread lifecycle. No mic, no model. |
| `DEVELOPMENT_MEMORY.md` | This file. |

## Files Modified

**`cvem/state.py`** — added `latest_speech_emotion`, `speech_trend`,
`speech_listening`, `speech_vad_active` under the existing lock discipline.
Raw audio deliberately does *not* live here; it stays inside the pipeline's
bounded ring so the object the dashboard reads never holds recoverable speech.

**`cvem/core/config.py` / `config.yaml`** — added `speech.stale_seconds` (EMA
reset after silence) and `speech.num_threads` (measured, see below). The rest of
the `speech:` block already existed.

**`app.py`** — speech pipeline singleton (constructed, not started); microphone
toggle; speech metric tile; mic/latency status captions; `SessionRecord` now
carries `speech_emotion` / `speech_confidence` when fresh. Stale module docstring
and the "Slice 2" video overlay corrected.

**`requirements.txt`** — speech block with pinned torch stack and the reason for
each pin written inline.

**`.gitignore`** — `logs/`, `wav2vec2_checkpoints/`, `.venv-DEAD-*/`.

## Files Renamed

| Old | New | Reason |
|---|---|---|
| `.venv/` | `.venv-DEAD-linux312/` | A **Linux** venv (`/usr/bin/python3.12`, paths under `/media/gg/…`), 1.2 GB, non-functional on Windows. Renamed rather than deleted so the decision is reversible. Safe to delete. |
| `cvem/.venv/` | `cvem/.venv-DEAD-msys311/` | An msys2 py3.11 venv created *inside the package directory* — its own `pyvenv.cfg` shows it was aimed at `CVEM\CVEM\.venv` and landed here via the case-insensitive path collision between the `CVEM` project dir and the `cvem` package. |

## Dependencies

**Added:** `torch==2.8.0`, `torchaudio==2.8.0` (CPU wheel index),
`speechbrain==1.0.3`, `transformers>=4.40,<5`, `silero-vad>=6.0`,
`sounddevice>=0.5`, `soundfile>=0.13`.

**Reason for the exact pins** — this is the single most important thing in this
document, because the obvious "just install the latest" fails in two different
ways:

- `speechbrain 1.1.0` registers deprecation-redirect `LazyModule`s in
  `sys.modules`. Any `inspect.getmodule()` call anywhere touches their
  `__file__`, which triggers an import of `speechbrain.integrations.k2_fsa`;
  `k2` has no Windows wheels, so it raises. `hyperpyyaml` calls `pydoc.locate()`,
  so the model never loads. Stubbing the offending module just moves the failure
  to the next one — it is not fixable from outside the library.
- `speechbrain 1.0.3` avoids that but calls `torchaudio.list_audio_backends()`,
  which torchaudio **removed in 2.9**.

The only intersection is `speechbrain 1.0.3` + `torchaudio 2.8`. Do not bump
either without re-running the tests and a live smoke test.

---

## Architecture Decisions

**1. Corrected the handoff's pipeline order.**
The handoff diagram reads `mic → VAD → 4 s window → SER`, which means filtering
silence out of the stream and windowing what remains — that hands the model
spliced, discontinuous audio. Implemented instead as
`mic → ring buffer → 4 s window → VAD gates the window → SER`, so the audio the
model sees is always contiguous. VAD is a gate, not a filter.

**2. VAD runs once per chunk, not once per window.**
At a 4 s window with a 1 s hop, windows overlap 75 %, so per-window VAD would do
the same work four times. Each chunk is judged once on arrival and the verdict is
stored beside it; a window's speech fraction is then a mean over stored booleans.

**3. Two threads, not one.**
The PortAudio callback only enqueues. An *ingest* thread drains at ~31 chunks/s
and runs VAD; an *inference* thread wakes once per hop. One thread cannot do both
— it would stop draining for the ~620 ms it is inside the model. The split also
gives drop-on-backlog for free: the inference thread always takes the newest
window, so a missed hop is skipped rather than queued.

**4. EMA resets after silence.** *(the handoff left this open)*
Alternatives were freeze-and-resume or decay-to-uniform. Freezing means someone
who spoke angrily, fell silent for a minute, then said something neutral would
still be shown as angry. Reset after `speech.stale_seconds` matches the rule the
dashboard already applies to face emotion and HR.

**5. Microphone opens on an explicit toggle, not on page load.**
`config.yaml` has `speech.enabled: true`, which is honoured as "the module is
available". The pipeline is constructed but not started; capture begins only when
the user turns it on. The camera is gated by the browser's own permission prompt
and START button — a server-side PortAudio stream has no equivalent, and would
otherwise record from the moment the page loaded with nothing on screen saying so.

**6. Two log sinks, not one.**
`SessionLogger` (in-memory, exported on click) keeps the user-facing summary;
`InferenceLog` (JSONL, flushed to disk) carries per-inference window bounds, full
probability vectors, VAD fraction, latency and model name. Merging them would put
a probability vector per second into RAM for the whole session and lose it all if
the process died — precisely when the trace matters.

**7. Skipped the handoff's `core/` extraction as specified — it was already done
differently and better.** `docs/fusion_contract.md` §8 had already moved
`config.py` and `logger.py` into `cvem/core/`. Nothing further was needed.

---

## Measurements (all on i5-11320H, 4 cores, torch 2.8, 4 s window)

| What | Result |
|---|---|
| SER — SpeechBrain wav2vec2-IEMOCAP, isolated | **404 ms** median (p90 457) |
| SER — superb/wav2vec2-base-superb-er, isolated | **406 ms** median (p90 483) |
| SER inside the running pipeline (VAD concurrent) | **~620 ms** median (610–655), 0 skipped windows |
| Thread scaling — 1 / 2 / 3 / 4 torch threads | 619 / 617 / 620 / 622 ms — **no parallelism at all** |
| Silero VAD | 0.42 ms per 512-sample chunk (~1.3 % of one core) |
| Model load (SER, cached) | ~8 s first construction |

**Two findings that changed decisions:**

- An earlier Phase-0 spike measured SpeechBrain at **1060 ms** and led to a
  recommendation to widen the hop to 2 s. That number was wrong: the spike called
  `classify_batch` without `eval()` or `no_grad()`, so it built and discarded an
  autograd graph through a frozen 94 M-parameter encoder. With both in place the
  two models are within 2 ms of each other. **The accurate model is therefore free
  — the hop stays at 1 s and no trade-off was needed.** If speech inference ever
  suddenly overruns its hop, check `no_grad` first.
- Because the model does not parallelise, `speech.num_threads: 1` costs speech
  nothing and leaves three cores for MediaPipe, rPPG and Streamlit. This is the
  main mitigation for CPU contention once both modalities run together.

---

## Verification performed

- `tests/test_rppg_synthetic.py` — passes unchanged (54→53.6, 72→72.1, 96→95.8 BPM).
- `tests/test_speech_pipeline.py` — 8/8 pass.
- Real microphone, 20 s headless: model loaded, 0 dropped chunks, 0 PortAudio
  overflows, VAD correctly reported silence, mic released on stop.
- Real Silero + real SER driven from labelled WAVs: `anger.wav` → **angry**,
  `neutral.wav` → **neutral**.
- `scripts/fetch_models.py` — all four models resolve.
- `streamlit run app.py` — serves HTTP 200, no errors.

---

## Environment notes (Windows-specific, all resolved)

- **`WinError 1314` on first model load.** SpeechBrain symlinks from the HF cache
  into `savedir`; Windows needs elevation or Developer Mode. Fixed with
  `local_strategy=LocalStrategy.COPY` in `ser.py`.
- **`raw.githubusercontent.com` and `objects.githubusercontent.com` time out on
  this network** (pypi, github.com and huggingface.co are all fine). This breaks
  EmotiEffLib's ONNX download — i.e. it breaks the *existing camera module* on a
  fresh clone, independently of speech. `scripts/fetch_models.py` falls back to a
  jsDelivr mirror of the same commit.
- **The 16 kHz capture is delegated, not achieved.** The default input device is
  44100 Hz native; WASAPI shared mode resamples in the OS. This is fine, but the
  handoff's stated rationale for "capture at 16 kHz, never resample" does not hold
  on Windows.

---

## Assumptions

- Same-machine operation. Video comes from the browser, audio from the server's
  PortAudio device; they diverge if the app is ever served remotely.
- Default input device is the intended microphone (no device picker yet).
  *(Superseded 2026-12-02: the Tk dashboard has a Microphone picker.)*
- IEMOCAP's `hap` covers the `excited` class, per the usual convention.
- Reported accuracies (78.7 % / 62.6 %) come from different eval protocols and
  are not directly comparable.

---

## Known Limitations

- The SER model is trained on *acted* IEMOCAP speech and will do noticeably worse
  on spontaneous speech. `srs_v2.md:325` already prescribes the mitigation: demo
  with read prompts, report as indicative.
- Only 4 emotion classes vs the face model's 8. Harmless for fusion, which
  projects both into valence×arousal rather than aligning label sets.
- No device picker; no gain/AGC handling.
- `speech.confidence_threshold` marks low-confidence results in the UI but does
  not suppress them.
- CPU load with camera *and* speech running simultaneously has not yet been
  measured — only each in isolation.

---

## Technical Debt

- **The torch pin is a dead end until SpeechBrain fixes its Python 3.13 lazy-import
  bug.** No torch upgrades until then. Escape hatch: switch
  `speech.model_name` to `superb/wav2vec2-base-superb-er`, which needs neither
  speechbrain nor the pin and measured the same speed (at ~16 points lower
  reported accuracy).
- `wav2vec2_checkpoints/` lands at the project root because SpeechBrain's hparams
  hardcode a relative `save_path`. Gitignored rather than fought.
- ~~The two `.venv-DEAD-*` directories (1.26 GB total) are still on disk.~~
  Resolved: both are gone (checked 2 December 2026).
- ~~Worker threads still start via the `@st.cache_resource`-returning-bool idiom
  inherited from the HR worker; the HR worker still has no stop path.~~
  Resolved by the 3 August 2026 session: `cvem/workers.py::HRWorker` has
  `start()` / `stop()` and `Dashboard.shutdown()` calls `stop()`.

---

## TODO / Future Improvements

- Measure combined CPU load with camera + speech live; drop to the fast model if tight.
- **Record 15–20 min of read prompts in the four tones on this mic, in this room,
  and measure both models on it.** Neither published number was measured on real
  hardware in real conditions, and this is evaluation rather than training, so it
  stays in scope. It would settle the model choice far better than either benchmark.
- ~~Microphone device picker in the UI.~~ Done: "Microphone" CHOICE control in
  `cvem/ui/dashboard.py`, filled by the background device scan.
- Project `SpeechEmotionResult` → `ModalityEstimate` (valence/reliability) when the
  fusion engine is built. Deliberately not done now — `fusion_contract.md` §11.
- Consider ONNX-exporting the SER model to drop torch from the runtime entirely.

---

## Rollback Notes

The speech module is purely additive. To remove it completely:

1. Delete `cvem/speech/`, `cvem/core/inference_log.py`,
   `tests/test_speech_pipeline.py`, `scripts/fetch_models.py`, `logs/`.
2. Revert the speech block in `requirements.txt` (and uninstall torch et al.).
3. In `app.py`: drop the two speech imports, `get_speech_pipeline()`, the
   microphone toggle block, the speech metric tile and captions, and the
   `speech_*` arguments to `SessionRecord`.
4. In `cvem/state.py`: drop the four `speech_*` / `latest_speech_emotion` slots.
5. `config.yaml` / `core/config.py`: the `speech:` section can stay — it is inert
   without the module.

Nothing in the camera path was modified behaviourally; `tests/test_rppg_synthetic.py`
passing is the check that this holds.
