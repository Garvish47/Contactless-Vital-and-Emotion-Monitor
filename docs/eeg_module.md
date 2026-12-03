# CVEM EEG Module

EEG is the **third sensor**, replacing the mmWave radar, which could not be sourced (SRS v2.2
§0.4, 1 December 2026). It adds a second physiological signal to the **arousal** axis of fusion,
next to camera rPPG heart rate. It never feeds valence.

> Status (2 December 2026): built and tested against the simulator and a fabricated SAM 40
> fixture (25 tests). The MindWave driver is written from the published ThinkGear protocol and
> has not yet been run against the real headset. The SAM 40 loader and evaluation have now been
> run on the real files (all 960, both variants, no loader change needed). On SAM 40, arousal is
> slightly higher under stress than relax, but the effect is weak and not statistically
> significant (§8).

---

## 1. Decisions

| Topic | Decision |
|---|---|
| Hardware | **NeuroSky MindWave Mobile 2**: one dry electrode on the forehead (Fp1), ear-clip reference, 512 Hz raw, classic Bluetooth serial (ThinkGear protocol, 57600 baud) |
| Driver | Our own ThinkGear parser (`thinkgear.py`) over pyserial. **BrainFlow does not support NeuroSky**, so it isn't used |
| Role | Arousal only: `ModalityEstimate(modality="eeg", valence=None, arousal=…)` |
| Feature | `ln(beta / alpha)` on Fp1, z-scored against this session's baseline |
| Not used | Frontal alpha asymmetry (needs a left/right pair). NeuroSky eSense attention/meditation (proprietary, logged for comparison only). The headset's own band powers |
| Baseline | First 60 s of clean EEG each session, seated, quiet. Arousal is `None` until it exists. **Re-baseline** button for a new subject |
| Artifacts | Rejected per epoch: poor contact, blink, muscle (talking). Fail closed: no clean data, no number |
| Breathing rate | Deferred with radar. No substitute is built |
| "Contactless" | No longer strictly true. Accepted by the team; the title is kept |
| Dataset | SAM 40 (open, no registration) for evaluation and dashboard replay |

## 2. Data flow

```
 Synthetic ─┐
 ThinkGear ─┼─► EegSource.read() ─► EegEstimator.push()
 Replay ────┘                              │ once per second: update(now)
                                           ▼
            last 2 s of Fp1 ─► clean (notch 50 Hz, HP 0.5 Hz) ─► band powers + artifact metrics
                                           ▼
                         epoch gate: poor contact → blink → muscle → clean
                                           ▼
          last 10 s of epochs: valid if ≥ 50 % clean; index = median of clean epochs
                                           ▼
               baseline (60 clean epochs) ─► arousal = clamp(z / 3, −1, 1)
                                           ▼
             EegState(arousal, valid, reason, reliability, …) ─► SharedState ─► EEG tile
                                                                       └─► fusion (arousal axis)
```

| File | Role |
|---|---|
| `cvem/eeg/source.py` | `EegSource` interface and the `open_source()` factory |
| `cvem/eeg/synthetic.py` | Simulated headset with scripted scenarios; also reports fit value and eSense-style values |
| `cvem/eeg/thinkgear.py` | ThinkGear packet parser and the MindWave serial source |
| `cvem/eeg/replay.py` | SAM 40 loader and `ReplayEegSource` (Fp1, real speed, relax trials first) |
| `cvem/eeg/dsp.py` | Filtering, band powers, EMG ratio, arousal index (pure functions) |
| `cvem/eeg/validity.py` | Per-epoch artifact gate and the reasons shown on the tile |
| `cvem/eeg/estimator.py` | `EegEstimator`: buffering, epochs, smoothing, baseline. No threads, no clock. Also `as_modality_estimate()` |
| `cvem/eeg/worker.py` | `EegWorker`: the EEG thread, started only by **Connect** |
| `cvem/eeg/evaluation.py` | Scores the arousal index on SAM 40: task vs relax |
| `scripts/eval_eeg_dataset.py` | Command-line scoring; writes CSV to `logs/eeg_eval/` |

## 3. Signal processing

- **Cleaning.** Remove the mean (dry electrodes sit on a large DC offset), notch at 50 Hz
  (India mains), high-pass at 0.5 Hz.
- **Band powers.** Welch PSD with 1 s segments and 50 % overlap over a 2 s epoch. Delta 1–4,
  theta 4–8, alpha 8–13, beta 13–30, high 30–45 Hz.
- **Arousal index.** `ln(beta / alpha)`. Cortical activation suppresses alpha and raises beta.
  The absolute value means nothing across people or sessions, which is why it is always
  z-scored against the same person's baseline.
- **Smoothing.** The shown index is the median of clean epochs in the last 10 s, so a single
  blink doesn't move it.
- **Scale.** `arousal = clamp(z / 3, −1, 1)`. On the simulator at rest this stays within ±0.55
  (mean ≈ 0); retune `arousal_z_scale` on real data.

**Honest limits of one forehead channel.** Alpha is strongest at the back of the head, so at Fp1
it is weak. Fp1 also sits right above the eye, so blinks and eye movements are large there. The
index is a coarse arousal signal, not an emotion classifier, and the gate rejects a lot of data
from a restless subject. Section 8 measures how much it is worth.

## 4. Validity gate

Rules run in this order, and the first one that fails supplies the reason. Thresholds are in
`eeg.validity`.

| # | Rule | Default | Reason |
|---|---|---|---|
| 1 | No raw samples for too long | > 2 s | `no data` |
| 2 | Headset's own fit value bad (ThinkGear poor_signal / 200) | > 0.25 | `poor contact` |
| 2 | Channel flat or railed | SD < 0.5 µV or RMS > 100 µV | `poor contact` |
| 3 | Not enough continuous data | < 8 s | `warming up` |
| 4 | < 50 % of epochs in the last 10 s are clean: most common artifact | | `blink` / `muscle` |
| 4a | Blink: forehead peak-to-peak below 8 Hz | > 150 µV | `blink` |
| 4b | Muscle: 30–45 Hz share of 1–45 Hz power | > 0.20 | `muscle` |
| 5 | Baseline not captured yet | 60 clean epochs | `baseline` |

- Blinks are judged below 8 Hz, so talking (large and broadband) reads as `muscle`, not `blink`.
- **Talking is the main conflict with the speech module.** Jaw and face muscles swamp Fp1, so
  EEG drops out of fusion while the subject speaks. That is the correct behaviour: the alternative
  is muscle noise reported as arousal.
- A gap clears the buffer and restarts warm-up. The baseline is kept, because it belongs to the
  person, not the connection.

## 5. Simulator scenarios

Nothing happens in the first 70 s, so the 60 s baseline is clean. After that, the event runs
from 20 s to 35 s of every 60 s cycle. Set it with `eeg.synthetic.scenario` or the dashboard.

| Scenario | Event | Expected tile |
|---|---|---|
| `steady` | none | valid, near 0 |
| `arousal_ramp` | alpha down, beta up, and back | rises above +0.6 |
| `blink` | ~250 µV blinks every ~1.2 s | `blink` |
| `speaking` | broadband muscle noise | `muscle` |
| `poor_contact` | electrode lifts; fit value goes bad | `poor contact` |
| `disconnect` | no samples | `no data`, then `warming up`, then valid |

## 6. Dashboard

- **EEG arousal tile.** Shows the arousal (e.g. `+0.32`) with the clean-epoch share, or the
  reason, or `baseline 40% · sit still` while the baseline is captured. NeuroSky's attention
  value is appended for comparison.
- **EEG control group.** **Connect**, **Source** (Simulator, MindWave, and Replay SAM 40 when
  `eeg.replay_path` is set), **Scenario**, and **Re-baseline**.
- **Radar** is disabled in `config.yaml` (`radar.enabled: false`), which also removes its tile and
  controls. The EEG tile takes its slot, so the column still has seven tiles. Set it back to
  `true` to show the radar simulator or replay.
- **Session log.** Each second adds `eeg_arousal`, `eeg_arousal_index`, `eeg_alpha_asymmetry`,
  `eeg_valid`, `eeg_reason`, `eeg_contact`, `eeg_attention` and `eeg_meditation`.

## 7. Connecting the MindWave Mobile 2 (Windows 11)

1. Turn the headset on and pair it in **Settings › Bluetooth & devices** (PIN `0000` if asked).
2. Open **More Bluetooth settings › COM Ports** and note the **Outgoing** port, e.g. `COM7`.
3. `pip install pyserial`, then set `eeg.port: COM7` and `eeg.source: thinkgear` in config.yaml.
4. Start the dashboard, choose **MindWave** as Source, press **Connect**. Sit still and quiet for
   the 60 s baseline.

The tile shows `poor contact` until the forehead sensor and the ear clip both touch skin.
Wiping the forehead and the clip helps.

## 8. Dataset: SAM 40

**Dataset.** [SAM 40](https://doi.org/10.6084/m9.figshare.14562090.v1) (Ghosh et al., *Data in
Brief* 40, 2022). 40 subjects, Emotiv Epoc Flex, 32 channels **including Fp1**, 128 Hz. Each
subject did three 25 s trials of: relax (music), Stroop colour-word test, arithmetic, and
mirror-image recognition, with stress self-ratings in `scales.xls`. It's an open download with no
registration. The article is CC BY 4.0; check the Figshare record for the data terms.

**Why this one.** It has Fp1, the MindWave's exact position, and a clean relax vs. stress
contrast, which is the arousal question. DEAP, DREAMER and AMIGOS are larger emotion datasets,
but each needs a signed end-user licence agreement, and DREAMER and AMIGOS have no Fp1.

**How it's scored** (`cvem/eeg/evaluation.py`):

- Fp1 only, 2 s epochs every 1 s, the same gate as live.
- Baseline = the subject's relax epochs. Relax trials are scored leave-one-out, so they are
  never compared with themselves.
- Per trial: median clean index, then z-score / 3, clamped, exactly as live.
- Reported: AUC of task trials vs relax trials (0.5 = chance), how many subjects show higher
  arousal in tasks than relax, mean arousal per condition, and the clean-epoch share.

**Run it:**

```
python scripts/eval_eeg_dataset.py C:/Users/you/Downloads/SAM40
python scripts/eval_eeg_dataset.py C:/Users/you/Downloads/SAM40.zip --variant raw_data
```

**Replay in the dashboard.** Set `eeg.replay_path` to the folder or zip and optionally
`eeg.replay_subject`. **Replay SAM 40** then appears under Source. Relax trials play first
(75 s, which covers the 60 s baseline), then the three stress tasks.

**Results** (run 2 December 2026).

*Source of the files.* Figshare returned HTTP 403 from the development machine (API, article
page and download links), so the files came from a third-party GitHub copy:
`balajivejendla/BCI`, commit `1fd01e129f7850dd2354cc4059ac52ac47cee812`, folders
`Data/filtered_data` and `Data/raw_data`. It has not been checked byte-for-byte against
Figshare. File-count check: 480 files per variant = 40 subjects × 4 conditions × 3 trials,
none missing or extra. Every file holds one `(32, 3200)` float64 array (25 s at 128 Hz). The
key is `Clean_data` in `filtered_data/` and `Data` in `raw_data/`. Names look like
`Relax_sub_10_trial1.mat` and `Mirror_image_sub_3_trial2.mat`. The copy's `Coordinates.locs`
lists the channels in exactly the order of `CHANNELS` in `replay.py`, so Fp1 is row 2
(0-based). The loader worked unchanged. A test that mirrors this layout is in
`tests/test_eeg_replay.py`.

*Summary.* Arousal is the median clean-epoch index for each trial, z-scored against the
subject's relax epochs, divided by 3 and clamped to [−1, 1]. The index is ln(β/α).

| | filtered_data | raw_data |
|---|---|---|
| Subjects with arousal scores | 35 of 40 | 31 of 40 |
| Trials scored | 387 | 357 |
| Clean epoch fraction | 0.515 | 0.522 |
| AUC task vs relax (0.5 = chance) | **0.584** | 0.517 |
| Subjects with mean task arousal > relax | 22 of 35 | 16 of 31 |
| Mean arousal: relax / Stroop / arithmetic / mirror | 0.030 / 0.100 / 0.073 / 0.074 | −0.014 / 0.060 / −0.019 / −0.010 |
| Median ln(β/α): relax / Stroop / arithmetic / mirror | 0.710 / 0.782 / 0.760 / 0.745 | 0.553 / 0.612 / 0.520 / 0.479 |
| Paired subjects (task and relax both scored) | 35, 22 up | 27, 16 up |
| Task − relax per subject, mean / median | +0.036 / +0.071 | −0.004 / +0.050 |
| Wilcoxon signed-rank, two-sided / one-sided (task > relax) | p = 0.140 / 0.070 | p = 0.953 / 0.476 |
| Per task vs relax, Wilcoxon p (Stroop / arith / mirror) | 0.21 / 0.32 / 0.21 | 0.32 / 0.59 / 0.73 |
| Dominant gate reason | muscle 49% of epochs | blink 41%, muscle 6% |
| Subjects dropped (< 10 clean relax epochs) | 14, 15, 18, 21, 26 | 7, 9, 14, 16, 20, 24, 28, 31, 36 |

*Reading.* On the filtered data, Fp1 arousal goes up under stress in the expected direction.
All three tasks score above relax, Stroop the most. The effect is small: an AUC of 0.58,
22 of 35 subjects up, and a paired Wilcoxon that does not reach significance (one-sided
p = 0.07). On the raw data there is no separation (AUC 0.52, p = 0.95); only Stroop sits
above relax. A single forehead channel with this index detects induced stress only weakly
and unreliably on SAM 40. It may contribute a small arousal signal to fusion, but it is not
a stress detector on its own.

On the filtered data the gate rejects about half of the epochs as muscle. The filtering in
the dataset appears to remove blinks but leaves high-frequency power that trips
`emg_ratio_max`. On the raw data the losses are mostly blinks, which is expected at Fp1. The
gate thresholds were set for the MindWave and have not been tuned for the Emotiv.

Per-trial rows: `logs/eeg_eval/trials_filtered_data.csv` and `trials_raw_data.csv`.

## 9. Tests

```
python -m pytest tests/test_eeg.py tests/test_eeg_replay.py
```

- **Parser.** Round trip across arbitrary byte splits, garbage, and bad checksums.
- **DSP.** Tone in alpha, mains notched, index rises when beta replaces alpha.
- **Estimator.** Baseline first, steady stays near 0, ramp detected, every artifact scenario
  invalid with its own reason and then recovered, disconnect keeps the baseline, and the fusion
  hand-off is arousal-only.
- **Worker.** Starts, publishes and stops cleanly.
- **SAM 40.** Folder and zip, transposed files, the real file layout (`Clean_data` / `Data`
  keys, capitalised names), evaluation separates tasks from relax, replay plays relax first.

## 10. Still to do

1. First session with the real MindWave: confirm the COM port, sample rate and µV scaling, then
   retune `blink_ptp_uv`, `emg_ratio_max` and `arousal_z_scale` on real data.
2. ~~Run the SAM 40 evaluation and record the results in §8.~~ Done 2 Dec 2026 on a GitHub
   copy of the data (Figshare unreachable). Result: weak, non-significant rise under stress.
3. ~~The fusion engine itself is not built yet.~~ Built 2 Dec 2026 (fusion_contract.md §13).
   EEG enters it through `as_modality_estimate()`, on the arousal axis only.
