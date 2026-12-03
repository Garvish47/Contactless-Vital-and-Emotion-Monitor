# CVEM Documentation Index

Planning and design documents for the CVEM camera module, in the order they were produced.

| Document | What it is | Read it for |
|---|---|---|
| [`contactless_vital_monitor_srs_v2.md`](contactless_vital_monitor_srs_v2.md) | **De-scoped SRS (v2.0)** — revision of the original full-system SRS | The realistic, narrowed product scope and why each v1.0 ambition was cut or hedged. Starts with a §0 change table vs v1.0. |
| [`camera_functional_requirements.md`](camera_functional_requirements.md) | **Functional requirements** for the camera-only build | The MVP definition, capability-by-capability reuse analysis (which OSS solves what, how much glue), and what is genuinely custom. |
| [`architecture.md`](architecture.md) | **Minimum architecture spec** | The two rework-expensive decisions: the data contracts and the streamlit-webrtc threading hand-off. Also the build-slice plan. |
| [`fusion_contract.md`](fusion_contract.md) | **Multimodal fusion contract** — written before the second modality exists | The valence×arousal common space, how each modality projects into it, the discordance rule for *hidden anxiety*, the multi-rate timing contract, and the runtime-vs-evaluation instrumentation boundary. Also §0: the documented reversal of SRS v2's removal of "hidden anxiety". |
| [`radar_module.md`](radar_module.md) | **Radar module spec** (deferred 1 Dec 2026) | The radar simulator, DSP and public-dataset results, kept as completed work. |
| [`eeg_module.md`](eeg_module.md) | **EEG module spec** (NeuroSky MindWave Mobile 2) | The radar replacement: arousal from one forehead channel, the artifact gate, the per-session baseline, connecting the headset, and the SAM 40 evaluation. |

## How these relate

```
SRS v2 (what & why, de-scoped)
   └─► Functional Requirements (camera-only MVP + reuse strategy)
          └─► Architecture (contracts + threading + slice plan)
                 ├─► Implementation  (../app.py, ../cvem/)
                 └─► Fusion Contract (cross-modality interfaces — read before building speech)
```

The original full-system documents (master SRS, mentor evaluation, and the speech / MediaPipe literature reviews) live one level up in the project root and cover the broader multi-modal vision (radar + speech + vision fusion) that later phases build toward.

## Status

The camera MVP described by these documents is **fully implemented** (Slices 0–4): capture → landmarks → facial emotion → rPPG heart rate + quality gate → live dashboard → JSON session logging. See the top-level [`../README.md`](../README.md).

**Since then:** speech (2 Aug 2026), the Tk dashboard (3 Aug), the radar module (built, then deferred 1 Dec), the EEG module (1 Dec) the **fusion engine** (2 Dec 2026, [`fusion_contract.md`](fusion_contract.md) §13) and **threshold alerting** (2 Dec 2026, SRS FR-13, `cvem/alerts.py`) are all built. Next is the §12 work: the degradation ablation and the pre-registered evaluation protocol.

**Historical note — originally next:** the speech module (see [`../../Speech_Module_Handoff.md`](../../Speech_Module_Handoff.md)), built against the interfaces pinned in [`fusion_contract.md`](fusion_contract.md). Read the fusion contract first — §8 lists changes to existing modules (notably `emotion.py` must return its full probability distribution, and timestamps migrate to `time.monotonic()`) that are cheaper to make now than after a second modality depends on them.
