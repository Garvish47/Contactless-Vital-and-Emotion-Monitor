# CVEM Documentation Index

Planning and design documents for the CVEM camera module, in the order they were produced.

| Document | What it is | Read it for |
|---|---|---|
| [`contactless_vital_monitor_srs_v2.md`](contactless_vital_monitor_srs_v2.md) | **De-scoped SRS (v2.0)** — revision of the original full-system SRS | The realistic, narrowed product scope and why each v1.0 ambition was cut or hedged. Starts with a §0 change table vs v1.0. |
| [`camera_functional_requirements.md`](camera_functional_requirements.md) | **Functional requirements** for the camera-only build | The MVP definition, capability-by-capability reuse analysis (which OSS solves what, how much glue), and what is genuinely custom. |
| [`architecture.md`](architecture.md) | **Minimum architecture spec** | The two rework-expensive decisions: the data contracts and the streamlit-webrtc threading hand-off. Also the build-slice plan. |

## How these relate

```
SRS v2 (what & why, de-scoped)
   └─► Functional Requirements (camera-only MVP + reuse strategy)
          └─► Architecture (contracts + threading + slice plan)
                 └─► Implementation  (../app.py, ../cvem/)
```

The original full-system documents (master SRS, mentor evaluation, and the speech / MediaPipe literature reviews) live one level up in the project root and cover the broader multi-modal vision (radar + speech + vision fusion) that later phases build toward.

## Status

The camera MVP described by these documents is **fully implemented** (Slices 0–4): capture → landmarks → facial emotion → rPPG heart rate + quality gate → live dashboard → JSON session logging. See the top-level [`../README.md`](../README.md).
