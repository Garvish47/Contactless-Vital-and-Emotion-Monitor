"""Configuration — load tunable constants from config.yaml with safe defaults.

Every value has a default, so the app runs even if config.yaml is missing or
partial. `get_config()` loads once and caches. The YAML path resolves relative
to the project root, so it is found regardless of the working directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import yaml

# cvem/core/config.py -> up three levels reaches the project root holding config.yaml.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PATH = os.path.join(_PROJECT_ROOT, "config.yaml")


@dataclass(frozen=True)
class RoiConfig:
    x: tuple[float, float] = (0.30, 0.70)   # forehead ROI horizontal span (fraction of face box)
    y: tuple[float, float] = (0.12, 0.28)   # forehead ROI vertical span


@dataclass(frozen=True)
class RppgConfig:
    target_fps: float = 30.0
    window_seconds: float = 10.0
    min_seconds: float = 6.0
    hr_band: tuple[float, float] = (0.7, 4.0)   # Hz -> 42..240 BPM
    stale_seconds: float = 2.0                  # no fresh ROI samples within this -> unavailable


@dataclass(frozen=True)
class QualityConfig:
    snr_good: float = 4.0
    snr_weak: float = 2.0
    min_fill: float = 0.6


@dataclass(frozen=True)
class EmotionConfig:
    model_name: str = "enet_b0_8_best_vgaf"
    every_n_frames: int = 6   # run emotion every Nth frame (~5 Hz at 30 fps)


@dataclass(frozen=True)
class AlertConfig:
    """Threshold alerting (C10 / FR-13), consumed by cvem/alerts.py."""
    enabled: bool = True
    hr_max: float = 120.0
    hr_min: float = 40.0
    sustained_seconds: float = 10.0
    clear_seconds: float = 3.0                         # condition absent this long -> alert clears
    hr_qualities: tuple[str, ...] = ("good", "weak")   # HR qualities that may raise an HR alert
    affect_states: tuple[str, ...] = ("stress", "hidden_anxiety")  # sustained negative affect


@dataclass(frozen=True)
class SpeechConfig:
    """Speech emotion module (docs/fusion_contract.md §2.2, Speech_Module_Handoff.md)."""
    enabled: bool = True
    sample_rate: int = 16000          # capture directly at 16 kHz; never resample
    # Input device: None = whatever Windows calls default, an int = PortAudio
    # index, a str = name substring. This is only the *startup* default — the
    # dashboard's microphone dropdown is the live control, because PortAudio
    # indices shift as devices are plugged in and a YAML edit cannot keep up.
    device: int | str | None = None
    window_seconds: float = 4.0
    hop_seconds: float = 1.0
    vad_threshold: float = 0.5        # Silero VAD speech probability
    vad_min_active_fraction: float = 0.3   # below this, skip inference entirely
    smoothing_alpha: float = 0.3      # EMA over probability vectors (not majority vote)
    confidence_threshold: float = 0.4
    stale_seconds: float = 5.0        # silence longer than this resets the EMA
    model_name: str = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"
    # torch intra-op threads for SER. Measured 2026-08-02 on an i5-11320H (4
    # cores): 619 / 617 / 620 / 622 ms per window at 1 / 2 / 3 / 4 threads —
    # i.e. the model does not parallelise here at all. So take one core and
    # leave the rest to MediaPipe, rPPG and the UI.
    num_threads: int = 1


@dataclass(frozen=True)
class FusionConfig:
    """Valence x arousal fusion (docs/fusion_contract.md §4-5). Constants are tuning."""
    rate_hz: float = 1.0
    max_age_seconds: dict = None       # per-modality staleness; see load_config
    min_axis_weight: float = 0.30
    arousal_high: float = 0.50
    valence_neutral_lo: float = -0.15
    valence_positive_hi: float = 0.40
    discordance_min: float = 0.40
    sustain_seconds: float = 8.0
    r_min: float = 0.50
    physiology_weights: dict = None    # hr / hrv / br; see load_config
    # Reliability of each source before fusion (fusion_contract.md §3). Tuning.
    speech_full_vad_fraction: float = 0.6   # VAD share at which speech reliability stops growing
    rppg_reliability: dict = None           # rPPG quality -> reliability; see load_config
    radar_reliability: float = 0.9          # a valid radar reading (radar deferred)


@dataclass(frozen=True)
class BaselineConfig:
    """Per-session personal baseline for the arousal axis (fusion_contract.md §2.3)."""
    capture_seconds: float = 60.0
    require_clean_baseline: bool = True   # no baseline -> arousal is None, never guessed
    hr_sd_floor_bpm: float = 3.0          # baseline HR SD is never taken as smaller than this
    br_sd_floor_bpm: float = 1.0          # same for breathing rate (radar only)


@dataclass(frozen=True)
class RadarValidityConfig:
    """Rules that decide whether a radar reading may be shown (docs/radar_module.md).

    Starting values from the 2026-11-29 plan; expected to be tuned on real data.
    """
    max_gap_seconds: float = 2.0                      # no samples for longer -> "no data"
    distance_m: tuple[float, float] = (0.4, 1.5)      # outside -> move closer / further
    hr_bpm: tuple[float, float] = (60.0, 150.0)       # module limit, accepted for the demo
    br_bpm: tuple[float, float] = (9.0, 30.0)
    max_hr_jump_bpm_per_s: float = 15.0               # bigger jump between readings -> "unstable"
    min_seconds: float = 10.0                         # less buffered data -> "warming up"
    dsp_snr_min: float = 8.0                          # our DSP below this -> "weak signal" (DSP only)


@dataclass(frozen=True)
class RadarSyntheticConfig:
    """Simulated radar used until hardware arrives, and for repeatable tests."""
    hr_bpm: float = 72.0
    br_bpm: float = 15.0
    distance_m: float = 0.8
    scenario: str = "steady"     # see cvem.radar.synthetic.SCENARIOS
    seed: int = 0


@dataclass(frozen=True)
class RadarConfig:
    """Radar vitals module (docs/radar_module.md). Deferred 2026-12-01: off unless config turns it on."""
    enabled: bool = False
    source: str = "synthetic"         # "synthetic" | "replay" | "serial"
    port: str | None = None           # serial only, e.g. "COM5"; the dashboard picker is the live control
    baud: int = 1_382_400             # LD6002-class default; CP2102 adapters reportedly cannot do this
    replay_path: str | None = None    # replay only: path to the Zenodo db_records.zip
    replay_recording: str = "P001/Sitting/Rest"
    phase_rate_hz: float = 20.0       # raw phase sample rate the DSP expects
    window_seconds: float = 20.0      # DSP window; BR at 9/min needs ~20 s for frequency resolution
    hr_band_hz: tuple[float, float] = (1.0, 2.5)    # 60..150 bpm
    br_band_hz: tuple[float, float] = (0.15, 0.5)   # 9..30 /min
    selector_return_seconds: float = 3.0   # radar must stay valid this long before HR switches back
    record: bool = False              # write raw samples to record_dir for later replay
    record_dir: str = "logs/radar"
    validity: RadarValidityConfig = RadarValidityConfig()
    synthetic: RadarSyntheticConfig = RadarSyntheticConfig()


@dataclass(frozen=True)
class EegValidityConfig:
    """Rules that decide whether an EEG arousal reading may be used (docs/eeg_module.md).

    Starting values for a single dry forehead electrode (NeuroSky MindWave Mobile 2);
    expected to be tuned on real data.
    """
    max_gap_seconds: float = 2.0                 # no samples for longer -> "no data"
    min_seconds: float = 8.0                     # less continuous data -> "warming up"
    max_contact_badness: float = 0.25            # headset's own fit value, 0 good..1 off (ThinkGear poor_signal/200)
    flat_uv: float = 0.5                         # channel SD below this -> "poor contact"
    max_rms_uv: float = 100.0                    # channel RMS above this -> "poor contact" (rail / loose)
    blink_ptp_uv: float = 150.0                  # frontal peak-to-peak below 8 Hz above this -> "blink"
    emg_ratio_max: float = 0.20                  # 30-45 Hz share of 1-45 Hz power above this -> "muscle"
    min_clean_fraction: float = 0.5              # share of clean epochs in the smoothing window


@dataclass(frozen=True)
class EegSyntheticConfig:
    """Simulated headset used until hardware is connected, and for tests."""
    scenario: str = "steady"     # see cvem.eeg.synthetic.SCENARIOS
    seed: int = 0
    quiet_seconds: float = 70.0  # no events before this, so the session baseline stays clean


@dataclass(frozen=True)
class EegConfig:
    """EEG arousal modality (docs/eeg_module.md). Contact sensor, runtime since 2026-12-01."""
    enabled: bool = True
    source: str = "synthetic"                    # "synthetic" | "thinkgear" | "replay"
    replay_path: str | None = None               # replay: SAM 40 folder or zip
    replay_subject: int = 1                      # replay: which SAM 40 subject to play
    port: str | None = None                      # thinkgear: the MindWave's Bluetooth COM port, e.g. "COM7"
    baud: int = 57_600                           # thinkgear default
    sample_rate_hz: float = 512.0                # MindWave Mobile 2 raw rate
    channels: tuple[str, ...] = ("Fp1",)         # MindWave: one dry electrode on the forehead, ear-clip reference
    frontal_left: str = "Fp1"                    # blink detection (and alpha asymmetry when a pair exists)
    frontal_right: str | None = None             # None on single-channel headsets: no asymmetry
    mains_hz: float = 50.0                       # India mains; notch filter frequency
    epoch_seconds: float = 2.0                   # one feature epoch, computed once a second
    smooth_seconds: float = 10.0                 # median over clean epochs in this window
    baseline_seconds: float = 60.0               # per-session quiet period for z-scoring
    arousal_z_scale: float = 3.0                 # z of this size maps to arousal +-1
    validity: EegValidityConfig = EegValidityConfig()
    synthetic: EegSyntheticConfig = EegSyntheticConfig()


# Valence/arousal coordinates shared by BOTH emotion modalities, so face and speech
# cannot drift apart. Seeds from the circumplex; expected to move during calibration.
# arousal is used ONLY for the discordance index, never for fused arousal (§1.1).
DEFAULT_AFFECT_MAP: dict[str, tuple[float, float]] = {
    "neutral":   (0.00, -0.10),
    "happy":     (0.80,  0.50),
    "sad":      (-0.70, -0.40),
    "angry":    (-0.70,  0.70),
    "fearful":  (-0.70,  0.80),
    "surprised": (0.10,  0.75),
    "disgust":  (-0.60,  0.30),
    "contempt": (-0.40,  0.10),
}


@dataclass(frozen=True)
class Config:
    roi: RoiConfig
    rppg: RppgConfig
    quality: QualityConfig
    emotion: EmotionConfig
    alerts: AlertConfig
    speech: SpeechConfig
    fusion: FusionConfig
    baseline: BaselineConfig
    affect_map: dict[str, tuple[float, float]]
    radar: RadarConfig = RadarConfig()
    eeg: EegConfig = EegConfig()


def _tuple2(value, default: tuple[float, float]) -> tuple[float, float]:
    if not value:
        return default
    return (float(value[0]), float(value[1]))


def _device(value) -> int | str | None:
    """Normalise an audio device setting to what sounddevice accepts.

    None / absent / "default" -> system default. Digits (in either YAML form)
    -> PortAudio index. Anything else -> a name substring, which survives the
    index reshuffling that happens when a device is plugged in or removed.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "default"}:
        return None
    if text.lstrip("-").isdigit():
        return int(text)
    return text


def _optional_str(value) -> str | None:
    """YAML null / empty / "none" -> None; anything else -> its string form."""
    if value is None:
        return None
    text = str(value).strip()
    return None if not text or text.lower() in {"none", "null"} else text


def load_config(path: str = DEFAULT_PATH) -> Config:
    data: dict = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    roi = data.get("roi") or {}
    rppg = data.get("rppg") or {}
    quality = data.get("quality") or {}
    emotion = data.get("emotion") or {}
    alerts = data.get("alerts") or {}
    speech = data.get("speech") or {}
    fusion = data.get("fusion") or {}
    baseline = data.get("baseline") or {}
    radar = data.get("radar") or {}
    radar_val = radar.get("validity") or {}
    radar_syn = radar.get("synthetic") or {}
    eeg = data.get("eeg") or {}
    eeg_val = eeg.get("validity") or {}
    eeg_syn = eeg.get("synthetic") or {}

    affect_map = dict(DEFAULT_AFFECT_MAP)
    for label, coords in (data.get("affect_map") or {}).items():
        affect_map[str(label)] = (float(coords["valence"]), float(coords["arousal"]))

    max_age = {"face": 3.0, "speech": 5.0, "radar": 8.0, "rppg": 8.0, "eeg": 4.0}
    max_age.update({k: float(v) for k, v in (fusion.get("max_age_seconds") or {}).items()})

    phys_w = {"hr": 0.50, "hrv": 0.35, "br": 0.15}
    phys_w.update({k: float(v) for k, v in (fusion.get("physiology_weights") or {}).items()})

    rppg_rel = {"good": 0.9, "weak": 0.5}
    rppg_rel.update({k: float(v) for k, v in (fusion.get("rppg_reliability") or {}).items()})

    return Config(
        roi=RoiConfig(
            x=_tuple2(roi.get("x"), (0.30, 0.70)),
            y=_tuple2(roi.get("y"), (0.12, 0.28)),
        ),
        rppg=RppgConfig(
            target_fps=float(rppg.get("target_fps", 30.0)),
            window_seconds=float(rppg.get("window_seconds", 10.0)),
            min_seconds=float(rppg.get("min_seconds", 6.0)),
            hr_band=_tuple2(rppg.get("hr_band"), (0.7, 4.0)),
            stale_seconds=float(rppg.get("stale_seconds", 2.0)),
        ),
        quality=QualityConfig(
            snr_good=float(quality.get("snr_good", 4.0)),
            snr_weak=float(quality.get("snr_weak", 2.0)),
            min_fill=float(quality.get("min_fill", 0.6)),
        ),
        emotion=EmotionConfig(
            model_name=str(emotion.get("model_name", "enet_b0_8_best_vgaf")),
            every_n_frames=int(emotion.get("every_n_frames", 6)),
        ),
        alerts=AlertConfig(
            enabled=bool(alerts.get("enabled", True)),
            hr_max=float(alerts.get("hr_max", 120.0)),
            hr_min=float(alerts.get("hr_min", 40.0)),
            sustained_seconds=float(alerts.get("sustained_seconds", 10.0)),
            clear_seconds=float(alerts.get("clear_seconds", 3.0)),
            hr_qualities=tuple(str(q) for q in (alerts.get("hr_qualities") or ("good", "weak"))),
            # An explicit empty list turns the affect alert off; absent keeps the default.
            affect_states=tuple(str(x) for x in (
                alerts["affect_states"] or () if "affect_states" in alerts
                else ("stress", "hidden_anxiety"))),
        ),
        speech=SpeechConfig(
            enabled=bool(speech.get("enabled", True)),
            sample_rate=int(speech.get("sample_rate", 16000)),
            device=_device(speech.get("device")),
            window_seconds=float(speech.get("window_seconds", 4.0)),
            hop_seconds=float(speech.get("hop_seconds", 1.0)),
            vad_threshold=float(speech.get("vad_threshold", 0.5)),
            vad_min_active_fraction=float(speech.get("vad_min_active_fraction", 0.3)),
            smoothing_alpha=float(speech.get("smoothing_alpha", 0.3)),
            confidence_threshold=float(speech.get("confidence_threshold", 0.4)),
            stale_seconds=float(speech.get("stale_seconds", 5.0)),
            model_name=str(speech.get("model_name", "speechbrain/emotion-recognition-wav2vec2-IEMOCAP")),
            num_threads=int(speech.get("num_threads", 1)),
        ),
        fusion=FusionConfig(
            rate_hz=float(fusion.get("rate_hz", 1.0)),
            max_age_seconds=max_age,
            min_axis_weight=float(fusion.get("min_axis_weight", 0.30)),
            arousal_high=float(fusion.get("arousal_high", 0.50)),
            valence_neutral_lo=float(fusion.get("valence_neutral_lo", -0.15)),
            valence_positive_hi=float(fusion.get("valence_positive_hi", 0.40)),
            discordance_min=float(fusion.get("discordance_min", 0.40)),
            sustain_seconds=float(fusion.get("sustain_seconds", 8.0)),
            r_min=float(fusion.get("r_min", 0.50)),
            physiology_weights=phys_w,
            speech_full_vad_fraction=float(fusion.get("speech_full_vad_fraction", 0.6)),
            rppg_reliability=rppg_rel,
            radar_reliability=float(fusion.get("radar_reliability", 0.9)),
        ),
        baseline=BaselineConfig(
            capture_seconds=float(baseline.get("capture_seconds", 60.0)),
            require_clean_baseline=bool(baseline.get("require_clean_baseline", True)),
            hr_sd_floor_bpm=float(baseline.get("hr_sd_floor_bpm", 3.0)),
            br_sd_floor_bpm=float(baseline.get("br_sd_floor_bpm", 1.0)),
        ),
        affect_map=affect_map,
        radar=RadarConfig(
            enabled=bool(radar.get("enabled", False)),
            source=str(radar.get("source", "synthetic")),
            port=_optional_str(radar.get("port")),
            baud=int(radar.get("baud", 1_382_400)),
            replay_path=_optional_str(radar.get("replay_path")),
            replay_recording=str(radar.get("replay_recording", "P001/Sitting/Rest")),
            phase_rate_hz=float(radar.get("phase_rate_hz", 20.0)),
            window_seconds=float(radar.get("window_seconds", 20.0)),
            hr_band_hz=_tuple2(radar.get("hr_band_hz"), (1.0, 2.5)),
            br_band_hz=_tuple2(radar.get("br_band_hz"), (0.15, 0.5)),
            selector_return_seconds=float(radar.get("selector_return_seconds", 3.0)),
            record=bool(radar.get("record", False)),
            record_dir=str(radar.get("record_dir", "logs/radar")),
            validity=RadarValidityConfig(
                max_gap_seconds=float(radar_val.get("max_gap_seconds", 2.0)),
                distance_m=_tuple2(radar_val.get("distance_m"), (0.4, 1.5)),
                hr_bpm=_tuple2(radar_val.get("hr_bpm"), (60.0, 150.0)),
                br_bpm=_tuple2(radar_val.get("br_bpm"), (9.0, 30.0)),
                max_hr_jump_bpm_per_s=float(radar_val.get("max_hr_jump_bpm_per_s", 15.0)),
                min_seconds=float(radar_val.get("min_seconds", 10.0)),
                dsp_snr_min=float(radar_val.get("dsp_snr_min", 8.0)),
            ),
            synthetic=RadarSyntheticConfig(
                hr_bpm=float(radar_syn.get("hr_bpm", 72.0)),
                br_bpm=float(radar_syn.get("br_bpm", 15.0)),
                distance_m=float(radar_syn.get("distance_m", 0.8)),
                scenario=str(radar_syn.get("scenario", "steady")),
                seed=int(radar_syn.get("seed", 0)),
            ),
        ),
        eeg=EegConfig(
            enabled=bool(eeg.get("enabled", True)),
            source=str(eeg.get("source", "synthetic")),
            replay_path=_optional_str(eeg.get("replay_path")),
            replay_subject=int(eeg.get("replay_subject", 1)),
            port=_optional_str(eeg.get("port")),
            baud=int(eeg.get("baud", 57_600)),
            sample_rate_hz=float(eeg.get("sample_rate_hz", 512.0)),
            channels=tuple(str(c) for c in (eeg.get("channels") or ("Fp1",))),
            frontal_left=str(eeg.get("frontal_left", "Fp1")),
            frontal_right=_optional_str(eeg.get("frontal_right")),
            mains_hz=float(eeg.get("mains_hz", 50.0)),
            epoch_seconds=float(eeg.get("epoch_seconds", 2.0)),
            smooth_seconds=float(eeg.get("smooth_seconds", 10.0)),
            baseline_seconds=float(eeg.get("baseline_seconds", 60.0)),
            arousal_z_scale=float(eeg.get("arousal_z_scale", 3.0)),
            validity=EegValidityConfig(
                max_gap_seconds=float(eeg_val.get("max_gap_seconds", 2.0)),
                min_seconds=float(eeg_val.get("min_seconds", 8.0)),
                max_contact_badness=float(eeg_val.get("max_contact_badness", 0.25)),
                flat_uv=float(eeg_val.get("flat_uv", 0.5)),
                max_rms_uv=float(eeg_val.get("max_rms_uv", 100.0)),
                blink_ptp_uv=float(eeg_val.get("blink_ptp_uv", 150.0)),
                emg_ratio_max=float(eeg_val.get("emg_ratio_max", 0.20)),
                min_clean_fraction=float(eeg_val.get("min_clean_fraction", 0.5)),
            ),
            synthetic=EegSyntheticConfig(
                scenario=str(eeg_syn.get("scenario", "steady")),
                seed=int(eeg_syn.get("seed", 0)),
                quiet_seconds=float(eeg_syn.get("quiet_seconds", 70.0)),
            ),
        ),
    )


_cached: Config | None = None


def get_config() -> Config:
    """Load config.yaml once and cache it."""
    global _cached
    if _cached is None:
        _cached = load_config()
    return _cached
