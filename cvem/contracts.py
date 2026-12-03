"""Data contracts shared across CVEM modules.

These are the load-bearing interfaces: every module produces or consumes one of
these types and nothing else crosses a module boundary. Keep them stable so the
modules behind them can be rewritten independently.

**All `ts` / `window_*` fields are `time.monotonic()` seconds**, not epoch. A
monotonic clock cannot step backwards on an NTP correction, which is what
cross-modality alignment requires (docs/fusion_contract.md §6). Conversion to
wall-clock happens in exactly one place: `cvem.core.logger` at export time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Facial emotion labels the camera module reports (EmotiEffLib / AffectNet-8).
EMOTION_LABELS = (
    "neutral", "happy", "sad", "angry", "surprised", "fearful", "disgust", "contempt",
)

# Speech emotion labels (SpeechBrain wav2vec2-IEMOCAP 4-class head).
SPEECH_EMOTION_LABELS = ("neutral", "happy", "sad", "angry")

# Heart-rate trust states surfaced to the user.
HR_QUALITY = ("good", "weak", "unavailable")

# Fused affect states (docs/fusion_contract.md §5). "hidden_anxiety" is an
# expressed-vs-physiological discordance, not a fifth emotion category.
# "unlabelled" is a supported reading that names none of the four states: low
# arousal with negative valence (§5.1), or activation the face and voice also
# show while valence is neither negative nor clearly positive.
AFFECT_STATES = ("calm", "excitement", "stress", "hidden_anxiety", "unlabelled", "unavailable")

# Which side of the plane each modality may inform (§1.1). Arousal is
# physiology-only: an arousal value from face or speech is *expressed* arousal
# and only ever enters the discordance reference, never the fused arousal.
VALENCE_MODALITIES = ("face", "speech")
AROUSAL_MODALITIES = ("rppg", "radar", "eeg")


@dataclass
class EmotionResult:
    label: str          # one of EMOTION_LABELS
    confidence: float   # 0..1
    ts: float           # time.monotonic() seconds
    # Full distribution over EMOTION_LABELS. Fusion projects this onto the valence
    # axis as a probability-weighted mean; the argmax alone is not sufficient.
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass
class SpeechEmotionResult:
    label: str                       # argmax, for display
    confidence: float                # 0..1
    probabilities: dict[str, float]  # full distribution — fusion needs this
    vad_active_fraction: float       # 0..1 of the window Silero marked as speech
    window_start: float              # time.monotonic()
    window_end: float
    ts: float


@dataclass
class HRResult:
    bpm: float | None   # None when quality == "unavailable"
    quality: str        # one of HR_QUALITY
    ts: float


@dataclass
class RGBSample:
    """Spatial-mean RGB of the rPPG ROI for a single frame."""
    ts: float
    r: float
    g: float
    b: float


@dataclass
class RadarSample:
    """One read from a radar source (docs/radar_module.md).

    Every payload field is optional because radar modules differ: some report
    only their own computed HR/BR, some only raw chest phase, some both. A
    source fills in what its hardware provides and leaves the rest as None.
    """
    ts: float                                # time.monotonic() of the read
    # Raw chest-displacement phase (radians), oldest first, uniformly sampled at
    # phase_rate_hz. `phase_t0` is the monotonic time of phase[0]. Our own DSP
    # runs on this; a module that never exposes phase leaves it empty.
    phase: tuple[float, ...] = ()
    phase_rate_hz: float | None = None
    phase_t0: float | None = None
    # Values the module computed itself, when it reports them.
    module_hr_bpm: float | None = None
    module_br_bpm: float | None = None
    distance_m: float | None = None
    presence: bool | None = None
    motion: bool | None = None


@dataclass
class RadarVitals:
    """What the radar worker publishes once per second.

    `valid` is the load-bearing field: the vitals selector shows radar HR only
    while it is True and falls back to camera rPPG otherwise. `reason` says why
    a reading is invalid (or "" when valid) and is shown on the Radar tile.
    """
    hr_bpm: float | None          # the HR shown: the module's value (decided 2026-11-29)
    br_bpm: float | None
    valid: bool
    reason: str
    ts: float                     # time.monotonic()
    hr_dsp_bpm: float | None = None   # our own estimator, shown beside the module value
    br_dsp_bpm: float | None = None
    dsp_snr: float | None = None
    distance_m: float | None = None
    presence: bool | None = None


@dataclass
class EegSample:
    """One read from an EEG source (docs/eeg_module.md).

    `data` maps channel name -> microvolts, oldest first, uniformly sampled at
    `rate_hz`, with data[ch][0] taken at monotonic time `t0`. Every channel in
    one sample has the same length. The optional fields are what the headset
    computes itself, when this read carried them (ThinkGear sends them ~1/s).
    """
    ts: float                                # time.monotonic() of the read
    t0: float                                # time.monotonic() of the first sample
    rate_hz: float
    data: dict[str, tuple[float, ...]]
    contact: float | None = None         # headset fit, 0 good .. 1 off (ThinkGear poor_signal / 200)
    attention: float | None = None       # NeuroSky eSense 0..100, proprietary; logged, never fused
    meditation: float | None = None      # NeuroSky eSense 0..100, proprietary; logged, never fused


@dataclass
class EegState:
    """What the EEG worker publishes once per second.

    `arousal` is the only value fusion uses (arousal axis, never valence).
    It is None until the per-session baseline is captured, and whenever
    `valid` is False. `reason` is shown on the EEG tile.
    """
    arousal: float | None             # [-1, 1], z-scored against this session's baseline
    valid: bool
    reason: str
    ts: float                         # time.monotonic()
    reliability: float = 0.0          # 0..1: share of clean epochs in the smoothing window
    arousal_index: float | None = None    # raw log(beta/alpha), before baseline
    alpha_asymmetry: float | None = None  # ln(alpha_R) - ln(alpha_L); needs a frontal pair; never fused
    contact: float | None = None          # headset's own fit value, 0 good .. 1 off
    device_attention: float | None = None     # NeuroSky eSense, shown for comparison only
    device_meditation: float | None = None
    band_powers: dict[str, float] = field(default_factory=dict)   # mean over channels, uV^2
    baseline_progress: float = 0.0    # 0..1 of baseline_seconds captured
    window_start: float = 0.0
    window_end: float = 0.0


@dataclass
class ModalityEstimate:
    """The only thing any modality hands the fusion engine.

    Modalities never speak to each other; they each project into the shared
    valence x arousal space and report how much they should be trusted.
    """
    modality: str           # "face" | "speech" | "radar" | "rppg" | "eeg"
    valence: float | None   # [-1, 1], None if this modality does not inform the axis
    arousal: float | None   # [-1, 1]
    reliability: float      # 0..1, drives the fusion weight
    window_start: float     # time.monotonic()
    window_end: float
    ts: float


@dataclass
class AffectState:
    """Fusion engine output. `discordance` is the project's headline measure."""
    valence: float | None
    arousal: float | None
    discordance: float | None       # D = arousal - expressed_arousal (§5.2)
    state: str                      # one of AFFECT_STATES
    confidence: float               # min(r_valence, r_arousal)
    contributing: tuple[str, ...]   # modalities fresh enough to have counted
    ts: float
    # Added with the engine (2 December 2026); all defaulted so the contract above is unchanged.
    expressed_arousal: float | None = None   # A_expressed (§5.2), the discordance reference
    reliability_valence: float = 0.0         # min(1, sum of r) over the valence modalities used
    reliability_arousal: float = 0.0
    held_seconds: float = 0.0                # how long the hidden-anxiety conjunction has held
    lag_seconds: float | None = None         # now minus the weighted mean window centre (§6)
    reason: str = ""                         # why state is "unavailable"; "" otherwise


@dataclass
class SessionRecord:
    """One logged row (no raw video/audio is ever stored — privacy)."""
    ts: float
    emotion: str | None
    emotion_confidence: float | None
    hr_bpm: float | None
    hr_quality: str
    speech_emotion: str | None = None
    speech_confidence: float | None = None
    affect_state: str | None = None
    valence: float | None = None
    arousal: float | None = None
    discordance: float | None = None
    # Radar + vitals selector (docs/radar_module.md). `hr_bpm` / `hr_quality`
    # above stay the camera rPPG values so existing analyses keep their meaning;
    # `hr_shown_bpm` is what the HR tile displayed and `hr_source` where it came from.
    hr_shown_bpm: float | None = None
    hr_source: str | None = None          # "radar" | "camera" | None
    br_bpm: float | None = None           # radar only
    radar_hr_bpm: float | None = None     # module's HR, logged whether valid or not
    radar_hr_dsp_bpm: float | None = None # our DSP's HR
    radar_valid: bool | None = None       # None = radar not connected
    radar_reason: str | None = None
    # EEG (docs/eeg_module.md). None = headset not connected.
    eeg_arousal: float | None = None
    eeg_arousal_index: float | None = None
    eeg_alpha_asymmetry: float | None = None
    eeg_contact: float | None = None
    eeg_attention: float | None = None     # NeuroSky eSense, for comparison with our index
    eeg_meditation: float | None = None
    eeg_valid: bool | None = None
    eeg_reason: str | None = None
    # Fusion (docs/fusion_contract.md §4-5). affect_state / valence / arousal /
    # discordance above are filled from the same AffectState.
    expressed_arousal: float | None = None
    affect_confidence: float | None = None
    affect_contributing: str | None = None    # e.g. "face,speech,rppg,eeg"
    # Threshold alerts active this second (cvem/alerts.py), e.g. "hr_high,affect".
    alerts: str | None = None
