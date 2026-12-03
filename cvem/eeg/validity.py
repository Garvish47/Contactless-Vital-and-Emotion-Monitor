"""EEG validity: per-epoch artifact classification and the tile reason.

Two levels, both failing closed:

1. **Epoch** (one 2 s window, every second): `classify_epoch` labels it
   clean, or with the first artifact found, causes before symptoms:
   poor contact -> blink -> muscle.
2. **Reading** (what fusion sees): `EegEstimator` marks the reading valid only
   when enough recent epochs are clean, and the baseline exists.

Talking is the important case. Jaw and face muscles swamp frontal EEG, so the
speech module's best moments are EEG's worst. The tile says "muscle" instead
of showing a number, and fusion drops EEG until it clears.
"""

from __future__ import annotations

from cvem.core.config import EegValidityConfig
from cvem.eeg.dsp import ChannelStats

# Reasons, in rule order. Constants so the UI and tests match exactly.
NO_DATA = "no data"
POOR_CONTACT = "poor contact"
WARMING_UP = "warming up"
BLINK = "blink"
MUSCLE = "muscle"
BASELINE = "baseline"
CLEAN = ""



def channel_ok(s: ChannelStats, v: EegValidityConfig) -> bool:
    return v.flat_uv <= s.sd_uv and s.rms_uv <= v.max_rms_uv


def classify_epoch(
    stats: dict[str, ChannelStats],
    frontal: tuple[str, ...],
    v: EegValidityConfig,
    contact: float | None = None,
) -> tuple[str, list[str]]:
    """Return (reason, usable channel names). reason is "" for a clean epoch.

    An epoch is "poor contact" when the headset's own fit value says so, or a
    frontal channel or more than half of all channels look flat or railed.
    On a single-channel headset (MindWave) that channel is the frontal one. Blinks are judged on the frontal pair only,
    since that is where they appear, and below 8 Hz, so that talking (which is
    broadband and large) is reported as muscle rather than blink. Muscle uses the mean EMG ratio of the
    usable channels.
    """
    usable = [ch for ch, s in stats.items() if channel_ok(s, v)]
    if contact is not None and contact > v.max_contact_badness:
        return POOR_CONTACT, usable
    if not stats or any(ch not in usable for ch in frontal if ch in stats) or len(usable) * 2 < len(stats):
        return POOR_CONTACT, usable
    if any(stats[ch].lf_ptp_uv > v.blink_ptp_uv for ch in frontal if ch in stats):
        return BLINK, usable
    emg = sum(stats[ch].emg_ratio for ch in usable) / len(usable)
    if emg > v.emg_ratio_max:
        return MUSCLE, usable
    return CLEAN, usable
