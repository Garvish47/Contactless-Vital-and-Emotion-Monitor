"""FusionEngine: ModalityEstimates in, one AffectState out (fusion_contract.md §4-5).

Pure and clock-free: `update(now, estimates)` takes the time, so the sustain
rule is tested with simulated seconds. The only state carried between calls is
how long the hidden-anxiety conjunction has held.

Per axis, a reliability-weighted mean over fresh modalities:

    V          = sum(r*v) / sum(r)   over face, speech            (valence)
    A          = sum(r*a) / sum(r)   over rppg, radar, eeg        (arousal, physiology only)
    A_expr     = sum(r*a) / sum(r)   over face, speech            (expressed arousal, §5.2)
    D          = A - A_expr                                       (discordance, the headline)

An estimate older than max_age_seconds[modality] is excluded. An axis whose
summed reliability is below min_axis_weight is None, and if either axis is None
the state is "unavailable": the engine never reports a state it cannot support.
"""

from __future__ import annotations

from typing import Iterable

from cvem.contracts import AROUSAL_MODALITIES, VALENCE_MODALITIES, AffectState, ModalityEstimate
from cvem.core.config import FusionConfig

# A gap between updates longer than this breaks "held continuously" (§5.3).
MAX_UPDATE_GAP_S = 3.0

# Why the state is "unavailable". Kept under ~35 characters: the tile shows one line.
NEED_VALENCE = "needs face or speech"
NEED_AROUSAL = "needs HR or EEG"
NEED_BOTH = "needs face/speech + HR/EEG"

# Fallback staleness for a modality that config does not list.
DEFAULT_MAX_AGE_S = 5.0


def _weighted(pairs: list[tuple[float, float]]) -> tuple[float | None, float]:
    """(value, reliability) pairs -> (weighted mean or None, summed reliability)."""
    w = sum(r for _, r in pairs)
    if w <= 0:
        return None, 0.0
    return sum(v * r for v, r in pairs) / w, w


class FusionEngine:
    def __init__(self, cfg: FusionConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._held_since: float | None = None
        self._last_update: float | None = None

    # ------------------------------------------------------------------ gating
    def fresh(self, now: float, estimates: Iterable[ModalityEstimate | None]) -> list[ModalityEstimate]:
        """Estimates that may count at `now`: present, positively weighted, not stale.

        If one modality appears twice the newer estimate wins.
        """
        max_age = self.cfg.max_age_seconds or {}
        newest: dict[str, ModalityEstimate] = {}
        for e in estimates:
            if e is None or e.reliability <= 0:
                continue
            age = now - e.window_end
            if age > max_age.get(e.modality, DEFAULT_MAX_AGE_S) or age < -1.0:
                continue
            if e.modality not in newest or e.window_end > newest[e.modality].window_end:
                newest[e.modality] = e
        return list(newest.values())

    # ------------------------------------------------------------------ update
    def update(self, now: float, estimates: Iterable[ModalityEstimate | None]) -> AffectState:
        c = self.cfg
        used = self.fresh(now, estimates)

        val = [(e.valence, e.reliability) for e in used
               if e.modality in VALENCE_MODALITIES and e.valence is not None]
        expr = [(e.arousal, e.reliability) for e in used
                if e.modality in VALENCE_MODALITIES and e.arousal is not None]
        aro = [(e.arousal, e.reliability) for e in used
               if e.modality in AROUSAL_MODALITIES and e.arousal is not None]

        V, wv = _weighted(val)
        A, wa = _weighted(aro)
        A_expr, we = _weighted(expr)
        if wv < c.min_axis_weight:
            V = None
        if wa < c.min_axis_weight:
            A = None
        if we < c.min_axis_weight:
            A_expr = None
        r_v = min(1.0, wv) if V is not None else 0.0
        r_a = min(1.0, wa) if A is not None else 0.0
        D = A - A_expr if (A is not None and A_expr is not None) else None

        contributing = tuple(sorted(
            e.modality for e in used
            if (e.modality in VALENCE_MODALITIES and V is not None)
            or (e.modality in AROUSAL_MODALITIES and A is not None)
        ))
        lag = self._lag(now, [e for e in used if e.modality in contributing])

        # Sustain bookkeeping: the conjunction must hold on every update, with no gap.
        if self._last_update is not None and now - self._last_update > MAX_UPDATE_GAP_S:
            self._held_since = None
        self._last_update = now

        reason = ""
        if V is None or A is None:
            self._held_since = None
            # Short enough for the dashboard tile's one caption line.
            if V is None and A is None:
                reason = NEED_BOTH
            elif V is None:
                reason = NEED_VALENCE
            else:
                reason = NEED_AROUSAL
            state, held = "unavailable", 0.0
        else:
            conj = (
                A >= c.arousal_high
                and c.valence_neutral_lo <= V < c.valence_positive_hi
                and D is not None and D >= c.discordance_min
                and r_v >= c.r_min and r_a >= c.r_min
            )
            if conj:
                if self._held_since is None:
                    self._held_since = now
                held = now - self._held_since
            else:
                self._held_since = None
                held = 0.0
            state = self._label(V, A, hidden=conj and held >= c.sustain_seconds)

        return AffectState(
            valence=V, arousal=A, discordance=D, state=state,
            confidence=min(r_v, r_a), contributing=contributing, ts=now,
            expressed_arousal=A_expr, reliability_valence=r_v, reliability_arousal=r_a,
            held_seconds=held, lag_seconds=lag, reason=reason,
        )

    def _label(self, V: float, A: float, hidden: bool) -> str:
        """§5.1 quadrants, with §5.3's sustained conjunction taking the shared quadrant.

        Excitement and hidden anxiety share high-arousal / non-negative valence and
        are separated by how positive the expression is: clearly positive
        (>= valence_positive_hi) is congruent activation, i.e. excitement. Hidden
        anxiety therefore needs valence below valence_positive_hi as well.
        """
        c = self.cfg
        if hidden:
            return "hidden_anxiety"
        if A >= c.arousal_high:
            if V >= c.valence_positive_hi:
                return "excitement"
            if V < c.valence_neutral_lo:
                return "stress"
            return "unlabelled"      # activated, expression neutral-ish, not (yet) discordant
        return "calm" if V >= c.valence_neutral_lo else "unlabelled"

    @staticmethod
    def _lag(now: float, used: list[ModalityEstimate]) -> float | None:
        w = sum(e.reliability for e in used)
        if w <= 0:
            return None
        centre = sum(e.reliability * (e.window_start + e.window_end) / 2 for e in used) / w
        return max(0.0, now - centre)


__all__ = ["FusionEngine", "MAX_UPDATE_GAP_S"]
