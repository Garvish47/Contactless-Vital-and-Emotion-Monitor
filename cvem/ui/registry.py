"""Declarative specs for what the UI shows and what it can drive.

Nothing here imports tkinter. A tile is a title plus a function returning a
`Reading`; a control is a label plus getter/setter callables. The widget layer
turns a list of these into widgets, so adding a readout or a knob for a new
module means appending one entry in `dashboard.py` — not touching layout code.

This is the "controls will be added and removed as requirements change" part of
the brief taken literally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from cvem.ui.theme import PLACEHOLDER


@dataclass(frozen=True)
class Reading:
    """What one tile displays at one instant.

    `state` is a key into `theme.STATE_COLOURS` and only ever tints small text —
    it cannot change any dimension.
    """
    value: str = PLACEHOLDER
    sub: str = ""
    state: str = "idle"

    @classmethod
    def blank(cls, sub: str = "unavailable") -> Reading:
        return cls(value=PLACEHOLDER, sub=sub, state="idle")


@dataclass
class TileSpec:
    """A fixed-size readout. `read` must never raise — but if it does, the widget
    layer catches it and shows an error state rather than letting one broken
    module take the window down."""
    key: str
    title: str
    read: Callable[[], Reading]


# Control kinds the widget layer knows how to build.
TOGGLE = "toggle"    # bool; needs get + set
CHOICE = "choice"    # one of options(); needs get + set + options
BUTTON = "button"    # fires set(); no state
SLIDER = "slider"    # float in [lo, hi]; needs get + set + range


@dataclass
class ControlSpec:
    key: str
    kind: str
    label: str
    get: Callable[[], object] | None = None
    set: Callable[[object], None] | None = None
    options: Callable[[], Iterable[tuple[object, str]]] | None = None
    range: tuple[float, float, float] = (0.0, 1.0, 0.1)   # lo, hi, step
    width: int = 0                                        # 0 = natural
    tooltip: str = ""

    def __post_init__(self) -> None:
        if self.kind not in (TOGGLE, CHOICE, BUTTON, SLIDER):
            raise ValueError(f"unknown control kind: {self.kind}")
        if self.kind != BUTTON and self.get is None:
            raise ValueError(f"control {self.key!r} ({self.kind}) needs a getter")
        if self.set is None:
            raise ValueError(f"control {self.key!r} needs a setter")
        if self.kind == CHOICE and self.options is None:
            raise ValueError(f"control {self.key!r} (choice) needs options()")


@dataclass
class ControlGroup:
    """Controls shown together, left to right, under one heading."""
    label: str
    controls: list[ControlSpec] = field(default_factory=list)


__all__ = [
    "Reading", "TileSpec", "ControlSpec", "ControlGroup",
    "TOGGLE", "CHOICE", "BUTTON", "SLIDER",
]
