"""Tk widgets: video panel, metric tile, control bar, status bar.

Two rules run through all of it.

**Fixed geometry.** Every container gets an explicit width/height and
`grid_propagate(False)`/`pack_propagate(False)`, so its size comes from the
constant in `theme.py` and never from whatever text happens to be inside it.

**Contained failure.** A tile's `read()` and a control's `set()` are project
code that can raise. Both are wrapped: the widget shows an error state and the
window keeps running. A broken module must cost you that module, not the app.
"""

from __future__ import annotations

from typing import Callable

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from cvem.ui import theme
from cvem.ui.registry import (
    BUTTON, CHOICE, SLIDER, TOGGLE, ControlGroup, ControlSpec, Reading, TileSpec,
)


class VideoPanel:
    """Fixed-size live feed.

    The panel is created at its final size and never resizes, so losing the
    camera swaps the pixels for a placeholder of identical dimensions rather
    than collapsing the container and dragging the rest of the layout with it.
    """

    def __init__(self, parent: tk.Misc, width: int = theme.VIDEO_W, height: int = theme.VIDEO_H) -> None:
        self.width = width
        self.height = height

        self.frame = tk.Frame(parent, bg=theme.VIDEO_BG, width=width, height=height)
        self.frame.pack_propagate(False)

        self.label = tk.Label(
            self.frame, bg=theme.VIDEO_BG, fg=theme.TEXT_FAINT,
            text="NO SIGNAL", font=theme.FONT_VALUE, borderwidth=0, highlightthickness=0,
        )
        self.label.pack(fill="both", expand=True)

        self._photo: ImageTk.PhotoImage | None = None
        self._last_index = -1

    def show(self, image: np.ndarray) -> None:
        """Paint a BGR frame. Reuses one PhotoImage buffer across frames."""
        if image.shape[0] != self.height or image.shape[1] != self.width:
            image = cv2.resize(image, (self.width, self.height))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)

        if self._photo is None:
            self._photo = ImageTk.PhotoImage(image=pil)
            self.label.configure(image=self._photo, text="")
        else:
            # paste() writes into the existing Tk image. Building a new
            # PhotoImage every frame instead makes Tk allocate and free a
            # full-size buffer 30 times a second for no benefit.
            self._photo.paste(pil)

    def show_placeholder(self, text: str = "NO SIGNAL") -> None:
        """Blank the feed without changing the panel's size."""
        self.label.configure(image="", text=text)
        self._photo = None


class AlertBanner:
    """One-line alert strip laid over the top edge of the video panel.

    Placed over the video rather than packed beside it, so raising or clearing
    an alert never changes the window's height or moves anything else. When no
    alert is active it is unplaced entirely and the video is unobstructed.
    """

    def __init__(self, video: "VideoPanel") -> None:
        self.label = tk.Label(
            video.frame, text="", bg=theme.ALERT_BG, fg=theme.BAD,
            font=theme.FONT_ALERT, anchor="w", padx=8, pady=2,
        )
        self._text = ""
        self._colour = ""

    def show(self, text: str, state: str = "bad") -> None:
        if not text:
            self.hide()
            return
        colour = theme.STATE_COLOURS.get(state, theme.BAD)
        if text != self._text or colour != self._colour:
            self.label.configure(text=f"ALERT  {text}", fg=colour)
            if not self._text:
                self.label.place(x=0, y=0, relwidth=1.0)
            self._text, self._colour = text, colour

    def hide(self) -> None:
        if self._text:
            self.label.place_forget()
            self._text = ""

    @property
    def text(self) -> str:
        return self._text


def tile_height(root: tk.Misc) -> int:
    """Tile height that fits title + value + subtitle at this screen's scaling.

    Measured from the actual fonts (Tk scales point sizes with Windows display
    scaling), so the bottom line is never cropped. Computed once at startup;
    every tile then uses the same fixed height for the whole session.
    """
    lines = sum(
        tkfont.Font(root=root, font=f).metrics("linespace")
        for f in (theme.FONT_TITLE, theme.FONT_VALUE, theme.FONT_SUB)
    )
    border = 2   # highlightthickness=1, top and bottom
    return max(theme.TILE_H, theme.TILE_PAD_TOP + lines + theme.TILE_PAD_BOTTOM + border)


class Tile:
    """One fixed-size metric container: title, big value, small subtitle."""

    def __init__(self, parent: tk.Misc, spec: TileSpec, row: int, column: int = 0,
                 height: int = theme.TILE_H) -> None:
        self.spec = spec

        self.frame = tk.Frame(
            parent, bg=theme.PANEL, width=theme.TILE_W, height=height,
            highlightbackground=theme.PANEL_EDGE, highlightthickness=1,
        )
        self.frame.grid(row=row, column=column, sticky="nw", pady=(0, theme.TILE_GAP))
        self.frame.grid_propagate(False)
        self.frame.pack_propagate(False)

        self._title = tk.Label(
            self.frame, text=spec.title.upper(), bg=theme.PANEL, fg=theme.TEXT_DIM,
            font=theme.FONT_TITLE, anchor="w", bd=0, pady=0,
        )
        self._value = tk.Label(
            self.frame, text=theme.PLACEHOLDER, bg=theme.PANEL, fg=theme.TEXT,
            font=theme.FONT_VALUE, anchor="w", bd=0, pady=0,
        )
        self._sub = tk.Label(
            self.frame, text="", bg=theme.PANEL, fg=theme.TEXT_DIM,
            font=theme.FONT_SUB, anchor="w", bd=0, pady=0,
        )
        self._title.pack(fill="x", padx=9, pady=(theme.TILE_PAD_TOP, 0))
        self._value.pack(fill="x", padx=9)
        self._sub.pack(fill="x", padx=9)

        self._last: tuple[str, str, str] | None = None

    def refresh(self) -> None:
        try:
            reading = self.spec.read()
        except Exception as e:
            reading = Reading(value="ERR", sub=f"{type(e).__name__}", state="error")

        current = (reading.value, reading.sub, reading.state)
        if current == self._last:
            return      # Tk relayouts on every configure() — skip identical writes.
        self._last = current

        colour = theme.TEXT if reading.value != theme.PLACEHOLDER else theme.TEXT_FAINT
        self._value.configure(text=reading.value, fg=colour)
        self._sub.configure(
            text=reading.sub,
            fg=theme.STATE_COLOURS.get(reading.state, theme.TEXT_DIM),
        )


class ControlBar:
    """Builds widgets from ControlSpecs and keeps them in sync with the source.

    Controls are rebuilt wholesale by `rebuild()`, which is what makes adding or
    removing one a data change rather than a layout change.
    """

    #: Width of the group heading, so every row's controls start at the same x.
    LABEL_W = 9

    def __init__(self, parent: tk.Misc, on_error: Callable[[str], None] | None = None) -> None:
        self.frame = tk.Frame(parent, bg=theme.BG)
        self._on_error = on_error or (lambda msg: None)
        self._vars: dict[str, tk.Variable] = {}
        self._widgets: dict[str, tk.Widget] = {}
        self._specs: dict[str, ControlSpec] = {}
        self._groups: list[ControlGroup] = []
        # Cached choice lists. sync() runs on a timer and must never call an
        # options() callable: enumerating microphones opens a stream per device
        # and takes hundreds of milliseconds, so doing it per refresh wedges the
        # UI and fights the speech pipeline for the same hardware.
        self._options: dict[str, list[tuple[object, str]]] = {}
        self._suspend = False

    def rebuild(self, groups: list[ControlGroup]) -> None:
        """Discard every widget and rebuild from the specs.

        One row per group, stacked. Groups rather than a single row because the
        control set is expected to grow with each module — a fixed row would
        silently overflow the window as soon as it did.
        """
        for child in self.frame.winfo_children():
            child.destroy()
        self._vars.clear()
        self._widgets.clear()
        self._specs.clear()
        self._groups = groups

        for group in groups:
            row = tk.Frame(self.frame, bg=theme.BG, height=theme.CONTROL_H)
            row.pack(fill="x", pady=1)
            row.pack_propagate(False)
            tk.Label(
                row, text=group.label.upper(), bg=theme.BG, fg=theme.TEXT_DIM,
                font=theme.FONT_SECTION, width=self.LABEL_W, anchor="w",
            ).pack(side="left", padx=(0, 4))
            for spec in group.controls:
                self._build_one(row, spec)

        self.refresh_options()      # populates the caches, then syncs

    def _build_one(self, row: tk.Misc, spec: ControlSpec) -> None:
        self._specs[spec.key] = spec

        if spec.kind == BUTTON:
            w = ttk.Button(row, text=spec.label, width=spec.width or 14,
                           command=lambda s=spec: self._apply(s, None))
            w.pack(side="left", padx=3)

        elif spec.kind == TOGGLE:
            var = tk.BooleanVar(value=False)
            self._vars[spec.key] = var
            w = ttk.Checkbutton(row, text=spec.label, variable=var,
                                command=lambda s=spec, v=var: self._apply(s, v.get()))
            w.pack(side="left", padx=5)

        elif spec.kind == CHOICE:
            var = tk.StringVar()
            self._vars[spec.key] = var
            w = ttk.Combobox(row, textvariable=var, state="readonly",
                             width=spec.width or 26, font=theme.FONT_CONTROL)
            w.pack(side="left", padx=3)
            w.bind("<<ComboboxSelected>>", lambda _e, s=spec: self._choice_selected(s))

        else:  # SLIDER
            lo, hi, _step = spec.range
            var = tk.DoubleVar(value=lo)
            self._vars[spec.key] = var
            tk.Label(row, text=spec.label, bg=theme.BG, fg=theme.TEXT_DIM,
                     font=theme.FONT_CONTROL).pack(side="left", padx=(6, 2))
            w = ttk.Scale(row, from_=lo, to=hi, variable=var,
                          length=spec.width or 90, orient="horizontal",
                          command=lambda _v, s=spec: self._slider_moved(s))
            w.pack(side="left")
            readout = tk.Label(row, text="", bg=theme.BG, fg=theme.TEXT,
                               font=theme.FONT_CONTROL, width=5, anchor="w")
            readout.pack(side="left", padx=(4, 6))
            self._widgets[spec.key + ":readout"] = readout

        self._widgets[spec.key] = w

    # ------------------------------------------------------------- interaction
    def refresh_options(self, key: str | None = None) -> None:
        """Re-query the choice lists. Explicit, and never on a timer.

        Call after something changes the available hardware — startup scan, a
        Rescan button — not as part of the periodic sync.
        """
        for k, spec in self._specs.items():
            if spec.kind != CHOICE or (key is not None and k != key):
                continue
            try:
                options = list(spec.options())
            except Exception as e:
                self._on_error(f"{spec.label}: {e}")
                continue
            self._options[k] = options
            self._widgets[k].configure(values=[text for _v, text in options])
        self.sync()

    def _choice_selected(self, spec: ControlSpec) -> None:
        label = self._vars[spec.key].get()
        for value, text in self._options.get(spec.key, []):
            if text == label:
                self._apply(spec, value)
                return

    def _slider_moved(self, spec: ControlSpec) -> None:
        value = self._vars[spec.key].get()
        readout = self._widgets.get(spec.key + ":readout")
        if readout is not None:
            readout.configure(text=f"{value:.2f}".rstrip("0").rstrip("."))
        self._apply(spec, value)

    def _apply(self, spec: ControlSpec, value) -> None:
        """Run a control's setter. A setter that raises reports and reverts."""
        if self._suspend:
            return
        try:
            spec.set(value)
        except Exception as e:
            self._on_error(f"{spec.label}: {e}")
            self.sync()     # snap the widget back to what the source really is

    def sync(self) -> None:
        """Pull every control's true value from its source.

        Necessary because sources change underneath the UI — the speech pipeline
        stops itself on a device error, for instance. A widget left showing the
        value the user picked, rather than the value in force, is a lie.
        """
        self._suspend = True
        try:
            for key, spec in self._specs.items():
                if spec.kind == BUTTON or spec.get is None:
                    continue
                try:
                    value = spec.get()
                except Exception:
                    continue

                if spec.kind == CHOICE:
                    # Cached list only — see _options. Mapping the live value to
                    # its label is cheap; discovering the labels is not.
                    for v, text in self._options.get(key, []):
                        if v == value:
                            self._vars[key].set(text)
                            break
                    else:
                        self._vars[key].set("")
                elif spec.kind == TOGGLE:
                    self._vars[key].set(bool(value))
                else:  # SLIDER
                    self._vars[key].set(float(value))
                    readout = self._widgets.get(key + ":readout")
                    if readout is not None:
                        readout.configure(text=f"{float(value):.2f}".rstrip("0").rstrip("."))
        finally:
            self._suspend = False


class StatusBar:
    """One row of `label: value` items, plus a message slot for errors."""

    def __init__(self, parent: tk.Misc) -> None:
        self.frame = tk.Frame(parent, bg=theme.BG, height=theme.STATUS_H)
        self.frame.pack_propagate(False)

        self._items = tk.Label(self.frame, text="", bg=theme.BG, fg=theme.TEXT_DIM,
                               font=theme.FONT_STATUS, anchor="w")
        self._items.pack(side="left")

        self._message = tk.Label(self.frame, text="", bg=theme.BG, fg=theme.BAD,
                                 font=theme.FONT_STATUS, anchor="e")
        self._message.pack(side="right")

        self._last = ""

    def set_items(self, items: list[tuple[str, str]]) -> None:
        text = "   ".join(f"{k}: {v}" for k, v in items)
        if text != self._last:
            self._last = text
            self._items.configure(text=text)

    def set_message(self, message: str, state: str = "error") -> None:
        self._message.configure(
            text=message, fg=theme.STATE_COLOURS.get(state, theme.TEXT_DIM))


__all__ = ["VideoPanel", "AlertBanner", "Tile", "ControlBar", "StatusBar"]
