"""The CVEM window.

Owns the camera, the analyzer, the HR worker, the speech pipeline, the EEG and
radar workers and the fusion worker, and paints them. Everything it displays is declared as a list of `TileSpec`s and everything
it can drive as a list of `ControlGroup`s, both built in one place below — adding
a readout or a knob for a new module is an entry in those lists.

Three independent clocks, because the values move at three different rates:

    video    30 Hz   repaint, and only when the frame index has actually changed
    tiles     2 Hz   metric containers
    status    1 Hz   diagnostics row

Painting the tiles at video rate would mean ~540 widget writes a second to show
numbers that change once a second.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from collections import deque
from tkinter import filedialog, ttk

from cvem.analysis import STAGES, VideoAnalyzer
from cvem.capture import CameraCapture, CameraError, list_cameras
from cvem.core.config import get_config
from cvem.core.logger import SessionLogger
from cvem.eeg.synthetic import SCENARIOS as EEG_SCENARIOS
from cvem.eeg.worker import EegWorker
from cvem.fusion.worker import FusionWorker
from cvem.radar.synthetic import SCENARIOS as RADAR_SCENARIOS
from cvem.radar.worker import RadarWorker
from cvem.state import SharedState
from cvem.ui import theme
from cvem.ui.registry import (
    BUTTON, CHOICE, SLIDER, TOGGLE, ControlGroup, ControlSpec, Reading, TileSpec,
)
from cvem.alerts import banner_text
from cvem.ui.widgets import AlertBanner, ControlBar, StatusBar, Tile, VideoPanel, tile_height
from cvem.workers import HRWorker

# What the Fused affect tile calls each state (contracts.AFFECT_STATES).
AFFECT_LABELS = {
    "calm": "CALM",
    "excitement": "EXCITEMENT",
    "stress": "STRESS",
    "hidden_anxiety": "HIDDEN ANXIETY",
    "unlabelled": "NO LABEL",
}

# A frame older than this means capture has stopped or stalled; the panel shows
# a placeholder rather than a frozen picture presented as live.
FRAME_STALE_SECONDS = 2.0


class Dashboard:
    def __init__(self, camera_device: int = 0, autostart: bool = False) -> None:
        self.cfg = get_config()
        self.shared = SharedState()
        self.logger = SessionLogger()

        self.camera = CameraCapture(device=camera_device)
        self.analyzer = VideoAnalyzer(self.camera, self.shared, self.cfg)
        self.hr_worker = HRWorker(self.shared, self.logger, self.cfg)
        # Always on: it only reads SharedState, and with no sensors running it
        # simply publishes "unavailable" (docs/fusion_contract.md §4).
        self.fusion = FusionWorker(self.shared, self.cfg)

        # Constructed, never auto-started — the microphone opens only on the
        # explicit toggle. Same stance as before; there is still nothing else on
        # screen that would tell you recording had begun.
        self.speech = None
        if self.cfg.speech.enabled:
            from cvem.speech.pipeline import SpeechPipeline

            self.speech = SpeechPipeline(self.shared)

        # Constructed, never auto-started — the radar opens only on Connect
        # (decided 2026-11-29), the same stance as the camera and microphone.
        self.radar = RadarWorker(self.shared, self.cfg.radar) if self.cfg.radar.enabled else None

        # Constructed, never auto-started — the headset stream opens only on
        # Connect, like every other sensor (docs/eeg_module.md).
        self.eeg = EegWorker(self.shared, self.cfg.eeg) if self.cfg.eeg.enabled else None

        self._autostart = autostart
        self._cameras: list[tuple[int, str]] = []
        self._mic_options: list[tuple[object, str]] = [(None, "System default")]
        self._options_dirty = False
        self._scan_done = False
        self._scan_error: str | None = None
        self._last_painted = -1
        self._message_until = 0.0
        self._closing = False

        self._display_fps = theme.VIDEO_FPS
        self._next_paint = 0.0
        self._paints = 0
        self._paint_window: deque[float] = deque(maxlen=120)

        self.root: tk.Tk | None = None

    # ------------------------------------------------------------------ layout
    def build(self) -> tk.Tk:
        root = tk.Tk()
        self.root = root
        root.title("CVEM — Contactless Vital & Emotion Monitor")
        root.configure(bg=theme.BG)
        root.protocol("WM_DELETE_WINDOW", self.shutdown)

        # ttk defaults are light grey and would sit on a dark window looking
        # broken. "clam" is the only stock theme that honours colour overrides.
        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=theme.BG, foreground=theme.TEXT,
                        fieldbackground=theme.PANEL, font=theme.FONT_CONTROL)
        style.configure("TButton", background=theme.PANEL, foreground=theme.TEXT,
                        borderwidth=1, focuscolor=theme.BG)
        style.map("TButton", background=[("active", theme.PANEL_EDGE)])
        style.configure("TCheckbutton", background=theme.BG, foreground=theme.TEXT)
        style.map("TCheckbutton", background=[("active", theme.BG)])
        style.configure("TCombobox", fieldbackground=theme.PANEL, background=theme.PANEL,
                        foreground=theme.TEXT, arrowcolor=theme.TEXT_DIM,
                        selectbackground=theme.PANEL, selectforeground=theme.TEXT,
                        bordercolor=theme.PANEL_EDGE, lightcolor=theme.PANEL,
                        darkcolor=theme.PANEL)
        # clam's own state map wins over configure(): every picker is readonly,
        # and clam paints a readonly field light grey, so the light TEXT colour
        # above was near-invisible on it. Map each state explicitly.
        style.map("TCombobox",
                  fieldbackground=[("readonly", "disabled", theme.BG),
                                   ("readonly", theme.PANEL), ("disabled", theme.BG)],
                  foreground=[("disabled", theme.TEXT_FAINT), ("readonly", theme.TEXT)],
                  background=[("active", theme.PANEL_EDGE), ("readonly", theme.PANEL)],
                  selectbackground=[("readonly", theme.PANEL)],
                  selectforeground=[("readonly", theme.TEXT)],
                  arrowcolor=[("disabled", theme.TEXT_FAINT)])
        # The open dropdown list is a plain Tk Listbox, styled only through the
        # option database, and must be set before any Combobox is created.
        root.option_add("*TCombobox*Listbox.background", theme.PANEL)
        root.option_add("*TCombobox*Listbox.foreground", theme.TEXT)
        root.option_add("*TCombobox*Listbox.selectBackground", theme.PANEL_EDGE)
        root.option_add("*TCombobox*Listbox.selectForeground", theme.TEXT)
        root.option_add("*TCombobox*Listbox.font", theme.FONT_CONTROL)
        style.configure("TScale", background=theme.BG, troughcolor=theme.PANEL)

        outer = tk.Frame(root, bg=theme.BG)
        outer.pack(fill="both", expand=True, padx=theme.PAD, pady=theme.PAD)

        # --- top: video + tiles, side by side, both fixed size ---------------
        top = tk.Frame(outer, bg=theme.BG)
        top.pack(fill="x")

        self.video = VideoPanel(top)
        self.video.frame.pack(side="left", anchor="n")
        # Threshold alerts (FR-13) sit over the video's top edge: no extra height.
        self.alert_banner = AlertBanner(self.video)

        # Tile height comes from the real font size at this screen's scaling;
        # if seven tiles then outgrow the video, the column (and window) is
        # taller instead of cropping text. Fixed for the session either way.
        specs = self._tile_specs()
        tile_h = tile_height(root)
        column_h = max(theme.VIDEO_H, len(specs) * tile_h + (len(specs) - 1) * theme.TILE_GAP)
        tile_column = tk.Frame(top, bg=theme.BG, width=theme.TILE_W, height=column_h)
        tile_column.pack(side="left", anchor="n", padx=(theme.PAD, 0))
        tile_column.pack_propagate(False)
        tile_column.grid_propagate(False)

        self.tiles = [
            Tile(tile_column, spec, row=i, height=tile_h) for i, spec in enumerate(specs)
        ]

        # --- controls ---------------------------------------------------------
        self.controls = ControlBar(outer, on_error=self.notify)
        self.controls.frame.pack(fill="x", pady=(theme.PAD, 0))
        self.controls.rebuild(self._control_groups())

        # --- status -----------------------------------------------------------
        self.status = StatusBar(outer)
        self.status.frame.pack(fill="x", side="bottom")

        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
        root.resizable(False, False)
        return root

    # ------------------------------------------------------------------- tiles
    def _tile_specs(self) -> list[TileSpec]:
        """What the metric column shows. Order here is order on screen.

        Every `read` returns a `Reading` for both the has-data and the no-data
        case. None of them can return "nothing" — that is what keeps a container
        the same size whether its module is working or not.
        """
        # Radar and EEG tiles appear only when their module is enabled in
        # config, so dropping radar (not sourced) gives the EEG tile its slot.
        # The fused state leads: it is what the other tiles add up to. The old
        # Session tile's row count already sits in the status bar, so it gave
        # its slot to the fusion tiles (dropped reads moved there too).
        specs = [
            TileSpec("affect", "Fused affect", self._read_affect),
            TileSpec("discordance", "Discordance (body - expression)", self._read_discordance),
            TileSpec("hr", "Heart rate", self._read_hr),
        ]
        if self.radar is not None:
            specs.append(TileSpec("radar", "Radar", self._read_radar))
        if self.eeg is not None:
            specs.append(TileSpec("eeg", "EEG arousal", self._read_eeg))
        return specs + [
            TileSpec("face", "Face emotion", self._read_face_emotion),
            TileSpec("speech", "Speech emotion", self._read_speech_emotion),
            TileSpec("camera", "Camera", self._read_camera),
            TileSpec("analysis", "Analysis", self._read_analysis),
        ]

    def _fresh_affect(self):
        """The fusion worker's latest state, or None if it has stopped publishing."""
        with self.shared.lock:
            a = self.shared.latest_affect
        if a is None or time.monotonic() - a.ts > 2.0 / max(self.cfg.fusion.rate_hz, 0.1):
            return None
        return a

    def _read_affect(self) -> Reading:
        """State label plus the point on the valence x arousal plane."""
        if self.fusion.last_error and not self.fusion.is_running:
            return Reading("ERR", self.fusion.last_error[:28], "error")
        a = self._fresh_affect()
        if a is None:
            return Reading.blank("starting...")
        if a.state == "unavailable":
            return Reading.blank(a.reason[:40] or "unavailable")
        label = AFFECT_LABELS.get(a.state, a.state.upper())
        tint = {"calm": "ok", "excitement": "ok", "stress": "warn",
                "hidden_anxiety": "bad"}.get(a.state, "idle")
        sub = f"V {a.valence:+.2f} · A {a.arousal:+.2f} · conf {a.confidence:.0%}"
        return Reading(label, sub, tint)

    def _read_discordance(self) -> Reading:
        """D = physiological arousal - expressed arousal (§5.2), defined even with no label."""
        a = self._fresh_affect()
        if a is None:
            return Reading.blank("starting...")
        if a.discordance is None:
            if a.arousal is None:
                return Reading.blank("needs HR or EEG arousal")
            return Reading.blank("needs face or speech")
        sources = "+".join(a.contributing)
        need = self.cfg.fusion.sustain_seconds
        if a.state == "hidden_anxiety":
            return Reading(f"{a.discordance:+.2f}", f"held {a.held_seconds:.0f} s · {sources}"[:40], "bad")
        if a.held_seconds > 0:
            return Reading(f"{a.discordance:+.2f}",
                           f"hidden anxiety? {a.held_seconds:.0f}/{need:.0f} s"[:40], "warn")
        tint = "warn" if a.discordance >= self.cfg.fusion.discordance_min else "ok"
        return Reading(f"{a.discordance:+.2f}", f"expressed A {a.expressed_arousal:+.2f} · {sources}"[:40], tint)

    def _read_hr(self) -> Reading:
        """The vitals selector's choice: radar HR if valid, else camera HR (labelled)."""
        with self.shared.lock:
            sel = self.shared.selected_vitals
        if sel is None:
            return Reading.blank("no data")
        radar_note = ""
        if self.radar is not None and sel.radar_reason:
            radar_note = sel.radar_reason if sel.radar_reason == "radar off" else f"radar: {sel.radar_reason}"
        if sel.hr_bpm is None:
            return Reading.blank(radar_note or "unavailable")
        if sel.hr_source == "radar":
            return Reading(f"{sel.hr_bpm:.0f} bpm", "source: radar", "good")
        sub = f"camera ({sel.hr_quality})"
        if radar_note and sel.radar_reason != "radar off":
            sub += f" · {radar_note}"
        return Reading(f"{sel.hr_bpm:.0f} bpm", sub[:40], sel.hr_quality)

    def _read_radar(self) -> Reading:
        if self.radar is None:
            return Reading.blank("disabled in config")
        if self.radar.last_error and not self.radar.is_running:
            return Reading("ERR", self.radar.last_error[:28], "error")
        if not self.radar.is_running:
            return Reading.blank("press Connect")
        with self.shared.lock:
            v = self.shared.latest_radar
        if v is None:
            return Reading.blank(f"starting {self.radar.source_name}...")

        hr = f"{v.hr_bpm:.0f}" if v.hr_bpm is not None else "--"
        br = f"{v.br_bpm:.0f}" if v.br_bpm is not None else "--"
        value = f"{hr} bpm {br}/min"
        dsp = f"DSP {v.hr_dsp_bpm:.0f}" if v.hr_dsp_bpm is not None else "DSP --"
        dist = f" · {v.distance_m:.2f} m" if v.distance_m is not None else ""
        if v.valid:
            return Reading(value, f"{dsp}{dist}", "ok")
        return Reading(value, f"{v.reason}{dist}"[:40], "warn")

    def _read_eeg(self) -> Reading:
        """Arousal vs. this session's baseline, or why there is none."""
        if self.eeg.last_error and not self.eeg.is_running:
            return Reading("ERR", self.eeg.last_error[:28], "error")
        if not self.eeg.is_running:
            return Reading.blank("press Connect")
        with self.shared.lock:
            e = self.shared.latest_eeg
        if e is None:
            return Reading.blank(f"starting {self.eeg.source_name}...")
        att = f" · att {e.device_attention:.0f}" if e.device_attention is not None else ""
        if e.valid:
            return Reading(f"{e.arousal:+.2f}", f"clean {e.reliability:.0%}{att}", "ok")
        if e.reason == "baseline":
            return Reading("--", f"baseline {e.baseline_progress:.0%} · sit still{att}", "warn")
        return Reading("--", f"{e.reason}{att}"[:40], "warn")

    def _read_face_emotion(self) -> Reading:
        stage = self.analyzer.stages["emotion"]
        if stage.error:
            return Reading("ERR", stage.error[:28], "error")
        if not stage.enabled:
            return Reading.blank("disabled")
        with self.shared.lock:
            emotion = self.shared.latest_emotion
        if emotion is None or (time.monotonic() - emotion.ts) >= 3.0:
            return Reading.blank("no face")
        return Reading(emotion.label.upper(), f"{emotion.confidence * 100:.0f}% confidence", "ok")

    def _read_speech_emotion(self) -> Reading:
        if self.speech is None:
            return Reading.blank("disabled in config")
        if self.speech.last_error:
            return Reading("ERR", self.speech.last_error[:28], "error")
        if not self.speech.is_running:
            return Reading.blank("microphone off")
        if not self.speech.model_ready:
            return Reading.blank("loading model...")

        with self.shared.lock:
            speech = self.shared.latest_speech_emotion
            vad = self.shared.speech_vad_active
        if speech is None or (time.monotonic() - speech.ts) >= self.cfg.speech.stale_seconds:
            return Reading.blank("speech" if vad else "silence")

        low = speech.confidence < self.cfg.speech.confidence_threshold
        return Reading(
            speech.label.upper(),
            f"{speech.confidence * 100:.0f}% confidence{' (low)' if low else ''}",
            "low" if low else "ok",
        )

    def _read_camera(self) -> Reading:
        if not self.camera.is_running:
            if self.camera.last_error:
                return Reading("ERR", self.camera.last_error[:28], "error")
            return Reading.blank("stopped")
        # Which backend won, and whether the one-frame buffer cap actually took
        # effect. DirectShow accepts CAP_PROP_BUFFERSIZE and ignores it, so a
        # feed can be silently unbounded in latency — say so rather than hide it.
        note = self.camera.backend_name
        if not self.camera.buffersize_honoured:
            note += " (unbuffered)"
        return Reading(f"{self.camera.fps:4.1f} fps", note,
                       "warn" if not self.camera.buffersize_honoured else "live")

    def _read_analysis(self) -> Reading:
        if not self.analyzer.is_running:
            return Reading.blank("stopped")
        broken = [n for n, s in self.analyzer.stages.items() if s.error]
        if broken:
            return Reading(f"{self.analyzer.fps:4.1f} fps",
                           f"failed: {', '.join(broken)}", "error")
        off = [n for n, s in self.analyzer.stages.items() if not s.enabled]
        return Reading(
            f"{self.analyzer.fps:4.1f} fps",
            f"{len(STAGES) - len(off)}/{len(STAGES)} stages on",
            "warn" if off else "ok",
        )

    # ---------------------------------------------------------------- controls
    def _control_groups(self) -> list[ControlGroup]:
        """Every knob the UI exposes. One row per group.

        Add a control by appending a `ControlSpec`; the widget layer builds it
        and keeps it in sync with its source. Nothing about the layout changes.
        """
        groups = [
            ControlGroup("Camera", [
                ControlSpec(
                    key="camera_on", kind=TOGGLE, label="Capture",
                    get=lambda: self.camera.is_running, set=self._set_camera_on,
                ),
                ControlSpec(
                    key="camera_device", kind=CHOICE, label="Device",
                    get=lambda: self.camera.device, set=self._set_camera_device,
                    options=lambda: self._cameras or [(self.camera.device, "Camera 0")],
                    width=22,
                ),
                ControlSpec(
                    key="rescan", kind=BUTTON, label="Rescan",
                    set=lambda _v: self._rescan_devices(), width=8,
                ),
            ]),
            ControlGroup("Modules", [
                ControlSpec(
                    key=f"stage_{name}", kind=TOGGLE, label=name.capitalize(),
                    get=lambda n=name: self.analyzer.stages[n].enabled,
                    set=lambda v, n=name: self.analyzer.set_enabled(n, bool(v)),
                )
                for name in STAGES
            ]),
        ]

        if self.speech is not None:
            groups.append(ControlGroup("Speech", [
                ControlSpec(
                    key="mic_on", kind=TOGGLE, label="Listen",
                    get=lambda: self.speech.is_running, set=self._set_mic_on,
                ),
                ControlSpec(
                    key="mic_device", kind=CHOICE, label="Microphone",
                    get=lambda: self.speech.device, set=self._set_mic_device,
                    options=lambda: self._mic_options, width=30,
                ),
            ]))

        if self.radar is not None:
            groups.append(ControlGroup("Radar", [
                ControlSpec(
                    key="radar_on", kind=TOGGLE, label="Connect",
                    get=lambda: self.radar.is_running, set=self._set_radar_on,
                ),
                # Serial is added here once the radar part is chosen. Replay
                # appears only when radar.replay_path points at the dataset.
                ControlSpec(
                    key="radar_source", kind=CHOICE, label="Source",
                    get=lambda: self.radar.source_kind,
                    set=lambda v: self.radar.configure(source=str(v)),
                    options=lambda: [("synthetic", "Simulator")] + (
                        [("replay", "Replay dataset")] if self.radar.cfg.replay_path else []),
                    width=14,
                ),
                ControlSpec(
                    key="radar_scenario", kind=CHOICE, label="Scenario",
                    get=lambda: self.radar.scenario,
                    set=self._set_radar_scenario,
                    options=lambda: [(s, s.replace("_", " ")) for s in RADAR_SCENARIOS],
                    width=14, tooltip="Simulator event, 20-30 s of every minute",
                ),
            ]))

        if self.eeg is not None:
            groups.append(ControlGroup("EEG", [
                ControlSpec(
                    key="eeg_on", kind=TOGGLE, label="Connect",
                    get=lambda: self.eeg.is_running, set=self._set_eeg_on,
                ),
                ControlSpec(
                    key="eeg_source", kind=CHOICE, label="Source",
                    get=lambda: self.eeg.source_kind,
                    set=lambda v: self.eeg.configure(source=str(v)),
                    # Replay appears only when eeg.replay_path points at SAM 40.
                    options=lambda: [("synthetic", "Simulator"),
                                     ("thinkgear", f"MindWave ({self.eeg.cfg.port or 'set eeg.port'})")] + (
                        [("replay", "Replay SAM 40")] if self.eeg.cfg.replay_path else []),
                    width=16,
                ),
                ControlSpec(
                    key="eeg_scenario", kind=CHOICE, label="Scenario",
                    get=lambda: self.eeg.scenario,
                    set=self._set_eeg_scenario,
                    options=lambda: [(s, s.replace("_", " ")) for s in EEG_SCENARIOS],
                    width=14, tooltip="Simulator event, 20-35 s of every minute after the first 70 s",
                ),
                ControlSpec(
                    key="eeg_rebaseline", kind=BUTTON, label="Re-baseline",
                    set=lambda _v: self._eeg_rebaseline(), width=11,
                ),
            ]))

        groups.append(ControlGroup("Fusion", [
            ControlSpec(
                key="fusion_rebaseline", kind=BUTTON, label="Re-baseline all",
                set=lambda _v: self._fusion_rebaseline(), width=15,
                tooltip="New subject: restart the HR (and EEG) baseline",
            ),
        ]))

        groups.append(ControlGroup("Tuning", [
            ControlSpec(
                key="emotion_every", kind=SLIDER, label="Emotion every N frames",
                get=lambda: float(self.analyzer.emotion_every),
                set=self._set_emotion_every, range=(1.0, 30.0, 1.0), width=100,
            ),
            ControlSpec(
                key="display_fps", kind=SLIDER, label="Display fps",
                get=lambda: self._display_fps,
                set=self._set_display_fps, range=(5.0, 30.0, 1.0), width=100,
            ),
            ControlSpec(
                key="export", kind=BUTTON, label="Export session",
                set=lambda _v: self._export(), width=15,
            ),
        ]))
        return groups

    # ------------------------------------------------------------- control acts
    def _set_camera_on(self, enabled: object) -> None:
        if enabled:
            self.camera.start()          # CameraError propagates to the bar
            self.analyzer.start()
            self.notify("camera started", "ok")
        else:
            self.analyzer.stop()
            self.camera.stop()
            self.video.show_placeholder("CAMERA OFF")
            self.notify("camera stopped", "idle")

    def _set_camera_device(self, device: object) -> None:
        self.camera.set_device(int(device))
        self.notify(f"camera {device} selected", "ok")

    def _rescan_devices(self) -> None:
        self._scan_devices_async()
        self.notify("scanning for devices...", "idle")

    def _scan_devices_async(self) -> None:
        """Enumerate cameras and microphones on a worker thread.

        Both probes are expensive — a camera scan opens every index, a
        microphone scan opens a stream per device — and both can block on
        hardware another application is holding. Neither belongs on the UI
        thread, and neither belongs on a timer.

        The worker only writes the caches; `_options_dirty` tells the status
        tick to push them into the widgets, so no Tk call is ever made from
        this thread.
        """
        def scan() -> None:
            problems: list[str] = []
            try:
                self._cameras = list_cameras()
            except Exception as e:
                self._cameras = []
                problems.append(f"camera scan: {type(e).__name__}")

            if self.speech is not None:
                try:
                    from cvem.speech.capture import describe_default_input, list_input_devices

                    options: list[tuple[object, str]] = [
                        (None, f"System default — {describe_default_input()}")
                    ]
                    options.extend(list_input_devices())
                    # A device pinned in config.yaml that has since been
                    # unplugged must stay selectable: snapping the box to
                    # "system default" would name a device that is not the one
                    # actually recording.
                    current = self.speech.device
                    if current is not None and all(current != v for v, _ in options):
                        options.append((current, f"{current} (from config.yaml)"))
                    self._mic_options = options
                except Exception as e:
                    # Never silently: a swallowed failure here leaves the
                    # microphone dropdown showing one bare "System default"
                    # entry, which looks like a machine with no microphones
                    # rather than like a broken scan.
                    problems.append(f"microphone scan: {type(e).__name__}: {e}")

            self._scan_error = "; ".join(problems) or None
            self._scan_done = True
            self._options_dirty = True

        self._scan_done = False
        self._scan_error = None
        threading.Thread(target=scan, name="device-scan", daemon=True).start()

    def _set_mic_on(self, enabled: object) -> None:
        if enabled:
            self.speech.start()          # AudioDeviceError propagates
            self.notify("microphone open", "ok")
        else:
            self.speech.stop()
            self.notify("microphone closed", "idle")

    def _set_mic_device(self, device: object) -> None:
        self.speech.set_device(device)
        self.notify("microphone changed", "ok")

    def _set_radar_on(self, enabled: object) -> None:
        if enabled:
            self.radar.start()           # a bad source raises into the bar
            self.notify(f"radar connected ({self.radar.source_name}); warming up", "ok")
        else:
            self.radar.stop()
            self.notify("radar disconnected", "idle")

    def _set_radar_scenario(self, scenario: object) -> None:
        self.radar.configure(scenario=str(scenario))
        self.notify(f"radar scenario: {scenario}", "ok")

    def _set_eeg_on(self, enabled: object) -> None:
        if enabled:
            self.eeg.start()             # a missing port or headset raises into the bar
            self.notify(f"EEG connected ({self.eeg.source_name}); warming up", "ok")
        else:
            self.eeg.stop()
            self.notify("EEG disconnected", "idle")

    def _set_eeg_scenario(self, scenario: object) -> None:
        self.eeg.configure(scenario=str(scenario))
        self.notify(f"EEG scenario: {scenario}", "ok")

    def _eeg_rebaseline(self) -> None:
        self.eeg.rebaseline()
        secs = self.cfg.eeg.baseline_seconds
        self.notify(f"EEG baseline restarted: sit still and quiet for {secs:.0f} s", "ok", seconds=10.0)

    def _fusion_rebaseline(self) -> None:
        self.fusion.rebaseline()
        if self.eeg is not None:
            self.eeg.rebaseline()
        secs = self.cfg.baseline.capture_seconds
        self.notify(f"baselines restarted: sit still and quiet for {secs:.0f} s", "ok", seconds=10.0)

    def _set_emotion_every(self, value: object) -> None:
        self.analyzer.emotion_every = max(1, int(round(float(value))))

    def _set_display_fps(self, value: object) -> None:
        self._display_fps = max(1.0, float(value))

    def _export(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export session", defaultextension=".json",
            initialfile=f"cvem_session_{int(self.logger.session_start)}.json",
            filetypes=[("JSON", "*.json")],
        )
        if not path:
            return
        self.logger.save(path)
        self.notify(f"exported {self.logger.count()} rows", "ok")

    # ------------------------------------------------------------------- loops
    def _video_tick(self) -> None:
        if self._closing:
            return

        frame = self.analyzer.display_frame()
        if frame is None or (time.monotonic() - frame.ts) > FRAME_STALE_SECONDS:
            if self._last_painted != -1:
                self.video.show_placeholder(
                    "CAMERA OFF" if not self.camera.is_running else "NO SIGNAL")
                self._last_painted = -1
        elif frame.index != self._last_painted:
            # Repaint only on a genuinely new frame. Without this the UI redoes
            # the colour conversion for a picture it is already displaying
            # whenever the display rate outruns the camera.
            self.video.show(frame.image)
            self._last_painted = frame.index
            self._paints += 1
            self._paint_window.append(time.monotonic())

        # Schedule against an absolute deadline, not "interval minus the work I
        # just did". Tk's after() overshoots by ~6 ms on Windows, and a relative
        # delay lets that overshoot compound into steadily worsening drift.
        interval = 1.0 / max(self._display_fps, 1.0)
        now = time.monotonic()
        self._next_paint += interval
        if self._next_paint < now:
            self._next_paint = now + interval   # fell behind; resync, don't burst
        self.root.after(max(1, int((self._next_paint - now) * 1000)), self._video_tick)

    @property
    def display_fps(self) -> float:
        """Measured repaint rate over the last ~3 s."""
        cutoff = time.monotonic() - 3.0
        while self._paint_window and self._paint_window[0] < cutoff:
            self._paint_window.popleft()
        if len(self._paint_window) < 2:
            return 0.0
        span = self._paint_window[-1] - self._paint_window[0]
        return (len(self._paint_window) - 1) / span if span > 0 else 0.0

    def _tile_tick(self) -> None:
        if self._closing:
            return
        for tile in self.tiles:
            tile.refresh()
        self._refresh_alerts()
        self.root.after(int(1000 / theme.TILE_HZ), self._tile_tick)

    def _refresh_alerts(self) -> None:
        """Show the HR worker's active alerts, or nothing if that worker has stopped."""
        with self.shared.lock:
            alerts = list(self.shared.active_alerts)
        if not alerts or not self.hr_worker.is_running:
            self.alert_banner.hide()
            return
        state = "bad" if any(a.level == "bad" for a in alerts) else "warn"
        self.alert_banner.show(banner_text(alerts), state)

    def _status_tick(self) -> None:
        if self._closing:
            return
        with self.shared.lock:
            face = self.shared.face_detected
            listening = self.shared.speech_listening
            vad = self.shared.speech_vad_active

        items = [
            ("camera", f"{self.camera.fps:.1f}fps" if self.camera.is_running else "off"),
            ("analysis", f"{self.analyzer.fps:.1f}fps" if self.analyzer.is_running else "off"),
            ("display", f"{self.display_fps:.1f}fps"),
            ("face", "yes" if face else "no"),
            ("mic", ("speech" if vad else "silence") if listening else "off"),
            ("radar", self._radar_status()),
            ("eeg", self._eeg_status()),
            ("fusion", self._fusion_status()),
            ("rows", str(self.logger.count())),
            ("drop", str(self.camera.dropped_reads)),
        ]
        if self.speech is not None and self.speech.last_latency_ms:
            items.append(("ser", f"{self.speech.last_latency_ms:.0f}ms"))
        self.status.set_items(items)

        # Controls can be changed by the code as well as by the user — the
        # speech pipeline stops itself on a device error — so pull the truth back
        # into the widgets rather than trusting what was last clicked. sync()
        # reads cached values only; rebuilding the choice lists happens here,
        # once, when a background scan says they changed.
        if self._options_dirty:
            self._options_dirty = False
            self.controls.refresh_options()
            if self._scan_error:
                self.notify(self._scan_error)
            else:
                self.notify(f"{len(self._cameras)} camera(s), "
                            f"{len(self._mic_options) - 1} microphone(s)", "ok")
        else:
            self.controls.sync()

        if self._message_until and time.monotonic() > self._message_until:
            self.status.set_message("")
            self._message_until = 0.0

        self.root.after(int(1000 / theme.STATUS_HZ), self._status_tick)

    # ------------------------------------------------------------------ helpers
    def _radar_status(self) -> str:
        if self.radar is None or not self.radar.is_running:
            return "off"
        with self.shared.lock:
            v = self.shared.latest_radar
        if v is None:
            return "starting"
        return "valid" if v.valid else v.reason

    def _eeg_status(self) -> str:
        if self.eeg is None or not self.eeg.is_running:
            return "off"
        with self.shared.lock:
            e = self.shared.latest_eeg
        if e is None:
            return "starting"
        return "valid" if e.valid else e.reason

    def _fusion_status(self) -> str:
        a = self._fresh_affect()
        if a is None:
            return "off"
        return ",".join(a.contributing) or "none"

    def notify(self, message: str, state: str = "error", seconds: float = 6.0) -> None:
        """Show a transient line in the status bar. Errors are the default."""
        if self.status is not None:
            self.status.set_message(message, state)
            self._message_until = time.monotonic() + seconds

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        root = self.build()
        self.hr_worker.start()
        self.fusion.start()

        if self._autostart:
            try:
                self._set_camera_on(True)
            except CameraError as e:
                self.notify(f"camera unavailable — {e}")
        else:
            self.video.show_placeholder("CAMERA OFF")
            self.notify("press Capture to start the camera", "idle", seconds=10.0)

        # Off the main thread: probing opens every camera index and a stream per
        # microphone, and opening hardware another application holds can block.
        # On the UI thread that is a frozen window at startup. The status tick
        # pushes the results into the widgets when they land.
        self._scan_devices_async()

        root.after(0, self._video_tick)
        root.after(0, self._tile_tick)
        root.after(0, self._status_tick)
        root.mainloop()

    def shutdown(self) -> None:
        """Release every device and thread, then close. Idempotent."""
        if self._closing:
            return
        self._closing = True
        if self.speech is not None:
            self.speech.stop()
        if self.radar is not None:
            self.radar.stop()
        if self.eeg is not None:
            self.eeg.stop()
        self.fusion.stop()
        self.hr_worker.stop()
        self.analyzer.close()
        self.camera.stop()
        if self.root is not None:
            self.root.destroy()
            self.root = None


__all__ = ["Dashboard"]
