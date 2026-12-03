"""NeuroSky ThinkGear: packet parser and serial source for the MindWave Mobile 2.

The headset pairs with Windows over classic Bluetooth and appears as an
outgoing COM port (Settings > Bluetooth > More Bluetooth settings > COM Ports).
It streams ThinkGear packets at 57600 baud. BrainFlow does not support
NeuroSky, so this file speaks the protocol directly; it is small and public.

Packet:  0xAA 0xAA  PLENGTH(0..169)  PAYLOAD  CHECKSUM
         CHECKSUM = (~sum(PAYLOAD)) & 0xFF
Payload rows: [0x55 EXCODE]* CODE [VLENGTH if CODE >= 0x80] VALUE

Codes used:
    0x02 POOR_SIGNAL  0..200 (0 good, 200 = electrode off the skin), ~1/s
    0x04 ATTENTION    eSense 0..100, ~1/s (proprietary)
    0x05 MEDITATION   eSense 0..100, ~1/s (proprietary)
    0x16 BLINK        blink strength 1..255 (unused: we detect blinks ourselves)
    0x80 RAW          2 bytes, signed big-endian, 512 per second
    0x83 ASIC_EEG_POWER  8 x 3-byte band powers, ~1/s (unused: we compute our own)

Raw to microvolts, from NeuroSky's documentation:
    uV = raw * (1.8 / 4096) / 2000 * 1e6  ~= raw * 0.2197
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from cvem.contracts import EegSample
from cvem.core.config import EegConfig

SYNC = 0xAA
EXCODE = 0x55
MAX_PLENGTH = 169
RAW_TO_UV = (1.8 / 4096.0) / 2000.0 * 1e6

POOR_SIGNAL, ATTENTION, MEDITATION, BLINK, RAW, ASIC_EEG_POWER = 0x02, 0x04, 0x05, 0x16, 0x80, 0x83


@dataclass
class Parsed:
    """Everything decoded from the bytes fed since the last take()."""
    raw_uv: list[float] = field(default_factory=list)
    poor_signal: int | None = None
    attention: int | None = None
    meditation: int | None = None
    blinks: list[int] = field(default_factory=list)
    bad_checksums: int = 0


class ThinkGearParser:
    """Byte-stream parser. Feed any slicing of the stream; packets may span feeds."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._out = Parsed()
        self.bad_checksums = 0

    def feed(self, data: bytes) -> None:
        self._buf.extend(data)
        b = self._buf
        i = 0
        while True:
            # find SYNC SYNC
            while i + 1 < len(b) and not (b[i] == SYNC and b[i + 1] == SYNC):
                i += 1
            if i + 2 >= len(b):
                break
            j = i + 2
            while j < len(b) and b[j] == SYNC:      # extra sync bytes are allowed
                j += 1
            if j >= len(b):
                break
            plen = b[j]
            if plen > MAX_PLENGTH:
                i = j
                continue
            end = j + 1 + plen
            if end >= len(b):
                break                              # wait for the rest of the packet
            payload = bytes(b[j + 1:end])
            if (~sum(payload)) & 0xFF != b[end]:
                self._out.bad_checksums += 1
                self.bad_checksums += 1
                i = j
                continue
            self._parse_payload(payload)
            i = end + 1
        del b[:i]

    def _parse_payload(self, p: bytes) -> None:
        k, o = 0, self._out
        while k < len(p):
            while k < len(p) and p[k] == EXCODE:
                k += 1
            if k >= len(p):
                return
            code = p[k]
            k += 1
            if code >= 0x80:
                if k >= len(p):
                    return
                vlen = p[k]
                k += 1
                val = p[k:k + vlen]
                k += vlen
                if code == RAW and len(val) == 2:
                    raw = int.from_bytes(val, "big", signed=True)
                    o.raw_uv.append(raw * RAW_TO_UV)
                # ASIC_EEG_POWER and anything else: skipped
            else:
                if k >= len(p):
                    return
                val = p[k]
                k += 1
                if code == POOR_SIGNAL:
                    o.poor_signal = val
                elif code == ATTENTION:
                    o.attention = val
                elif code == MEDITATION:
                    o.meditation = val
                elif code == BLINK:
                    o.blinks.append(val)

    def take(self) -> Parsed:
        out, self._out = self._out, Parsed()
        return out


def encode_raw(raw: int) -> bytes:
    """One RAW packet, as the headset sends it. For tests and the replay fixture."""
    payload = bytes([RAW, 2]) + int(raw).to_bytes(2, "big", signed=True)
    return bytes([SYNC, SYNC, len(payload)]) + payload + bytes([(~sum(payload)) & 0xFF])


def encode_status(poor_signal: int, attention: int, meditation: int) -> bytes:
    payload = bytes([POOR_SIGNAL, poor_signal, ATTENTION, attention, MEDITATION, meditation])
    return bytes([SYNC, SYNC, len(payload)]) + payload + bytes([(~sum(payload)) & 0xFF])


class ThinkGearEegSource:
    """EegSource for the MindWave Mobile 2 on a Bluetooth COM port."""

    def __init__(self, cfg: EegConfig) -> None:
        self.cfg = cfg
        self.name = f"MindWave ({cfg.port or 'no port'})"
        self._ser = None
        self._parser = ThinkGearParser()
        self._channel = cfg.channels[0] if cfg.channels else "Fp1"

    def open(self) -> None:
        if not self.cfg.port:
            raise RuntimeError("eeg.port is not set: pair the MindWave in Windows, then set its COM port")
        try:
            import serial
        except ImportError as e:   # pragma: no cover - depends on the machine
            raise RuntimeError("pyserial is not installed: pip install pyserial") from e
        self._ser = serial.Serial(self.cfg.port, self.cfg.baud, timeout=0.05)
        self._ser.reset_input_buffer()
        self._parser = ThinkGearParser()

    def read(self, timeout: float = 1.0) -> EegSample | None:
        if self._ser is None:
            raise RuntimeError("ThinkGearEegSource.read() before open()")
        deadline = time.monotonic() + timeout
        while True:
            n = self._ser.in_waiting
            chunk = self._ser.read(n if n else 1)
            if chunk:
                self._parser.feed(chunk)
            # Hand over about 1/8 s of raw at a time, or whatever we have at the deadline.
            pending = len(self._parser._out.raw_uv)
            now = time.monotonic()
            if pending >= self.cfg.sample_rate_hz / 8 or (now >= deadline and pending):
                break
            if now >= deadline:
                p = self._parser.take()
                if p.poor_signal is None:
                    return None
                return EegSample(ts=now, t0=now, rate_hz=self.cfg.sample_rate_hz, data={},
                                 contact=p.poor_signal / 200.0, attention=p.attention, meditation=p.meditation)
        p = self._parser.take()
        now = time.monotonic()
        fs = self.cfg.sample_rate_hz
        # Raw arrives continuously at fs, so the newest sample is "now".
        return EegSample(
            ts=now, t0=now - len(p.raw_uv) / fs, rate_hz=fs,
            data={self._channel: tuple(p.raw_uv)},
            contact=None if p.poor_signal is None else p.poor_signal / 200.0,
            attention=None if p.attention is None else float(p.attention),
            meditation=None if p.meditation is None else float(p.meditation),
        )

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:      # pragma: no cover
                pass
        self._ser = None
