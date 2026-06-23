"""CVEM camera dashboard — Slice 0 (walking skeleton).

Goal of this slice: prove the hard infrastructure works BEFORE any ML —
  1. the full dependency stack installs and imports,
  2. streamlit-webrtc shows the live webcam in the browser,
  3. the forked frame-callback thread hands state to the main script safely
     via a single lock-guarded SharedState.

No landmarks, emotion, or heart rate yet — those are Slices 1-4.

Run:
    streamlit run app.py
Then open the local URL and click START on the video widget.
"""

from __future__ import annotations

import threading
import time

import av
import cv2
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from cvem import rppg
from cvem.config import get_config
from cvem.contracts import EmotionResult, RGBSample, SessionRecord
from cvem.emotion import EmotionRecognizer
from cvem.landmarks import FaceLandmarker, draw
from cvem.logger import SessionLogger
from cvem.state import SharedState

_cfg = get_config()
EMOTION_EVERY = _cfg.emotion.every_n_frames   # run emotion every Nth frame; keep the callback light
HR_STALE_SECONDS = _cfg.rppg.stale_seconds    # no fresh ROI samples within this -> HR unavailable


@st.cache_resource
def get_shared_state() -> SharedState:
    """One SharedState singleton shared across reruns and the callback thread."""
    return SharedState()


@st.cache_resource
def get_landmarker() -> FaceLandmarker:
    """One FaceLandmarker singleton (loads/downloads the model once)."""
    return FaceLandmarker()


@st.cache_resource
def get_emotion_recognizer() -> EmotionRecognizer:
    """One EmotionRecognizer singleton (loads/downloads the ONNX model once)."""
    return EmotionRecognizer()


@st.cache_resource
def get_session_logger() -> SessionLogger:
    """One SessionLogger singleton for the process."""
    return SessionLogger()


shared = get_shared_state()
landmarker = get_landmarker()
emotion_recognizer = get_emotion_recognizer()
session_logger = get_session_logger()


@st.cache_resource
def start_hr_worker() -> bool:
    """Start the ~1 Hz background HR + logging worker exactly once for the process."""

    def loop() -> None:
        while True:
            time.sleep(1.0)
            now = time.time()
            with shared.lock:
                samples = list(shared.rgb_buffer)
                emotion = shared.latest_emotion
            if not samples or now - samples[-1].ts > HR_STALE_SECONDS:
                hr = rppg.HRResult(bpm=None, quality="unavailable", ts=now)
            else:
                hr = rppg.estimate_hr(samples)
            with shared.lock:
                shared.latest_hr = hr
                if hr.bpm is not None:
                    shared.hr_trend.append((hr.ts, hr.bpm))

            fresh = emotion and (now - emotion.ts) < 3.0
            session_logger.append(SessionRecord(
                ts=now,
                emotion=emotion.label if fresh else None,
                emotion_confidence=emotion.confidence if fresh else None,
                hr_bpm=hr.bpm,
                hr_quality=hr.quality,
            ))

    threading.Thread(target=loop, daemon=True, name="hr-worker").start()
    return True


start_hr_worker()


def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    """Runs in a forked background thread, once per frame.

    Slice 1: run MediaPipe face landmarks, overlay the mesh + rPPG ROI, and
    publish liveness + face presence to SharedState under the lock.
    """
    img = frame.to_ndarray(format="bgr24")

    with shared.lock:
        shared.frame_count += 1
        fc = shared.frame_count
        ts_ms = fc * 33  # strictly increasing; ~30 fps assumption
        shared.last_frame_ts = time.time()

    result = landmarker.process(img, ts_ms)
    draw(img, result)

    with shared.lock:
        shared.face_detected = result.detected

    # Slice 3: sample the forehead ROI's mean RGB every frame for the HR worker.
    if result.roi_bbox:
        rgb = rppg.sample_roi_rgb(img, result.roi_bbox)
        if rgb is not None:
            with shared.lock:
                shared.rgb_buffer.append(RGBSample(ts=time.time(), r=rgb[0], g=rgb[1], b=rgb[2]))

    # Slice 2: facial emotion, throttled. Failures must not kill the callback thread.
    if result.detected and result.bbox and fc % EMOTION_EVERY == 0:
        try:
            pred = emotion_recognizer.predict(img, result.bbox)
        except Exception:
            pred = None
        if pred is not None:
            label, conf = pred
            with shared.lock:
                shared.latest_emotion = EmotionResult(label=label, confidence=conf, ts=time.time())

    with shared.lock:
        latest = shared.latest_emotion
    if latest and result.detected and result.bbox:
        x1, _, _, y2 = result.bbox
        cv2.putText(
            img, f"{latest.label} {latest.confidence * 100:.0f}%", (x1, y2 + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
        )

    cv2.putText(
        img, "CVEM camera - Slice 2", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
    )
    return av.VideoFrame.from_ndarray(img, format="bgr24")


st.set_page_config(page_title="CVEM Camera", layout="wide")
st.title("CVEM — Contactless Vital & Emotion Monitor (Camera)")
st.caption("Slice 4: live webcam + landmarks + emotion + rPPG heart rate + session logging. Local only; nothing leaves this machine.")

col_video, col_metrics = st.columns([3, 1])

with col_video:
    webrtc_streamer(
        key="cvem-camera",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )

with col_metrics:
    st.subheader("Live metrics")

    @st.fragment(run_every=1.0)
    def metrics_panel() -> None:
        with shared.lock:
            frame_count = shared.frame_count
            last_ts = shared.last_frame_ts
            face = shared.face_detected
            emotion = shared.latest_emotion
            hr = shared.latest_hr
            trend = [bpm for _, bpm in shared.hr_trend]

        live = last_ts and (time.time() - last_ts) < 2.0
        fresh_emotion = emotion and (time.time() - emotion.ts) < 3.0

        if hr and hr.bpm is not None:
            st.metric("Heart rate", f"{hr.bpm:.0f} bpm", hr.quality, delta_color="off")
        else:
            st.metric("Heart rate", "— bpm", (hr.quality if hr else "unavailable"), delta_color="off")

        if fresh_emotion:
            st.metric("Emotion", emotion.label.capitalize(), f"{emotion.confidence * 100:.0f}% conf")
        else:
            st.metric("Emotion", "—")

        if len(trend) >= 2:
            st.line_chart(trend, height=140)

        st.caption(f"face: {'🙂 detected' if face else '— none'}")
        st.caption(f"frames processed: {frame_count}")
        st.caption(f"status: {'🟢 live' if live else '⚪ idle'}")
        st.caption(f"logged rows: {session_logger.count()}")
        st.download_button(
            "⬇ Export session JSON",
            data=session_logger.to_json(),
            file_name=f"cvem_session_{int(session_logger.session_start)}.json",
            mime="application/json",
            use_container_width=True,
            key="export_session",
        )

    metrics_panel()
