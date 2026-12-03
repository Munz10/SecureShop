"""Real-time shoplifting detection from a webcam / CCTV feed.

Shown as the "Live Camera" page in main.py, or run on its own with
`streamlit run cctv.py`.

The camera is read continuously for display, but one frame is sampled per second
(matching the ~1 fps sampling used in training). The model is run on a sliding
window of the last SEQ_LENGTH sampled frames, so a new prediction appears every
second once the first window has filled.
"""
import time
from collections import deque

import cv2
import numpy as np
import psutil
import streamlit as st

import config
from model_loader import load_model
from video_processor import frames_to_sequence, to_model_frame

logger = config.get_logger("secureshop.cctv", config.CCTV_LOG)


def _start():
    st.session_state.cctv_running = True


def _stop():
    st.session_state.cctv_running = False


def live_detection_page(camera_index=0):
    st.title("SecureShop: Live Shoplifting Detection")
    st.session_state.setdefault("cctv_running", False)

    col_start, col_stop = st.columns(2)
    col_start.button("Start Detection", on_click=_start,
                     disabled=st.session_state.cctv_running)
    col_stop.button("Stop Detection", on_click=_stop,
                    disabled=not st.session_state.cctv_running)

    if not st.session_state.cctv_running:
        st.info("Detection is stopped.")
        return

    model = load_model()
    frame_placeholder = st.empty()
    status_placeholder = st.empty()

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        st.session_state.cctv_running = False
        st.error("Could not open the camera.")
        return

    window = deque(maxlen=config.SEQ_LENGTH)
    last_sample = 0.0
    label, color, score = "Collecting frames...", (200, 200, 200), None

    # Clicking "Stop" re-runs the script, which interrupts this loop; the
    # `finally` block guarantees the camera is released when that happens.
    try:
        while st.session_state.cctv_running:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to capture frame from the camera.")
                break

            now = time.time()
            if now - last_sample >= 1.0:
                last_sample = now
                window.append(to_model_frame(frame))

                if len(window) == config.SEQ_LENGTH:
                    sequence = np.expand_dims(frames_to_sequence(list(window)), axis=0)
                    t0 = time.time()
                    score = float(model.predict(sequence, verbose=0)[0][0])
                    latency = time.time() - t0
                    is_theft = score > config.THRESHOLD
                    label = "Shoplifting" if is_theft else "Normal"
                    color = (0, 0, 255) if is_theft else (0, 255, 0)
                    logger.info(f"Prediction {score:.3f} ({label}), latency {latency:.3f} s, "
                                f"CPU {psutil.cpu_percent()}%, "
                                f"memory {psutil.virtual_memory().percent}%")

            text = label if score is None else f"{label} ({score:.2f})"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            frame_placeholder.image(frame, channels="BGR")
            if score is not None and score > config.THRESHOLD:
                status_placeholder.error(f"Possible shoplifting detected (score {score:.2f})")
            else:
                status_placeholder.empty()
    finally:
        cap.release()


if __name__ == "__main__":
    live_detection_page()
