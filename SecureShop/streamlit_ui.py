import os
import tempfile
import time

import streamlit as st

import config
from email_sender import send_email_with_attachment
from model_loader import load_model
from video_processor import OUTPUT_DIRECTORY, preprocess_video, save_annotated_video

logger = config.get_logger("secureshop.upload", config.UPLOAD_LOG)


def upload_video():
    st.title("SecureShop: Shoplifting Detector")
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)

    uploaded_file = st.file_uploader("Choose a video file", type=['mp4'])
    if uploaded_file is None:
        return

    video_path = None
    with st.spinner("Analysing video..."):
        try:
            # Write the upload to disk once and reuse it for preprocessing and annotation
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmpfile:
                tmpfile.write(uploaded_file.getvalue())
                video_path = tmpfile.name

            model = load_model()
            test_video_sequences = preprocess_video(video_path)
            if len(test_video_sequences) == 0:
                st.warning(f"The video is too short to analyse: at least "
                           f"{config.SEQ_LENGTH} seconds of footage is needed.")
                return

            inference_start = time.time()
            predictions = model.predict(test_video_sequences)
            logger.info(f"Inference time: {time.time() - inference_start:.3f} s "
                        f"for {len(test_video_sequences)} sequences")

            converted_path, display_video_path = save_annotated_video(video_path, predictions)

            shoplifting_detected = any(pred[0] > config.THRESHOLD for pred in predictions)
            if shoplifting_detected:
                detection_time = time.time()
                if config.email_configured():
                    send_email_with_attachment(
                        "Shoplifting Detected",
                        "Shoplifting activity has been detected. "
                        "Please find the attached video clip for review.",
                        config.ALERT_RECIPIENT,
                        display_video_path,
                    )
                    latency = time.time() - detection_time
                    logger.info(f"Alert latency: {latency:.3f} s")
                    st.success("Shoplifting detected. An alert email has been sent.")
                else:
                    st.warning("Shoplifting detected, but email alerts are not configured "
                               "(see .env.example). The clip was saved for review.")
            else:
                os.remove(converted_path)
                st.info("No shoplifting activity detected.")

            st.video(display_video_path, format='video/mp4')
            st.success("Video processed and predictions visualized!")
        except Exception as e:
            logger.exception("Video processing failed")
            st.error(f"An error occurred: {e}")
        finally:
            if video_path and os.path.exists(video_path):
                os.remove(video_path)
