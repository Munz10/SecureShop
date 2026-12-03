import datetime
import os
import shutil
import subprocess
import time

import cv2
import numpy as np

import config

OUTPUT_DIRECTORY = str(config.OUTPUT_DIRECTORY)
logger = config.get_logger("secureshop.video", config.UPLOAD_LOG)


def frame_skip_for(fps):
    """Sample ~1 frame per second, exactly as during training (int(fps)).
    Guards against videos whose FPS metadata is missing (0) or below 1."""
    return max(1, int(fps or 0))


def to_model_frame(frame):
    """Resize + grayscale a BGR frame the same way as the training pipeline."""
    frame = cv2.resize(frame, config.FRAME_SIZE)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def frames_to_sequence(frames):
    """Turn a list of SEQ_LENGTH grayscale frames into a (SEQ_LENGTH, H, W, 1) float array."""
    sequence = np.array(frames).astype('float32') / 255.0
    return np.expand_dims(sequence, axis=-1)


def preprocess_video(video_path):
    """Return an array of shape (n_sequences, SEQ_LENGTH, 128, 128, 1).

    Sequence i covers raw frames [i * SEQ_LENGTH * skip, (i + 1) * SEQ_LENGTH * skip),
    where skip = frame_skip_for(fps). A trailing partial sequence is dropped.
    """
    start_time = time.time()
    cap = cv2.VideoCapture(video_path)
    frame_skip = frame_skip_for(cap.get(cv2.CAP_PROP_FPS))

    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_skip == 0:
            frames.append(to_model_frame(frame))
        frame_count += 1
    cap.release()

    seq_length = config.SEQ_LENGTH
    video_sequences = [
        frames_to_sequence(frames[i:i + seq_length])
        for i in range(0, len(frames) - seq_length + 1, seq_length)
    ]

    elapsed_time = time.time() - start_time
    print(f"Processing Time: {elapsed_time} seconds")
    logger.info(f"Preprocessing time: {elapsed_time:.3f} s "
                f"({frame_count} frames -> {len(video_sequences)} sequences)")
    return np.array(video_sequences)


def save_annotated_video(video_path, predictions, threshold=config.THRESHOLD):
    """Overlay predictions on the original video and re-encode it to H.264.

    Each prediction is drawn on the raw frames its input sequence was sampled from.
    Frames after the last full sequence were not analysed and are labelled as such.
    """
    start_time = time.time()
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_per_prediction = frame_skip_for(fps) * config.SEQ_LENGTH

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(OUTPUT_DIRECTORY, f"annotated_video_{timestamp_str}.mp4")
    out = cv2.VideoWriter(output_path, fourcc, fps or 25, (width, height))

    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pred_index = frame_index // frames_per_prediction
        if pred_index < len(predictions):
            prediction = float(predictions[pred_index][0])
            text = "Shoplifting" if prediction > threshold else "Normal"
            color = (0, 0, 255) if text == "Shoplifting" else (0, 255, 0)
            text = f"{text} ({prediction:.2f})"
        else:
            text, color = "Not analysed", (200, 200, 200)
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        out.write(frame)
        frame_index += 1

    cap.release()
    out.release()

    # Re-encode to H.264 so browsers can play it
    converted_path = output_path.replace(".mp4", "_shoplift.mp4")
    ffmpeg_command = ["ffmpeg", "-i", output_path, "-c:v", "libx264", "-crf", "23", "-y", converted_path]
    subprocess.run(ffmpeg_command, check=True)
    os.remove(output_path)

    display_video_path = str(config.DISPLAY_VIDEO_PATH)
    shutil.copyfile(converted_path, display_video_path)

    logger.info(f"Annotation + encoding time: {time.time() - start_time:.3f} s")
    return converted_path, display_video_path
