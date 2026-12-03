import os

import streamlit as st

import config


def video_view_page():
    st.title("SecureShop: Shoplifting Detector")
    st.write("Select video from side bar for review")

    video_folder = str(config.OUTPUT_DIRECTORY)
    os.makedirs(video_folder, exist_ok=True)
    video_files = sorted(
        f for f in os.listdir(video_folder) if os.path.isfile(os.path.join(video_folder, f))
    )
    if not video_files:
        st.info("No detected videos yet.")
        return

    st.sidebar.header("Video Files")
    selected_video = st.sidebar.radio("Select a video file", video_files)

    if selected_video:
        st.sidebar.subheader("Selected Video:")
        st.sidebar.write(selected_video)

        with open(os.path.join(video_folder, selected_video), "rb") as video_file:
            st.video(video_file.read())
