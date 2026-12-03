import psutil
import streamlit as st

import config
from cctv import live_detection_page
from streamlit_ui import upload_video
from video_view import video_view_page

logger = config.get_logger("secureshop.main", config.UPLOAD_LOG)

# Initialize session state for page navigation
if 'page' not in st.session_state:
    st.session_state.page = 'home'


def navigate(page):
    st.session_state.page = page
    # Leaving the live page stops the camera loop
    if page != 'live':
        st.session_state.cctv_running = False


# Navigation
st.sidebar.button("Home", on_click=navigate, args=('home',))
st.sidebar.button("Upload Video", on_click=navigate, args=('upload_video',))
st.sidebar.button("View Videos", on_click=navigate, args=('video_view',))
st.sidebar.button("Live Camera", on_click=navigate, args=('live',))

logger.info(f"CPU Usage: {psutil.cpu_percent()}% | Memory Usage: {psutil.virtual_memory().percent}%")

# Page rendering
if st.session_state.page == 'home':
    st.title("SecureShop: Shoplifting Detector")
    st.header("Welcome to SecureShop")
elif st.session_state.page == 'upload_video':
    upload_video()
elif st.session_state.page == 'video_view':
    video_view_page()
elif st.session_state.page == 'live':
    live_detection_page()
