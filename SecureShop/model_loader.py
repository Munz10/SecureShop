import os

import streamlit as st
import tensorflow as tf

import config


@st.cache_resource
def load_model():
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{config.MODEL_PATH}'. "
            "Set SECURESHOP_MODEL_PATH in your environment or .env file."
        )
    return tf.keras.models.load_model(config.MODEL_PATH, compile=False)
