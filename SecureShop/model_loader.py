import os

import streamlit as st
import tensorflow as tf

import config


class CompatibleLSTM(tf.keras.layers.LSTM):
    """LSTM that accepts `time_major`, an old option stored in models saved with Keras 2.
    Keras 3 removed it. The model only ever used the default (False), so it is ignored."""

    def __init__(self, *args, time_major=False, **kwargs):
        if time_major:
            raise ValueError("Models saved with time_major=True are not supported.")
        super().__init__(*args, **kwargs)


@st.cache_resource
def load_model():
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{config.MODEL_PATH}'. "
            "Set SECURESHOP_MODEL_PATH in your environment or .env file."
        )
    return tf.keras.models.load_model(
        config.MODEL_PATH, compile=False, custom_objects={"LSTM": CompatibleLSTM}
    )
