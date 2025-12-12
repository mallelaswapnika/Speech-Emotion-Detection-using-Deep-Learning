"""
Prediction utilities for Speech Emotion Recognition.

Loads the trained model and label encoder, exposes predict(file_or_stream).
"""

import os
import pickle
import numpy as np
import tensorflow as tf

from utils_audio import load_audio, extract_mfcc


# Paths relative to this file
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "ser_cnn_ravdess.h5")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")

# Check existence
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
if not os.path.exists(LABEL_ENCODER_PATH):
    raise FileNotFoundError(f"Label encoder file not found at: {LABEL_ENCODER_PATH}")

# Load model and encoder
model = tf.keras.models.load_model(MODEL_PATH)
with open(LABEL_ENCODER_PATH, "rb") as f:
    le = pickle.load(f)


def predict(file_or_stream):
    """
    Predict emotion from:
    - a file path (string)
    - a Streamlit UploadedFile
    - a Streamlit audio_input object

    Returns
    -------
    emotion_label : str
    probs : np.ndarray
        Probability array aligned with le.classes_
    """
    y, sr = load_audio(file_or_stream)
    mfcc = extract_mfcc(y, sr)
    mfcc = np.expand_dims(mfcc, axis=0)  # add batch dimension

    probs = model.predict(mfcc)[0]
    idx = int(np.argmax(probs))
    return le.classes_[idx], probs
