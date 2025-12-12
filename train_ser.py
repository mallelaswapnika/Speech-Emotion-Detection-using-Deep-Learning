"""
Train a CNN for Speech Emotion Recognition on the RAVDESS dataset.

Usage:
    python src/train_ser.py
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.utils import to_categorical
import pickle

from utils_audio import load_audio, extract_mfcc, N_MFCC, MAX_LEN


# Paths relative to this file
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data", "ravdess")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "ser_cnn_ravdess.h5")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")

# Emotion codes for RAVDESS
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def parse_emotion(filename: str):
    """
    Parse emotion code from RAVDESS filename.

    Example filename: 03-01-05-01-02-01-12.wav
    Emotion code is the 3rd part: '05' -> 'angry'
    """
    parts = filename.split("-")
    if len(parts) < 3:
        return None
    code = parts[2]
    return EMOTION_MAP.get(code)


def load_dataset():
    """Walk through DATA_DIR and build X, y arrays."""
    X, y = [], []
    print("Loading audio from:", DATA_DIR)

    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue

            emotion = parse_emotion(f)
            if emotion is None:
                continue

            path = os.path.join(root, f)
            try:
                y_audio, sr = load_audio(path)
                mfcc = extract_mfcc(y_audio, sr)
                X.append(mfcc)
                y.append(emotion)
            except Exception as e:
                print("Error with file:", path, "->", e)

    X = np.array(X)
    y = np.array(y)
    print("X shape:", X.shape, "y shape:", y.shape)
    return X, y


def build_model(num_classes: int):
    """Build a simple 2D-CNN for MFCC inputs."""
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(N_MFCC, MAX_LEN, 1)),
        MaxPooling2D((2, 2)),
        Dropout(0.3),

        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Dropout(0.3),

        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    X, y = load_dataset()
    if X.size == 0:
        raise RuntimeError("No data loaded. Check that data/ravdess contains Actor_01, Actor_02, ...")

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_cat = to_categorical(y_encoded)
    num_classes = y_cat.shape[1]
    print("Classes:", le.classes_)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_cat
    )

    # Build and train model
    model = build_model(num_classes)
    model.summary()

    EPOCHS = 25
    BATCH_SIZE = 32

    model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
    )

    # Save model and label encoder
    model.save(MODEL_PATH)
    with open(LABEL_ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)

    print("Saved model to:", MODEL_PATH)
    print("Saved label encoder to:", LABEL_ENCODER_PATH)


if __name__ == "__main__":
    main()
