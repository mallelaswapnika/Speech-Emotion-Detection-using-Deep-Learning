

"""
Audio utilities for Speech Emotion Recognition.

- load_audio(source): load from file path or file-like object
- extract_mfcc(y, sr): compute MFCCs and format for CNN input
"""

import numpy as np
import librosa
import soundfile as sf

# Global configuration
SAMPLE_RATE = 22050      # target sampling rate
DURATION = 3.0           # seconds of audio used
N_MFCC = 40              # number of MFCC coefficients
MAX_LEN = 130            # number of time frames for MFCCs


def load_audio(source):
    """
    Load audio from a file path or file-like object.

    Parameters
    ----------
    source : str or file-like
        Path to .wav file OR file-like object (e.g. Streamlit upload / audio_input).

    Returns
    -------
    y : np.ndarray
        1D mono waveform of fixed length (DURATION seconds).
    sr : int
        Sample rate (SAMPLE_RATE).
    """
    # soundfile can read both paths and file-like objects
    y, sr = sf.read(source)

    # Resample if needed
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE

    # Convert to mono if stereo
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    # Fix length to DURATION seconds
    target_len = int(sr * DURATION)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]

    return y, sr


def extract_mfcc(y, sr):
    """
    Compute MFCC features for a waveform and format for CNN.

    Returns
    -------
    mfcc : np.ndarray
        Shape (N_MFCC, MAX_LEN, 1)
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)  # (n_mfcc, time)

    # Pad or trim along time axis
    if mfcc.shape[1] < MAX_LEN:
        mfcc = np.pad(mfcc, ((0, 0), (0, MAX_LEN - mfcc.shape[1])), mode="constant")
    else:
        mfcc = mfcc[:, :MAX_LEN]

    # Add channel dimension: (n_mfcc, max_len, 1)
    mfcc = np.expand_dims(mfcc, axis=-1)
    return mfcc
