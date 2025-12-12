import os
import sys
import streamlit as st

# Make sure we can import from ../src
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CURRENT_DIR, "..", "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from prediction import predict  # uses utils_audio + trained model


st.set_page_config(page_title="Speech Emotion Recognition", layout="centered")

st.title("🎤 Speech Emotion Recognition")
st.write(
    "Use your **microphone** or **upload a .wav file**. "
    "The model will analyze the speech and predict the emotion."
)

tab_mic, tab_file = st.tabs(["🎙️ Microphone", "📁 Upload File"])

# ------------- Microphone tab -------------
with tab_mic:
    st.subheader("Record using your microphone")

    mic_audio = st.audio_input("Click to record and stop to finish")

    if mic_audio is not None:
        st.audio(mic_audio, format="audio/wav")

        if st.button("Predict Emotion from Microphone"):
            with st.spinner("Analyzing microphone audio..."):
                emotion, probs = predict(mic_audio)

            st.success(f"Predicted Emotion: **{emotion.upper()}**")

            st.write("Class probabilities:")
            # get label encoder from predict() global namespace
            le = predict.__globals__["le"]
            for label, p in zip(le.classes_, probs):
                st.write(f"- {label}: {p * 100:.2f}%")

# ------------- File upload tab -------------
with tab_file:
    st.subheader("Upload a .wav file")

    uploaded_file = st.file_uploader("Choose a .wav file", type=["wav"])

    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")

        if st.button("Predict Emotion from File"):
            with st.spinner("Analyzing uploaded audio..."):
                emotion, probs = predict(uploaded_file)

            st.success(f"Predicted Emotion: **{emotion.upper()}**")

            st.write("Class probabilities:")
            le = predict.__globals__["le"]
            for label, p in zip(le.classes_, probs):
                st.write(f"- {label}: {p * 100:.2f}%")
