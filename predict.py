import numpy as np
import librosa
import joblib
import sounddevice as sd
from scipy.io.wavfile import write

# -----------------------------
# CONFIG
# -----------------------------
SAMPLE_RATE = 22050
DURATION = 3
N_MFCC = 40

emotion_dict = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("emotion_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# FEATURE EXTRACTION (MATCH TRAIN.PY EXACTLY)
# -----------------------------
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    # Same length logic
    max_len = DURATION * sr
    if len(audio) < max_len:
        audio = np.pad(audio, (0, max_len - len(audio)))
    else:
        audio = audio[:max_len]

    # SAME FEATURES AS TRAINING
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    mel = librosa.feature.melspectrogram(y=audio, sr=sr)

    feature = np.hstack((
        np.mean(mfcc, axis=1),
        np.mean(chroma, axis=1),
        np.mean(mel, axis=1)
    ))

    return feature

# -----------------------------
# RECORD AUDIO
# -----------------------------
def record_audio(filename="test.wav"):
    print("🎙️ Recording...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()

    # Fix shape (VERY IMPORTANT)
    audio = audio.flatten()

    write(filename, SAMPLE_RATE, audio)
    print("Recording complete!")

    return filename

# -----------------------------
# PREDICT
# -----------------------------
def predict_emotion(file_path):
    features = extract_features(file_path)

    # reshape for scaler
    features = scaler.transform([features])

    prediction = model.predict(features)[0]

    # map code → emotion
    return emotion_dict[prediction]

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    file = record_audio()
    emotion = predict_emotion(file)

    print("\n🎯 Predicted Emotion:", emotion)
    