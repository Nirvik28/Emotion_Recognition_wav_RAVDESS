import os
import numpy as np
import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib

# -----------------------------
# CONFIG
# -----------------------------
DATA_PATH = "."
SAMPLE_RATE = 22050
N_MFCC = 40
MAX_DURATION = 3  # seconds

# -----------------------------
# EMOTION MAP
# -----------------------------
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
# FEATURE EXTRACTION
# -----------------------------
def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=22050)

        # Normalize length
        max_len = 3 * sr
        if len(audio) < max_len:
            audio = np.pad(audio, (0, max_len - len(audio)))
        else:
            audio = audio[:max_len]

        # Extract multiple features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        mel = librosa.feature.melspectrogram(y=audio, sr=sr)

        # Combine features
        feature = np.hstack((
            np.mean(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.mean(mel, axis=1)
        ))

        return feature

    except Exception as e:
        print("Error:", file_path, e)
        return None

# -----------------------------
# LOAD DATA
# -----------------------------
X, y = [], []

for actor_folder in os.listdir(DATA_PATH):

    if not actor_folder.startswith("Actor_"):
        continue

    actor_path = os.path.join(DATA_PATH, actor_folder)

    if os.path.isdir(actor_path):
        print("Processing:", actor_folder)

        for file in os.listdir(actor_path):

            if file.endswith(".wav"):
                file_path = os.path.join(actor_path, file)

                parts = file.split("-")
                if len(parts) < 3:
                    continue

                emotion_code = parts[2]

                if emotion_code in emotion_dict:
                    features = extract_features(file_path)

                    if features is not None:
                        X.append(features)
                        y.append(emotion_code)

X = np.array(X)
y = np.array(y)

print("\nTotal samples:", len(X))

# -----------------------------
# SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# MODEL
# -----------------------------
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

print("\nTraining model...")
model.fit(X_train, y_train)

# -----------------------------
# PREDICTION
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# METRICS
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("\n📊 MODEL PERFORMANCE:")
print(f"Accuracy  : {accuracy:.2f}  ({accuracy*100:.2f}%)")
print(f"Precision : {precision:.2f}")
print(f"Recall    : {recall:.2f}")
print(f"F1 Score  : {f1:.2f}")

print("\nDetailed Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# SAVE
# -----------------------------
joblib.dump(model, "emotion_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and scaler saved successfully!")