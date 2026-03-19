# 🎙️ Speech Emotion Detection (Classical ML)

## Overview
This project detects human emotions from speech using audio features and machine learning.

## Features
- MFCC, Chroma, Delta features
- RandomForest / SVM model
- Real-time microphone prediction

## How to Run

### 1. Train Model
python train.py

### 2. Predict Emotion (Mic Input)
python predict.py

## Dataset
RAVDESS dataset (not included in repo)

## Accuracy
~70–75% on unseen speakers (actor-wise split)

## Tech Stack
- Python
- Librosa
- Scikit-learn