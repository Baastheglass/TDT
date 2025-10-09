"""
train_model.py - Training script for TDT Detector

Usage:
    python train_model.py

This script:
1. Loads data from AI_Human.csv
2. Trains the TDT detector
3. Evaluates performance
4. Saves the trained model to tdt_model.pkl
"""
import pandas as pd
import pickle
import os
from tdt_detector import TDTDetector
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================================
# CONFIGURATION
# ============================================================================
CSV_FILE = "AI_Human.csv"
TEXT_COLUMN = "text"
LABEL_COLUMN = "generated"

# Model settings - Use DIFFERENT model sizes for better discrimination
REFERENCE_MODEL = "gpt2"          # 124M parameters
SCORING_MODEL = "gpt2-medium"     # 355M parameters - More different from gpt2
DEVICE = "cpu"  # Change to "cuda" if you have GPU

# Alternative model pairs to try:
# REFERENCE_MODEL = "gpt2"
# SCORING_MODEL = "EleutherAI/gpt-neo-125m"
# 
# REFERENCE_MODEL = "distilgpt2"
# SCORING_MODEL = "gpt2-large"

# Training settings
SAMPLE_SIZE = 1000     # Increased sample size for better training
TEST_SIZE = 0.2        # 20% for testing
RANDOM_STATE = 42
MIN_TEXT_LENGTH = 50   # Filter out very short texts

# Output
MODEL_FILE = "tdt_model.pkl"

# ============================================================================
# LOAD DATA
# ============================================================================
print("Loading data from CSV...")
df = pd.read_csv(CSV_FILE)

print(f"Total samples: {len(df)}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nLabel distribution:")
print(df[LABEL_COLUMN].value_counts())

# Filter out very short texts
print(f"\nFiltering texts (minimum {MIN_TEXT_LENGTH} characters)...")
df['text_length'] = df[TEXT_COLUMN].str.len()
df = df[df['text_length'] >= MIN_TEXT_LENGTH]
print(f"Remaining samples after filtering: {len(df)}")

# Sample data if specified
if SAMPLE_SIZE and SAMPLE_SIZE < len(df):
    print(f"\nSampling {SAMPLE_SIZE} texts for faster training...")
    df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
    print(f"Label distribution after sampling:")
    print(df[LABEL_COLUMN].value_counts())

# Extract texts and labels
texts = df[TEXT_COLUMN].tolist()
labels = df[LABEL_COLUMN].tolist()

# Split into train/test
print("\nSplitting data into train/test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=labels
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# ============================================================================
# INITIALIZE AND TRAIN MODEL
# ============================================================================
print("\n" + "="*70)
print("INITIALIZING TDT DETECTOR")
print("="*70)

detector = TDTDetector(
    reference_model_name=REFERENCE_MODEL,
    scoring_model_name=SCORING_MODEL,
    device=DEVICE,
    debug=True  # Enable debug mode to see feature values
)

print("\n" + "="*70)
print("TRAINING MODEL")
print("="*70)
print("This may take a while depending on your dataset size...")
print(f"Using models: {REFERENCE_MODEL} vs {SCORING_MODEL}")

detector.fit(X_train, y_train)

# Check if features are meaningful
print("\n" + "="*70)
print("FEATURE ANALYSIS")
print("="*70)
print("Checking feature distributions...")

# Extract features for a few samples to see if they're meaningful
sample_features = []
for i in range(min(10, len(X_train))):
    feat = detector.extract_tdt_features(X_train[i])
    sample_features.append(feat)

import numpy as np
sample_features = np.array(sample_features)
print(f"\nSample features shape: {sample_features.shape}")
print(f"Feature means: {np.mean(sample_features, axis=0)}")
print(f"Feature stds: {np.std(sample_features, axis=0)}")
print(f"Feature mins: {np.min(sample_features, axis=0)}")
print(f"Feature maxs: {np.max(sample_features, axis=0)}")

if np.max(np.abs(sample_features)) < 0.01:
    print("\n⚠️  WARNING: Features are very small! This may cause poor performance.")
    print("Consider using more different model pairs.")

# ============================================================================
# EVALUATE ON TEST SET
# ============================================================================
print("\n" + "="*70)
print("EVALUATING ON TEST SET")
print("="*70)

predictions = detector.predict(X_test)
probabilities = detector.predict_proba(X_test)

# Calculate accuracy
correct = sum(p == t for p, t in zip(predictions, y_test))
accuracy = correct / len(y_test)

print(f"\nTest Accuracy: {accuracy:.2%}")
print(f"Correct predictions: {correct}/{len(y_test)}")

# Detailed metrics
print("\nClassification Report:")
print(classification_report(y_test, predictions, 
                          target_names=['Human', 'AI-Generated']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, predictions)
print(f"               Predicted Human  Predicted AI")
print(f"Actual Human        {cm[0][0]:5d}          {cm[0][1]:5d}")
print(f"Actual AI           {cm[1][0]:5d}          {cm[1][1]:5d}")

# Show some example predictions
print("\n" + "="*70)
print("SAMPLE PREDICTIONS")
print("="*70)

for i in range(min(5, len(X_test))):
    text_preview = X_test[i][:100] + "..." if len(X_test[i]) > 100 else X_test[i]
    actual = "Human" if y_test[i] == 0 else "AI"
    pred_idx = int(predictions[i])  # Convert to Python int
    predicted = "Human" if pred_idx == 0 else "AI"
    confidence = probabilities[i][pred_idx]
    
    print(f"\nExample {i+1}:")
    print(f"Text: {text_preview}")
    print(f"Actual: {actual} | Predicted: {predicted} | Confidence: {confidence:.2%}")

# ============================================================================
# SAVE MODEL
# ============================================================================
print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

with open(MODEL_FILE, 'wb') as f:
    pickle.dump(detector, f)

print(f"Model saved to: {MODEL_FILE}")
print(f"File size: {os.path.getsize(MODEL_FILE) / (1024*1024):.2f} MB")

print("\n" + "="*70)
print("TRAINING COMPLETE!")
print("="*70)
print(f"\nYou can now use the trained model with: python use_model.py")
print(f"Or load it in your own scripts with:")
print(f"  import pickle")
print(f"  with open('{MODEL_FILE}', 'rb') as f:")
print(f"      detector = pickle.load(f)")