"""
use_model.py - Script to use the trained TDT model for predictions

Usage:
    python use_model.py

This script:
1. Loads the trained model from tdt_model.pkl
2. Provides examples of single and batch predictions
3. Offers interactive mode for testing
4. Can process CSV files
"""
import pickle
import sys
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_FILE = "tdt_model.pkl"

# ============================================================================
# LOAD MODEL
# ============================================================================
print("Loading trained model...")
try:
    with open(MODEL_FILE, 'rb') as f:
        detector = pickle.load(f)
    print(f"Model loaded successfully from {MODEL_FILE}")
except FileNotFoundError:
    print(f"ERROR: Model file '{MODEL_FILE}' not found!")
    print("Please train the model first by running: python train_model.py")
    sys.exit(1)

# ============================================================================
# EXAMPLE: PREDICT SINGLE TEXT
# ============================================================================
print("\n" + "="*70)
print("SINGLE TEXT PREDICTION")
print("="*70)

test_text = """
Artificial intelligence has transformed numerous industries through 
machine learning algorithms and neural networks. These systems can 
process vast amounts of data to identify patterns and make predictions 
with remarkable accuracy.
"""

result = detector.detect_single(test_text)

print(f"\nText: {test_text.strip()[:150]}...")
print(f"\nPrediction: {result['prediction']}")
print(f"AI Probability: {result['ai_probability']:.2%}")
print(f"Human Probability: {result['human_probability']:.2%}")
print(f"\nFeatures:")
print(f"  Morphological Energy: {result['morphological_energy']:.4f}")
print(f"  Syntactic Energy: {result['syntactic_energy']:.4f}")
print(f"  Discourse Energy: {result['discourse_energy']:.4f}")

# ============================================================================
# EXAMPLE: PREDICT MULTIPLE TEXTS
# ============================================================================
print("\n" + "="*70)
print("BATCH PREDICTION")
print("="*70)

batch_texts = [
    """Last summer, I went on a road trip with my best friends. 
    We got lost three times, had a flat tire, and ran out of snacks. 
    But honestly, those mishaps made it the best trip ever.""",
    
    """Machine learning algorithms utilize statistical methods to enable 
    systems to improve performance on tasks through experience. Deep neural 
    networks have demonstrated exceptional capabilities in pattern recognition.""",
    
    """My grandmother's apple pie recipe has been in our family for generations. 
    The secret ingredient is a pinch of cardamom, which she learned from her 
    mother who immigrated from Sweden."""
]

predictions = detector.predict(batch_texts)
probabilities = detector.predict_proba(batch_texts)

for i, (text, pred, prob) in enumerate(zip(batch_texts, predictions, probabilities)):
    label = "Human" if pred == 0 else "AI-Generated"
    confidence = prob[int(pred)]
    
    print(f"\nText {i+1}:")
    print(f"Preview: {text.strip()[:80]}...")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Probabilities - Human: {prob[0]:.2%}, AI: {prob[1]:.2%}")

# ============================================================================
# INTERACTIVE MODE
# ============================================================================
print("\n" + "="*70)
print("INTERACTIVE MODE")
print("="*70)
print("Enter text to classify (or 'quit' to exit)")
print("Tip: Paste longer texts for better accuracy")

while True:
    print("\n" + "-"*70)
    user_input = input("\nEnter text: ").strip()
    
    if user_input.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break
    
    if len(user_input) < 20:
        print("⚠️  Text is too short. Please enter at least 20 characters.")
        continue
    
    result = detector.detect_single(user_input)
    
    print(f"\n{'='*70}")
    print(f"RESULT: {result['prediction']}")
    print(f"{'='*70}")
    print(f"AI Probability: {result['ai_probability']:.2%}")
    print(f"Human Probability: {result['human_probability']:.2%}")
    
    # Visual confidence bar
    ai_prob = result['ai_probability']
    bar_length = 40
    ai_bar = int(ai_prob * bar_length)
    human_bar = bar_length - ai_bar
    
    print(f"\nConfidence visualization:")
    print(f"Human [{'█'*human_bar}{' '*ai_bar}] AI")
    print(f"      0%{' '*18}50%{' '*18}100%")

# ============================================================================
# EXAMPLE: PROCESS CSV FILE
# ============================================================================
def predict_from_csv(input_csv, output_csv, text_column='text'):
    """
    Read texts from CSV, predict, and save results
    
    Args:
        input_csv: Path to input CSV file
        output_csv: Path to output CSV file
        text_column: Name of column containing text
    """
    print(f"\nReading from {input_csv}...")
    df = pd.read_csv(input_csv)
    
    if text_column not in df.columns:
        print(f"ERROR: Column '{text_column}' not found in CSV")
        return
    
    print(f"Processing {len(df)} texts...")
    
    texts = df[text_column].tolist()
    predictions = detector.predict(texts)
    probabilities = detector.predict_proba(texts)
    
    # Add results to dataframe
    df['prediction'] = ['Human' if p == 0 else 'AI' for p in predictions]
    df['ai_probability'] = [prob[1] for prob in probabilities]
    df['human_probability'] = [prob[0] for prob in probabilities]
    
    # Save results
    df.to_csv(output_csv, index=False)
    print(f"Results saved to {output_csv}")
    
    # Summary
    ai_count = sum(predictions)
    human_count = len(predictions) - ai_count
    print(f"\nSummary:")
    print(f"  Human texts: {human_count}")
    print(f"  AI texts: {ai_count}")

# Uncomment to use CSV prediction:
# predict_from_csv('input.csv', 'output_with_predictions.csv', text_column='text')