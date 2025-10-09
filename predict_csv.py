"""
predict_csv.py - Batch prediction script for CSV files

Usage:
    python predict_csv.py input.csv output.csv
    python predict_csv.py input.csv output.csv --text-column my_text_column

This script processes an entire CSV file and adds prediction columns.
"""
import pickle
import sys
import pandas as pd
from tqdm import tqdm
import argparse

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_FILE = "tdt_model.pkl"

# ============================================================================
# PARSE ARGUMENTS
# ============================================================================
parser = argparse.ArgumentParser(description='Predict AI vs Human text from CSV file')
parser.add_argument('input_csv', help='Input CSV file path')
parser.add_argument('output_csv', help='Output CSV file path')
parser.add_argument('--text-column', default='text', 
                   help='Name of column containing text (default: text)')
parser.add_argument('--batch-size', type=int, default=32,
                   help='Number of texts to process at once (default: 32)')
parser.add_argument('--skip-errors', action='store_true',
                   help='Skip rows with errors instead of stopping')

args = parser.parse_args()

# ============================================================================
# LOAD MODEL
# ============================================================================
print("Loading trained model...")
try:
    with open(MODEL_FILE, 'rb') as f:
        detector = pickle.load(f)
    print(f"✓ Model loaded from {MODEL_FILE}")
except FileNotFoundError:
    print(f"ERROR: Model file '{MODEL_FILE}' not found!")
    print("Please train the model first by running: python train_model.py")
    sys.exit(1)

# ============================================================================
# LOAD DATA
# ============================================================================
print(f"\nLoading data from {args.input_csv}...")
try:
    df = pd.read_csv(args.input_csv)
    print(f"✓ Loaded {len(df)} rows")
except Exception as e:
    print(f"ERROR loading CSV: {e}")
    sys.exit(1)

# Validate text column exists
if args.text_column not in df.columns:
    print(f"ERROR: Column '{args.text_column}' not found in CSV")
    print(f"Available columns: {', '.join(df.columns)}")
    sys.exit(1)

# ============================================================================
# PROCESS DATA
# ============================================================================
print(f"\nProcessing texts from column '{args.text_column}'...")
print(f"Using batch size: {args.batch_size}")

texts = df[args.text_column].tolist()
predictions = []
probabilities_ai = []
probabilities_human = []

# Process in batches with progress bar
total_batches = (len(texts) + args.batch_size - 1) // args.batch_size

try:
    for i in tqdm(range(0, len(texts), args.batch_size), 
                  total=total_batches, 
                  desc="Processing"):
        batch = texts[i:i + args.batch_size]
        
        try:
            # Get predictions for batch
            batch_preds = detector.predict(batch)
            batch_probs = detector.predict_proba(batch)
            
            predictions.extend(batch_preds)
            probabilities_ai.extend([prob[1] for prob in batch_probs])
            probabilities_human.extend([prob[0] for prob in batch_probs])
            
        except Exception as e:
            if args.skip_errors:
                print(f"\nWarning: Error processing batch {i//args.batch_size}: {e}")
                # Add None values for failed batch
                predictions.extend([None] * len(batch))
                probabilities_ai.extend([None] * len(batch))
                probabilities_human.extend([None] * len(batch))
            else:
                print(f"\nERROR processing batch {i//args.batch_size}: {e}")
                raise

except KeyboardInterrupt:
    print("\n\nInterrupted by user. Saving partial results...")
    # Pad with None if interrupted
    remaining = len(texts) - len(predictions)
    predictions.extend([None] * remaining)
    probabilities_ai.extend([None] * remaining)
    probabilities_human.extend([None] * remaining)

# ============================================================================
# SAVE RESULTS
# ============================================================================
print("\nAdding prediction columns to dataframe...")

# Convert predictions to labels
df['prediction'] = ['Human' if p == 0 else 'AI-Generated' if p == 1 else 'Error' 
                    for p in predictions]
df['ai_probability'] = probabilities_ai
df['human_probability'] = probabilities_human

# Save to CSV
print(f"Saving results to {args.output_csv}...")
df.to_csv(args.output_csv, index=False)
print(f"✓ Results saved!")

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================
print("\n" + "="*70)
print("SUMMARY")
print("="*70)

valid_predictions = [p for p in predictions if p is not None]
if valid_predictions:
    ai_count = sum(1 for p in valid_predictions if p == 1)
    human_count = sum(1 for p in valid_predictions if p == 0)
    error_count = len(predictions) - len(valid_predictions)
    
    print(f"\nTotal texts processed: {len(predictions)}")
    print(f"  Human texts: {human_count} ({human_count/len(valid_predictions)*100:.1f}%)")
    print(f"  AI texts: {ai_count} ({ai_count/len(valid_predictions)*100:.1f}%)")
    if error_count > 0:
        print(f"  Errors: {error_count}")
    
    # Confidence statistics
    valid_ai_probs = [p for p in probabilities_ai if p is not None]
    if valid_ai_probs:
        import numpy as np
        print(f"\nAI Probability Statistics:")
        print(f"  Mean: {np.mean(valid_ai_probs):.2%}")
        print(f"  Median: {np.median(valid_ai_probs):.2%}")
        print(f"  Std Dev: {np.std(valid_ai_probs):.2%}")
else:
    print("No valid predictions generated.")

print("\n" + "="*70)
print("DONE!")
print("="*70)
print(f"\nOutput file: {args.output_csv}")
print(f"Columns added: prediction, ai_probability, human_probability")