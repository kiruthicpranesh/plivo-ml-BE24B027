import argparse
import pickle
import numpy as np
import pandas as pd
import os
import glob
import librosa

# Import your helper functions from the starter code (adjust if they are in a different file)
from features import speech_before, frame_energy_db, f0_contour 

def extract_features(x, sr, pause_start):
    """Must match the exact 7 features used in train.py"""
    speech = speech_before(x, sr, pause_start, window_s=2.0)
    
    if len(speech) < sr * 0.1:
        return np.zeros(7) 
        
    energy = frame_energy_db(speech, sr)
    pitch = f0_contour(speech, sr)
    
    # --- Energy Features ---
    if len(energy) >= 20:
        recent_energy = np.mean(energy[-10:])       
        past_energy = np.mean(energy[-20:-10])      
        energy_diff = recent_energy - past_energy
        energy_var = np.var(energy)
        energy_ratio = recent_energy - (np.mean(energy) + 1e-6)
    else:
        recent_energy = np.mean(energy) if len(energy) > 0 else 0
        energy_diff = 0
        energy_var = 0
        energy_ratio = 0
        
    # --- Pitch (F0) Features ---
    voiced_pitch = pitch[pitch > 0]
    
    if len(voiced_pitch) >= 10:
        recent_pitch = np.median(voiced_pitch[-5:])
        past_pitch = np.median(voiced_pitch[-10:-5])
        pitch_diff = recent_pitch - past_pitch
        pitch_trend = (voiced_pitch[-1] - voiced_pitch[0]) / len(voiced_pitch)
    else:
        recent_pitch = np.median(voiced_pitch) if len(voiced_pitch) > 0 else 0
        pitch_diff = 0
        pitch_trend = 0
        
    context_duration = len(speech) / sr
    
    return np.array([
        recent_energy, 
        energy_diff, 
        energy_var, 
        energy_ratio,
        recent_pitch, 
        pitch_diff, 
        pitch_trend
    ])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to evaluation data directory")
    parser.add_argument("--out", type=str, required=True, help="Path to output CSV")
    parser.add_argument("--model", type=str, default="model.pkl", help="Path to saved model")
    args = parser.parse_args()

    # 1. Load the trained model
    print(f"Loading saved model from {args.model}...")
    with open(args.model, 'rb') as f:
        clf = pickle.load(f)

    # 2. Load the evaluation metadata
    csv_path = os.path.join(args.data_dir, "pauses.csv")
    df = pd.read_csv(csv_path)
    
    predictions = []
    
    # 3. Iterate through unseen data and predict
    print(f"Processing {len(df)} pauses from {args.data_dir}...")
    for idx, row in df.iterrows():
        audio_path = os.path.join(args.data_dir, "audio", row['audio_file'])
        
        # Load audio up to the pause
        try:
            # librosa loads as floating point time-series
            x, sr = librosa.load(audio_path, sr=None) 
            pause_start_sec = row['pause_start']
            
            # Extract the exact same 7 features
            feats = extract_features(x, sr, pause_start_sec)
            
            # Predict probability of end-of-turn (Class 1)
            # reshape(1, -1) because predict_proba expects a 2D array
            prob = clf.predict_proba(feats.reshape(1, -1))[0][1] 
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            prob = 0.0 # Fallback 
            
        predictions.append(prob)

    # 4. Save predictions
    df['prediction'] = predictions
    # Save only the required columns for score.py
    out_df = df[['audio_file', 'pause_start', 'prediction']]
    out_df.to_csv(args.out, index=False)
    print(f"Wrote {len(out_df)} predictions -> {args.out}")

if __name__ == "__main__":
    main()