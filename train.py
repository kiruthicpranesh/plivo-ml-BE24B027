"""Skeleton: prosodic features + classifier. Runs as-is, scores poorly ON
PURPOSE. Your hour goes into extract_features() and what you learn from
your errors.

    python train.py --data_dir eot_data/english --out predictions.csv

Ideas worth testing (this is the assignment, not a checklist):
  - F0 slope over the last voiced region (statements fall, continuations
    often stay level or rise)
  - final-syllable lengthening: last voiced stretch duration vs the
    speaker's average
  - energy decay rate into the pause
  - speaking-rate context, position of the pause within the turn so far
  - anything you discover by LISTENING to your misclassified pauses
"""
import argparse
import csv
import os
import pickle  # Added to save the model

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

from features import load_wav, speech_before, frame_energy_db, f0_contour

def extract_features(x, sr, pause_start):
    speech = speech_before(x, sr, pause_start, window_s=2.0)
    
    if len(speech) < sr * 0.1:
        return np.zeros(7) # 7 features total
        
    energy = frame_energy_db(speech, sr)
    pitch = f0_contour(speech, sr)
    
    # --- Energy Features ---
    if len(energy) >= 20:
        recent_energy = np.mean(energy[-10:])       
        past_energy = np.mean(energy[-20:-10])      
        energy_diff = recent_energy - past_energy
        energy_var = np.var(energy)
        # Ratio of recent energy to overall mean energy (Terminal Decay)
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
        # Pitch trend / slope across the voiced tail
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    X, y, groups, keys = [], [], [], []
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        X.append(extract_features(x, sr, float(r["pause_start"])))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
    X, y = np.array(X), np.array(y)

    # quick sanity check on held-out TURNS (never split a turn across sets)
    # quick sanity check on held-out TURNS (never split a turn across sets)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
                  .split(X, y, groups))
                  
    # We are forcing the model to be simpler to prevent memorization
    clf = RandomForestClassifier(
        n_estimators=100, 
        max_depth=5,            # Prevent trees from getting too deep
        min_samples_leaf=2,     # Require at least 5 samples per leaf to generalize
        random_state=42         # Set a seed so our results are reproducible
    )
    clf.fit(X[tr], y[tr])
    print(f"held-out turn accuracy: {clf.score(X[te], y[te]):.3f} "
          f"(chance ~ {max(np.mean(y), 1-np.mean(y)):.3f})")

    # refit on everything, write predictions for the scorer
    clf.fit(X, y)
    
    # SAVE THE MODEL for predict.py
    with open("model.pkl", "wb") as f:
        pickle.dump(clf, f)
    print("Saved trained model to model.pkl")

    p = clf.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")
    print("NOTE for your final predict.py: it must load a SAVED model and "
          "predict on unseen data, not refit like this sanity script.")


if __name__ == "__main__":
    main()
