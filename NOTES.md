# End-of-Turn (EOT) Detection Notes

## Project Overview
This repository implements an end-of-turn (EOT) detection model for voice agents. Instead of relying on a naive silence-timer which forces the agent to wait too long[cite: 3], this approach uses prosodic features to anticipate when a user is done speaking.

## Current Architecture
* **`baseline.py`**: A silence-only baseline where every pause is treated as an end-of-turn (`p_eot = 1.0`)[cite: 3].
* **`features.py`**: Audio processing utilities including `frame_energy_db` (short-time energy) and `f0_contour` (autocorrelation-based pitch tracking)[cite: 4].
* **`train.py`**: Extracts 7 prosodic features, trains a constrained `RandomForestClassifier` (`max_depth=5`, `min_samples_leaf=2`), and saves `model.pkl`[cite: 7].
* **`predict.py`**: Loads the trained model and unseen audio (using `librosa`), extracting the same 7 features to generate EOT probabilities[cite: 5].
* **`score.py`**: Evaluates the mean response delay and interruption rate under a strict 5% budget limit[cite: 6].

## Feature Engineering Status
We are currently extracting 7 features from the 2.0 seconds of speech strictly preceding the pause[cite: 5, 7]:
1. `recent_energy`: Mean energy of the last 10 frames[cite: 5].
2. `energy_diff`: Difference between recent energy and past energy[cite: 5].
3. `energy_var`: Overall variance of the energy[cite: 5].
4. `energy_ratio`: Terminal decay (recent energy vs. mean energy)[cite: 7].
5. `recent_pitch`: Median pitch of the last 5 voiced frames[cite: 5].
6. `pitch_diff`: Difference between recent pitch and past pitch[cite: 5].
7. `pitch_trend`: Pitch slope across the voiced tail[cite: 7].

## Performance Log & Observations
* **Overfitting Journey**: Initial Random Forest attempts massively overfit the training data, leading to a held-out accuracy worse than chance (~0.597)[cite: 2]. Constraining the tree and introducing terminal audio features (like `energy_ratio` and `pitch_trend`) resolved this on English data[cite: 2, 7].
* **English Benchmark**: The model achieves a 355 ms mean response delay at a 4.0% interruption rate, with an AUC of 0.982[cite: 2].
* **Cross-Lingual Drop**: When evaluated on the Hindi dataset, the delay increases to 850 ms (at 5.0% interruptions) and the AUC drops to 0.567[cite: 2].
* **Next Steps**: The significant performance drop on Hindi confirms the model is overfitting to English acoustic patterns[cite: 2]. We need to optimize the feature extraction to be more language-agnostic before proceeding further.