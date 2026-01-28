# Model Architectures

## 1. XGBoost (Baseline)
- **Type:** Gradient Boosted Decision Trees
- **Input:** Flattened Window (20 days x 5 features = 100 features)
- **Status:** ✅ Implemented & Optimized
- **Performance:** F1 Score ~0.42 (Winner of Week 1)
- **Pros:** Fast, interpretable, handles tabular data well.

## 2. CNN-LSTM (Deep Learning)
- **Type:** Hybrid Neural Network
- **Architecture:**
  - `Conv1D` (32 filters): Extracts local trends/patterns.
  - `MaxPooling`: Reduces noise.
  - `LSTM` (64 units): Captures long-term time dependencies.
  - `Dense`: Output probability (Sigmoid).
- **Input:** 3D Sequence (Batch, 20, 5)
- **Status:** ✅ Implemented & Tracked in MLflow
- **Performance:** Accuracy ~65%, but currently low F1 (Needs hyperparameter tuning).