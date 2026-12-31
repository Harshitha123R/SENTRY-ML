# Architecture
```mermaid
flowchart TD
  I[Image] --> P[Preprocess to 28x28] --> C[CNN] --> L[10 logits]
  L --> E[Energy]
  L --> S[Softmax: confidence, entropy]
  E --> D{Energy above limit?}
  D -- yes --> R[REJECT]
  D -- no --> Q{Confident and low entropy?}
  S --> Q
  Q -- yes --> A[ACCEPT]
  Q -- no --> U[UNCERTAIN]
```
CNN: Conv(32) - ReLU - Pool - Conv(64) - ReLU - Pool - FC(128) - ReLU - Dropout(0.5) - FC(10).

| Module | Responsibility |
|---|---|
| config | paths, hyperparameters, threshold quantiles |
| dataset | transforms and reproducible splits |
| model / train | CNN, training loop, checkpoint, history |
| uncertainty / ood_detection | scores and metrics |
| decision_engine | thresholds and the three outcomes |
| evaluate | metrics and plots |
| utils / app.py | preprocessing, loading, user interface |

The app, evaluation and tests all call the same `decide()` function.
