# PROJECT SENTRY
### An Intelligent ML System That Knows When Not to Predict.

PROJECT SENTRY is an intelligent machine learning system that goes beyond conventional classification by evaluating whether a prediction should be trusted.

It combines a Convolutional Neural Network (CNN) with confidence estimation, uncertainty quantification and Out-of-Distribution (OOD) detection to make one of three decisions:

- **ACCEPT** – The input appears familiar and the prediction is sufficiently reliable.
- **UNCERTAIN** – The input may be familiar, but the prediction is not sufficiently reliable.
- **REJECT** – The input appears significantly different from the training distribution.

Instead of blindly producing predictions, SENTRY evaluates when it should refrain from making one.

## Key Features

- CNN-based handwritten digit classification.
- Maximum Softmax Probability (MSP) for confidence estimation.
- Predictive entropy for uncertainty quantification.
- Energy-based Out-of-Distribution detection.
- Validation-based decision threshold calibration.
- Explainable ACCEPT / UNCERTAIN / REJECT decisions.
- Interactive Streamlit dashboard.
- Automated testing and evaluation.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Datasets | MNIST, Fashion-MNIST |
| Data Processing | NumPy, Pandas |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Interface | Streamlit |
| Testing | Pytest |

## Project Workflow

1. Train a CNN on the MNIST handwritten digit dataset.
2. Calculate prediction confidence and predictive entropy.
3. Calculate energy scores to identify unfamiliar inputs.
4. Calibrate decision thresholds using MNIST validation data.
5. Apply the decision engine to classify inputs as ACCEPT, UNCERTAIN or REJECT.
6. Evaluate performance on MNIST and Fashion-MNIST.

Fashion-MNIST is used as an initial OOD benchmark, not for training the digit classifier.

## Experimental Results

**Experimental setup:** Seed 42, 8 training epochs, CPU.

### Classification and Selective Prediction

| Metric | Ordinary CNN | Confidence-only | SENTRY |
|---|---:|---:|---:|
| Accuracy on accepted MNIST | 99.16% | 99.93% | 99.95% |
| Macro F1 | 0.9915 | 0.9993 | 0.9995 |
| MNIST coverage | 100% | 95.50% | 94.13% |
| Fashion-MNIST accepted rate | 100% | 5.63% | 0.68% |
| Mixed-stream selective risk | 50.42% | 5.64% | 0.77% |

### OOD Detection Performance

| OOD Score | AUROC | AUPR | OOD acceptance at 95% ID retention |
|---|---:|---:|---:|
| MSP | 0.9865 | 0.9827 | 4.34% |
| Energy | 0.9960 | 0.9954 | 0.58% |

SENTRY achieved 99.95% accuracy on accepted MNIST samples while accepting only 0.68% of Fashion-MNIST samples.

These results demonstrate the potential of combining prediction reliability with OOD detection.

Results may vary slightly across hardware and library versions.

## Known Limitations

- Fashion-MNIST is an initial OOD benchmark. It does not represent every possible unfamiliar input.
- A solid black square on a white background was accepted as the digit 0 during manual testing.
- Approximately 5.87% of genuine MNIST test inputs were not accepted.
- Phone photographs and unusual handwriting may differ significantly from the training distribution.
- Softmax confidence is not a guarantee of prediction correctness.
- Mixed-stream selective risk depends on the 50/50 in-distribution and OOD evaluation mixture.

SENTRY is an experimental selective prediction system, not a guarantee that all unfamiliar inputs will be detected.

## Project Structure

```text
PROJECT-SENTRY/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── uncertainty.py
│   ├── ood_detection.py
│   ├── decision_engine.py
│   └── utils.py
├── tests/
├── notebooks/
├── models/
├── results/
└── docs/
```

## Future Improvements

- Evaluation on more challenging OOD datasets such as EMNIST and KMNIST.
- Temperature scaling for improved calibration.
- Deep ensembles and Monte Carlo Dropout.
- Feature-space OOD detection using Mahalanobis distance or kNN.
- Data augmentation for improved robustness.

## Author

Developed as an independent Machine Learning project.

**PROJECT SENTRY – Because a reliable AI system should know when not to predict.**

## 🔍 How SENTRY Works

SENTRY is an intelligent machine learning system designed to recognize when a prediction should not be trusted.

Unlike traditional classifiers that always produce a prediction, SENTRY evaluates the reliability of its predictions before making a decision.

### Decision Pipeline

1. **Input:** The user provides an image of a handwritten digit.
2. **Classification:** A CNN model predicts the digit.
3. **Uncertainty Estimation:** SENTRY evaluates prediction confidence and entropy.
4. **Out-of-Distribution Detection:** Energy-based detection checks whether the input resembles the training data.
5. **Final Decision:** SENTRY assigns one of three outcomes:

| Decision | Meaning |
|---|---|
| ACCEPT | The prediction is reliable. |
| UNCERTAIN | The prediction needs caution. |
| REJECT | The input is unfamiliar or unreliable. |

### Why SENTRY?

Traditional machine learning models can make confident predictions even when they encounter unfamiliar inputs.

SENTRY addresses this limitation by introducing a decision layer that evaluates whether a prediction should be trusted.

**Core Idea:** A good AI system should know not only how to predict, but also when not to predict.
