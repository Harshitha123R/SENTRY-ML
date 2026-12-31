# PROJECT SENTRY
**An Intelligent ML System That Knows When Not to Predict.**

A CNN digit classifier with a decision layer that answers **ACCEPT**, **UNCERTAIN** or **REJECT**,
and says why.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train        # downloads data, saves models/sentry_cnn.pt
python -m src.evaluate     # fits thresholds, writes results/
streamlit run app.py
pytest -q
```
The zip release already contains a trained checkpoint and thresholds, so `streamlit run app.py`
works straight away. A fresh git clone does not (they are git-ignored): train and evaluate first.

## Results (seed 42, 8 epochs, CPU)
| | Ordinary CNN | Confidence threshold only | SENTRY |
|---|---|---|---|
| Accuracy on accepted MNIST | 99.16% | 99.93% | 99.95% |
| Macro F1 on accepted MNIST | 0.9915 | 0.9993 | 0.9995 |
| MNIST coverage | 100% | 95.50% | 94.13% |
| Fashion-MNIST wrongly accepted | 100% | 5.63% | 0.68% |
| Selective risk, mixed stream | 50.42% | 5.64% | 0.77% |

| OOD score | AUROC | AUPR | FPR@95TPR |
|---|---|---|---|
| MSP | 0.9865 | 0.9827 | 4.34% |
| Energy | 0.9960 | 0.9954 | 0.58% |

Your numbers may differ slightly with other hardware or library versions.

## Known limitations (read this)
* Fashion-MNIST is an **initial** OOD benchmark. It differs from MNIST in obvious ways (filled
  shapes, textures), so these results do not show that SENTRY detects every unfamiliar input.
* In a manual probe, a **solid black square on white was ACCEPTED as "0"**. Blank, random-noise
  and "X" images were rejected.
* About 5.9% of genuine MNIST test digits are not accepted. That is the price of caution.
* Phone photos and unusual handwriting differ from MNIST and may be rejected.
* Softmax confidence is not a guaranteed probability of correctness.
* The mixed-stream risk depends on the 50/50 ID to OOD mix used here.

## Layout
`src/` pipeline, `app.py` UI, `tests/`, `notebooks/` Colab walkthrough, `docs/` design and method.

## Next steps
Harder OOD sets (EMNIST letters, KMNIST, noise, shapes), temperature scaling, deep ensembles or
MC dropout, a Mahalanobis or kNN feature-space detector, and data augmentation.
