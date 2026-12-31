# Methodology
## Data and leakage control
MNIST: 50,000 train, 10,000 validation (seeded split of the training file), 10,000 test.
The checkpoint is chosen by validation loss. Thresholds use validation logits only.
Fashion-MNIST (10,000 test images) is used only for final evaluation. Normalisation
constants are fixed MNIST statistics.

## Confidence (MSP)
`p = softmax(logits)`, confidence = `max p`. Softmax forces the classes to sum to 1, so even a
meaningless input gets a "winner", often with a high value. Networks can be miscalibrated:
among predictions scored 0.99, the fraction correct need not be 99%. The expected calibration
error on MNIST test is reported (about 0.002), but that says nothing about OOD inputs.

## Uncertainty (entropy)
`H = -sum p_i log p_i`, divided by log 10. Confidence looks only at the top class; entropy
looks at the whole distribution. `log_softmax` is used to avoid `log(0)`. With one softmax
model the two are strongly correlated, and neither separates model ignorance from data
ambiguity.

## OOD detection
* **MSP:** score `1 - max p`. Unfamiliar inputs often have a flatter distribution.
* **Energy:** `E = -T logsumexp(logits / T)`. It keeps the logit magnitude that softmax
  discards; familiar inputs tend to produce larger logits, hence lower energy.
  (Liu et al., 2020, "Energy-based Out-of-distribution Detection".)

## Decision rule
1. Energy above the 95th percentile of validation energy, or non-finite: REJECT.
2. Else confidence below the 5th percentile, or entropy above the 95th: UNCERTAIN.
3. Else ACCEPT.

The quantiles are policy choices set in `src/config.py`, not optimal values. Raising the
energy quantile accepts more digits and also more unfamiliar inputs.
