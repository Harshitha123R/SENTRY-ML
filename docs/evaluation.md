# Evaluation
Run `python -m src.evaluate`. Results go to `results/` (`metrics.json`, `comparison.csv`, plots).

| Metric | Definition here |
|---|---|
| Accuracy, precision, recall, F1 | macro-averaged, on accepted MNIST test images |
| Coverage | fraction of inputs with outcome ACCEPT |
| Selective risk | errors among accepted; an accepted OOD input is always an error |
| AUROC, AUPR | OOD is the positive class |
| FPR@95TPR | OOD fraction passed when 95% of ID passes (ID positive) |
| ECE | 15-bin gap between confidence and accuracy, MNIST test |

A is the plain CNN (accepts everything). B is SENTRY. A confidence-only row is included to show
what the energy gate adds. Selective metrics are computed on different subsets, so always
read accuracy together with coverage. The threshold percentiles target validation data, so
test-set rates will be close to, not exactly, those targets.
