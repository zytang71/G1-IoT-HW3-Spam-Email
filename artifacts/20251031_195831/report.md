# Evaluation Report

## Summary Metrics

| Metric | Value |
| --- | ---: |
| accuracy | 0.9785 |
| precision | 0.9788 |
| recall | 0.9785 |
| f1 | 0.9786 |
| roc_auc | 0.9904 |
| latency_ms | 0.1688 |
| latency_ms_per_sample | 0.0002 |

## Confusion Matrix

| | Predicted Ham | Predicted Spam |
| --- | ---: | ---: |
| Actual Ham | 952 | 14 |
| Actual Spam | 10 | 139 |

## Classification Report

| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| ham | 0.9896 | 0.9855 | 0.9876 | 966.0 |
| spam | 0.9085 | 0.9329 | 0.9205 | 149.0 |
| macro avg | 0.9491 | 0.9592 | 0.9540 | 1115.0 |
| weighted avg | 0.9788 | 0.9785 | 0.9786 | 1115.0 |
