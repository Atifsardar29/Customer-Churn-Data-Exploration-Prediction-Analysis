# Model Evaluation Report

## Model
Logistic Regression with:
- numeric standardization,
- one-hot encoding for categorical variables,
- balanced class weights,
- stratified 75/25 train-test split,
- random state = 42.

## Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.732 |
| Precision | 0.505 |
| Recall | 0.783 |
| F1 Score | 0.614 |
| ROC-AUC | 0.813 |

Training rows: 3,000  
Test rows: 1,000

## Classification Report

```text
              precision    recall  f1-score   support

    No Churn       0.90      0.71      0.79       728
       Churn       0.50      0.78      0.61       272

    accuracy                           0.73      1000
   macro avg       0.70      0.75      0.70      1000
weighted avg       0.79      0.73      0.75      1000

```

## Interpretation
The model is intended as a clear baseline classifier. ROC-AUC measures ranking quality across thresholds, while recall indicates how many actual churners were identified. Because customer retention work often values identifying at-risk customers, balanced class weights were used to reduce bias toward the majority class.

See:
- `visualizations/07_confusion_matrix.png`
- `visualizations/08_roc_curve.png`
- `visualizations/09_model_feature_importance.png`
