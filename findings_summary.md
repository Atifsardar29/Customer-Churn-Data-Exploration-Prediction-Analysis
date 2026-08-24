# Findings Summary

The cleaned dataset contains 4,000 unique customers. Overall churn is 27.3%.

## Main Findings

- **Contract type is a major churn signal.** Month-to-month customers churn at about 40.9%, compared with about 8.3% for two-year contracts.
- **Fiber optic customers show elevated churn**, with a churn rate of about 39.1% in this dataset.
- **Electronic check users are higher risk**, with churn around 31.9%.
- **Tenure is strongly related to retention.** Churned customers average 32.5 months of tenure, versus 38.2 months for retained customers.
- **Higher monthly charges, lack of technical support, and lack of online security** are associated with increased churn likelihood.
- The baseline logistic regression achieved **ROC-AUC 0.813** and **F1 score 0.614** on the held-out test data.

## Business Interpretation

A retention program should prioritize newer month-to-month customers, especially those using fiber optic internet, electronic checks, and customers without technical support or online security. Possible actions include contract-upgrade incentives, support outreach, service-quality checks, and targeted retention offers.

## Limitation

This is an educational, synthetic telecom-style dataset generated reproducibly for the assignment. The relationships are realistic by design, but the model should not be treated as evidence about a real company's customers.
