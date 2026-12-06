# Data-Driven Foresight

*From historical evidence to forward-looking intelligence.*

> **Can an institution understand its future before the numbers decline?**

This repository shows a lifecycle-intelligence approach: longitudinal data, feature engineering, statistical modelling, temporal validation, and prediction. The goal is to look past what has happened and estimate **what may happen next, early enough to inform a decision**.

**Historical evidence → patterns → prediction → validation → decision**

The model is one step in that chain.

**A prediction is useful only if it arrives early enough to support action.**

[Institutional Lifecycle Architecture · Decision Intelligence](https://xiaoyanpan.com/institutional-lifecycle-architecture.html)

<!-- Add one chart here: the forecast, or a walk-forward validation figure. -->

## The demonstration: will a student continue into Year 2?

The case study turns historical student pathways into estimated probabilities of continuing into Year 2.

| Planning question | Potential use |
|---|---|
| Which students may need support? | Identify groups for proactive advising before withdrawal |
| How many students may continue? | Estimate Year 2 seats, sections, and lab capacity |
| What revenue may continue? | Support revenue and budget projections |
| Which pathways show changing patterns? | Monitor retention across programs and qualifications |

The model is a forecast, not a certainty about any one student. Individual probabilities can be added up to estimate expected continuation for a program.

## Four decisions that shaped it

1. **Predict early enough to act.** Year 2 continuation is a point where advising and support can still change the outcome.
2. **Validate on the future, not a random mix.** Enrollment depends on time, so the model learns from earlier years and is tested on later ones: **past → train → later period → evaluate.** Walk-forward folds expand the training window through time.
3. **Look at the flagged students, not the average.** Averages dilute the signals that matter for intervention. The useful question is what drives risk among the students identified as moderate or high risk.
4. **Choose the model for the decision, not the leaderboard.** Four candidates are compared on performance, interpretability, and maintainability. The most complex model is not automatically the best.

## From probabilities to risk bands

| Estimated probability of continuation | Demonstration risk group |
|---|---|
| `P ≥ 0.70` | Low risk |
| `0.40 ≤ P < 0.70` | Moderate risk |
| `P < 0.40` | High risk |

These are grouping thresholds used in this demonstration, not universal definitions of student risk. The outputs are meant to support expected continuation, risk distribution, drivers among flagged students, and model performance over time. They inform human review and institutional judgement; they don't replace them.

<details>
<summary><b>Model comparison</b></summary>

| Model | Strength | Trade-off |
|---|---|---|
| Logistic Regression | Transparent coefficients; relatively easy to audit | Assumes additive linear effects unless extended |
| Random Forest | Captures nonlinear patterns and interactions | More difficult to explain and maintain |
| XGBoost | Strong performance on structured data | Requires careful tuning and monitoring |
| LightGBM | Efficient gradient-boosted modelling | Also requires monitoring and interpretation |

The modelling workflow also defines a temporal train, validation, and test split. The fold structure and evaluation outputs are in the repository.

</details>

<details>
<summary><b>Evaluation evidence</b></summary>

Model comparison and validation are made visible, so the forecast comes with evidence of how it was evaluated:

- `confusion_logistic_regression.png`
- `confusion_random_forest.png`
- `confusion_xgboost.png`
- `confusion_lightgbm.png`
- `walk_forward_validation_folds.csv`
- `logistic_regression_forecast.png` (where included)

</details>

<details>
<summary><b>Methodology guide and approach</b></summary>

**Approach:** understand the problem → understand the data → define the prediction unit → model historical patterns → validate against future periods → compare approaches → communicate what may happen next.

The detailed reasoning is in [`FORESIGHT_MODELING_GUIDE.md`](https://github.com/panxiaoyan225-sudo/Data-Driven-Foresight/blob/main/FORESIGHT_MODELING_GUIDE.md). It covers:

1. Problem definition
2. Data structure
3. Cohort definition
4. Prediction target
5. Modelling approaches
6. Temporal validation
7. Model evaluation
8. Forecast interpretation

</details>

> A model alone helps no one. The chain does: data, features, validation, decision, upkeep.<br>**The value is an earlier, better decision.**

## Beyond enrollment

The same reasoning applies to demand, capacity, retention, and other changing outcomes:

- What changes may be emerging in demand?
- Which risks appear before they show up in reported outcomes?
- Where might capacity become constrained?
- What should decision-makers watch next?

**The domain changes. The reasoning remains.**

## Data and privacy

No confidential or restricted institutional records are included in this public repository. It contains methodology documentation and selected analytical outputs that demonstrate the approach without exposing identifiable or protected data.
