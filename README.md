## From Historical Evidence to Forward-Looking Intelligence

> ***Can an institution understand its future before the numbers decline?***

This repository demonstrates a lifecycle-intelligence approach that connects longitudinal data, feature engineering, statistical modelling, temporal validation, and predictive analysis.

The objective is to move beyond describing what has happened and examine **what may happen next, early enough to inform a decision**.

<a href="https://xiaoyanpan.com/institutional-lifecycle-architecture.html" target="_blank" rel="noopener noreferrer">
  Institutional Lifecycle Architecture · Decision Intelligence
</a>


## Why this matters

Predictive analytics is not simply the production of a forecast. A useful foresight process connects:

**Historical evidence → patterns → prediction → validation → decision**

The model is one component of that process. Reliable foresight also depends on understanding the decision problem, defining the population and prediction unit correctly, preparing the data without leakage, validating against later periods, and interpreting the results in context.

## The foresight approach

**Understand the problem → understand the data → define the prediction unit → model historical patterns → validate against future periods → compare approaches → communicate what may happen next.**

The same discipline can be applied to questions about enrolment, demand, capacity, retention, and other changing organizational outcomes.

## Demonstration Case: Year 2 enrollment continuation

The case study uses enrollment data to demonstrate how historical student pathways can be transformed into estimated probabilities of continuing into Year 2.

**The prediction is useful only if it arrives early enough to support action.**

| Planning question | Potential use |
|---|---|
| Which students may need support? | Identify groups for proactive advising before withdrawal |
| How many students may continue? | Estimate Year 2 seats, sections, and lab capacity |
| What revenue may continue? | Support revenue and budget projections |
| Which pathways show changing patterns? | Monitor retention across programs and qualifications |

The model is a forecast, not a certainty about an individual student. Individual estimated probabilities can also be aggregated to estimate expected program-level continuation.

### Why examine drivers among flagged students?

Averages across an entire population can dilute the signals that matter for intervention. The operational question is not only what is associated with outcomes overall, but what patterns appear among the students identified as moderate- or higher-risk.

## Modelling approach

Four candidate models are compared to examine the balance between predictive performance, interpretability, and maintainability.

| Model | Strength | Trade-off |
|---|---|---|
| Logistic Regression | Transparent coefficients; relatively easy to audit | Assumes additive linear effects unless extended |
| Random Forest | Captures nonlinear patterns and interactions | More difficult to explain and maintain |
| XGBoost | Strong performance on structured data | Requires careful tuning and monitoring |
| LightGBM | Efficient gradient-boosted modelling | Also requires monitoring and interpretation |

***The most complex model is not automatically the best choice. Model selection should reflect the prediction problem and the operational context.***

## Temporal validation

Enrollment is inherently time-dependent. The repository therefore uses historical forward validation rather than randomly mixing observations from different periods.

**Past → train → later period → evaluate**

The workflow includes walk-forward folds, with training windows expanding through time and later years used for evaluation. This provides a more realistic assessment of how a model may perform when applied to future cohorts.

The modelling workflow also defines a temporal train, validation, and test split. The detailed fold structure and evaluation outputs are included in the repository.

## From probabilities to operational views

The workflow produces individual estimated probabilities of Year 2 continuation and aggregates them to estimate expected continuing headcount.

The current demonstration groups students into risk bands:

| Estimated probability of continuation | Demonstration risk group |
|---|---|
| `P ≥ 0.70` | Low risk |
| `0.40 ≤ P < 0.70` | Moderate risk |
| `P < 0.40` | High risk |

These are operational grouping thresholds used in this demonstration, not universal definitions of student risk.

The analytical outputs are intended to support views such as expected continuation, risk distribution, drivers among flagged students, and model performance over time. They should inform—not replace—human review and institutional judgement.

## Evaluation evidence

The repository includes model-evaluation outputs, including confusion matrices and walk-forward validation material:

- `confusion_logistic_regression.png`
- `confusion_random_forest.png`
- `confusion_xgboost.png`
- `confusion_lightgbm.png`
- `walk_forward_validation_folds.csv`
- `logistic_regression_forecast.png` (where included in the working presentation/output set)

The purpose is to make model comparison and validation visible, rather than presenting a forecast without evidence of how it was evaluated.

## Methodology guide

The detailed reasoning is documented in [`FORESIGHT_MODELING_GUIDE.md`](https://github.com/panxiaoyan225-sudo/Data-Driven-Foresight/blob/main/FORESIGHT_MODELING_GUIDE.md).

It covers:

1. Problem definition
2. Data structure
3. Cohort definition
4. Prediction target
5. Modelling approaches
6. Temporal validation
7. Model evaluation
8. Forecast interpretation

## Broader application

Although the demonstration uses enrollment continuation, the underlying approach can support broader organizational questions:

- What changes may be emerging in demand?
- Which risks are appearing before they become visible in reported outcomes?
- Where might capacity become constrained?
- Which outcomes may shift over time?
- What should decision-makers monitor next?

**The domain changes. The reasoning remains.**

## Data and privacy

No confidential or restricted institutional records are included in this public repository. The repository contains methodology documentation and selected analytical outputs intended to demonstrate the approach without exposing identifiable or protected data.

---

**Data-Driven Foresight**  
*From historical evidence to what may happen next.*
