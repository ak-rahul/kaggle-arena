# Titanic - Machine Learning from Disaster

Competition: https://www.kaggle.com/competitions/titanic
Metric: accuracy

## Approach

- Features: title from name, family size, travelling alone, cabin known, deck, log fare.
- Group features: ticket group size, fare per person, and survival rate of others on the
  same ticket or with the same surname. The survival rate is computed inside each CV fold,
  leaving the passenger out, so it doesn't leak labels.
- Missing age filled with the median for each title.
- Compared logistic regression, random forest, gradient boosting and a soft-voting ensemble
  with 5-fold x 5-repeat stratified CV.

## Results

| Model | Base features | + Group features |
|-------|---------------|------------------|
| Logistic regression | 0.825 | 0.834 |
| Random forest | 0.830 | 0.836 |
| Gradient boosting | 0.828 | 0.844 |
| Soft vote (all 3) | 0.831 | 0.844 |

Std across folds is about 0.025, so gaps under that are noise. Group features helped every model.

Submitted: gradient boosting + group features. Public LB: 0.77990

## Run

Download data into `data/`:

    kaggle competitions download -c titanic -p data

Then run `titanic.ipynb`. It writes `submission.csv`.
