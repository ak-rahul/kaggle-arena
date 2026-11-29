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
- Woman-child-group rule, after Chris Deotte's Titanic notebook: start from "women live, men
  die"; a boy (title Master) lives if every woman and boy in his family group survived in
  training, a woman dies if every woman and boy in her group died. Groups are keyed by
  surname, class, ticket without its last digit, fare and port. Scored on the same CV folds,
  with group outcomes taken from the training folds only.

## Results

| Model | Base features | + Group features |
|-------|---------------|------------------|
| Logistic regression | 0.825 | 0.834 |
| Random forest | 0.830 | 0.836 |
| Gradient boosting | 0.828 | 0.844 |
| Soft vote (all 3) | 0.831 | 0.844 |

Std across folds is about 0.025, so gaps under that are noise. Group features helped every model.

| Model | CV accuracy | Public LB |
|-------|-------------|-----------|
| Gender rule only | 0.787 | — |
| Gradient boosting + group features | 0.845 | 0.77990 |
| **Woman-child-group rule** | 0.842 | **0.79904** |

The CV gap between gradient boosting and the rule (0.003) is smaller than one standard error
(0.005), so it is a tie, and the notebook picks the simpler rule on a tie. The leaderboard
agreed: gradient boosting lost 0.065 from CV to LB, the rule held up better, because it has
almost nothing to overfit on 891 rows. Public rank #1,185 of about 11,000 teams; scores
above about 0.85 come from people uploading the real passenger list.

## Run

Download data into `data/`:

    kaggle competitions download -c titanic -p data

Then run `titanic.ipynb` (locally or as a Kaggle notebook). It writes `submission_ml.csv`
(best ML model) and `submission.csv` (the model with the best CV, ties going to the rule).
