# Playground Series S6E11 - Predicting Credit Card Fraud

Competition: https://www.kaggle.com/competitions/playground-series-s6e11
Task: predict `is_fraud` (binary) for each transaction. Metric: ROC AUC. Deadline 2026-11-30.

## Data

- 699,960 training rows, 299,984 test rows, 24 features (13 numeric, 5 categorical, 6 boolean).
  Fraud rate 1.67%. No missing values.
- The data is synthetic, generated from the 20,000-row
  [Credit Card Fraud Detection 2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)
  dataset ("original" below).

## What the EDA showed

- Train and test come from the same distribution; there is no drift and no leak through `id` or
  row order.
- The original dataset has heavier tails (larger amounts, distances, balances) and a weaker fraud
  signal than the synthetic data. Adding its rows to training lowered CV slightly.
- The strongest signals are `cvv_retry_count`, `merchant_risk_score`, `velocity_score`,
  `auth_method` (no authentication: 6.4% fraud), and the six warning flags
  (`ip_country_mismatch` alone: 16.5% fraud).
- The generator left signal in exact values and in the integer and decimal parts of numbers.
  Target-encoding them, inside each fold, is the biggest single gain.
- The signal is mostly additive: shallow trees (depth 2, 4 leaves) beat deep ones.

## Approach

1. **Fixed folds.** `StratifiedKFold(5, shuffle=True, random_state=42)` for every model, the
   same split the community's public out-of-fold libraries use, so all predictions can be
   stacked without leakage.
2. **Single models** on Kaggle compute:
   - XGBoost and LightGBM on raw features plus in-fold target encodings of exact values,
     integer/decimal parts, digits and categorical pairs. Training rows get inner-fold
     encodings, so no row sees its own label.
   - Smoothed per-value fraud rates from the original dataset as extra features.
   - A sparse logistic regression on one-hot values plus splines.
3. **Stack.** Every member is converted to rank-logits and combined with an L2 logistic
   regression. The stack's score is nested: weights are fitted on four folds and scored on the
   fifth, so the reported number is out-of-sample.
4. **Public members.** 223 out-of-fold models shared publicly on Kaggle, all verified to use the
   same folds. Members that are themselves stacks, distillations or pseudo-label models were
   dropped, since their out-of-fold values can carry information from other folds.

Leaderboard-tuned blends of public submission files were deliberately not used: they raise the
public score by fitting its noise and tend to drop on the private leaderboard.

## Results (out-of-fold ROC AUC)

| Model | OOF AUC |
|-------|---------|
| XGBoost, raw features | 0.94657 |
| CatBoost, raw features | 0.94487 |
| GLM, one-hot + splines | 0.94765 |
| XGBoost + target encoding | 0.94903 |
| XGBoost + target encoding + original rates | 0.94912 |
| XGBoost + target encoding + counts + domain features | 0.94925 |
| LightGBM 4 leaves + digit encoding | 0.94959 |
| LightGBM 4 leaves + target encoding | 0.94971 |
| XGBoost depth 2 + target encoding | **0.94994** |
| **Stack, own 10 models** | **0.95018** |
| **Stack, own + 223 public members** | **0.95234** |

Fold scores of the full stack: 0.9513, 0.9526, 0.9573, 0.9527, 0.9479.
In the full stack, the two public GPT-2 "target-first" language models carry the most weight,
because their errors differ most from the tree models'.

| Submission | OOF AUC | Public LB | Private LB |
|------------|---------|-----------|------------|
| **Full stack (`stack_v2`)** | 0.95234 | 0.95275 | **0.94953** |
| Own-model stack (`stack_own`) | 0.95018 | 0.95093 | 0.94781 |

**Private rank: 110 of 3,768** (public rank 990). The winner scored 0.95019, 0.00066 ahead.
The private score is 0.0028 below CV for the full stack and 0.0024 below for the own-model
stack, although the public score had matched CV to within 0.0008. Both kept their order.

After the stack was submitted, 30 more models from five public libraries were tried
(`stack_v3`, not submitted): nested OOF 0.95241, a gain of 0.00008 that missed the threshold
set in advance (0.0001), so `stack_v2` stayed. A wider regularisation range did not help.

## Reproduce

All computation runs on Kaggle kernels; the local machine only pushes scripts and fetches results.
From `src/`:

```
# one model: 5-fold OOF + test predictions, saved as kernel output
uv run python kaggle_run.py push gbdt.py --gpu -- xgb_te_d2 --model xgb --gpu --te --feats ote --depth 2 --lr 0.05
uv run python kaggle_run.py push gbdt.py -- lgb_te_l4 --model lgb --te --feats ote --leaves 4 --lr 0.05
uv run python kaggle_run.py push glm.py -- glm_spl --C 0.1

# watch kernels; fetches outputs into data/work/ when they finish
uv run python kaggle_run.py watch s6e11-xgb-te-d2 s6e11-lgb-te-l4

# stack own kernels with the public libraries (attached automatically)
uv run python kaggle_run.py push stack.py -- stack_v2 --own s6e11-xgb-te-d2,s6e11-lgb-te-l4,... --Cs 0.0003,0.001,0.003
```

| File | Purpose |
|------|---------|
| `src/common.py` | data loading, fixed folds, paths that work locally and on Kaggle |
| `src/features.py` | original-dataset rates, counts, domain features, in-fold target encoding |
| `src/gbdt.py` | LightGBM / XGBoost / CatBoost with 5-fold OOF |
| `src/glm.py` | sparse logistic regression on one-hot values + splines |
| `src/public.py` | loads and filters the public OOF libraries |
| `src/stack.py` | rank-logit logistic stack with nested CV |
| `src/kaggle_run.py` | push scripts as private Kaggle kernels, watch them, fetch outputs |

## Credits

Public out-of-fold libraries used in the stack (Kaggle datasets): dariushafshar (Golem library,
GPU members), goodpjw2008 (OOF bank), sametsssx, mathsonchain, masayakawamata (GPT-2
target-first LM), megayak (target-first LM), bizziberri, busyaprime, sadamtorres (TabPFN + GBDT).
The value/digit target-encoding idea comes from evgendvorkin's and goodpjw2008's public notebooks.

## License

[MIT](LICENSE.md) for the code in this folder. The competition data and the public out-of-fold
libraries are not included and keep their own licences.
