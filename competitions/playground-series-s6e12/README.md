# Playground Series S6E12 - Predicting Employee Attrition

Competition: https://www.kaggle.com/competitions/playground-series-s6e12
Task: predict the probability of `attrition` (Yes/No). Metric: ROC AUC. Deadline 2026-12-31.

Status: finished. **Private 0.83881, rank 493 of 3,524** (read 2027-01-01).

## Result

| Submission | Role | CV | Public | Private |
|---|---|---|---|---|
| stack_ext_llr | best model by CV | 0.837875 | 0.83884 | **0.83881** |
| stack_trust | hedge: only members with verified folds | 0.837854 | 0.83880 | 0.83878 |

Both are an L2 logistic stack on the logits of single models: 441 members (16 ours, the rest public and credited below), and 245 of them for the hedge.
The private scores lie within 0.00003 of the public ones, in the same order as in CV. The stack was 976th of 3,525 on the public board and gained 483 places on
the private one. The public leaders, up to 0.84810, fitted the hidden labels of the public rows; see the audit of 2026-12-30.

The rank is the Kaggle CLI's `userRank`, which for S6E11 equals the known final rank.

## Rules that matter here

- 5 submissions per day, 2 final submissions, teams of up to 3.
- External data and pretrained models are allowed if public and free to all participants.
- No private sharing of code or data outside the team, so this folder stayed local until the deadline.
- Submission code is licensed as open source, here under MIT.
- No hand labelling of test rows.
- Competition data is CC BY 4.0.

## Data

- 699,689 training rows, 299,867 test rows, 27 features (20 numeric, 1 flag, 6 categorical).
  Attrition rate 17.8%.
- Synthetic, generated from the 5,000-row
  [Employee Attrition & HR Analytics 2026](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026)
  dataset ("original" below).

## Plan

1. `eda.py`: check the data ourselves before relying on what public notebooks report.
2. Single models on the fixed folds, `StratifiedKFold(5, shuffle=True, random_state=42)`, the
   split public out-of-fold libraries use. Rounds are fixed in advance, so no model sees the fold
   it is scored on.
3. Trees started from a cross-fitted GLM, a neural network, then a stack with nested validation.
4. Public out-of-fold members only after their folds and contents are checked; stacks,
   distillations and pseudo-label models are excluded. No blends tuned on the public leaderboard.

A change is kept only if its gain, paired by fold, is positive on at least 4 of 5 folds and
exceeds a threshold set before the run.

## Results (out-of-fold AUC, fixed 5 folds)

| run | model | OOF AUC | fold AUCs |
|---|---|---|---|
| glm_hot | sparse GLM, one-hot value keys + splines | 0.83471 | .83471 .83508 .83360 .83562 .83453 |
| glm_pairs | glm_hot + one-hot of 10 pair cells | 0.83489 | .83482 .83530 .83390 .83578 .83468 |
| glm_lgb_l3 | 3-leaf LightGBM from cross-fitted glm_hot logit, rules | 0.83491 | .83487 .83528 .83387 .83585 .83469 |
| glm_lgb_te_l3 | glm_lgb_l3 + value TE | 0.83536 | .83543 .83577 .83417 .83624 .83523 |
| lgb_raw | LightGBM 31 leaves, raw columns | 0.83591 | .83579 .83634 .83508 .83664 .83573 |
| xgb_te_d3 | XGBoost depth 3, value TE + rules | 0.83628 | .83646 .83653 .83523 .83716 .83613 |
| lgb_te_l3 | LightGBM 3 leaves, value TE + rules | 0.83651 | .83661 .83686 .83555 .83730 .83629 |
| glmte_pairs_xgb_d3 | XGBoost depth 3 on the start of glmte_pairs_lgb_l4, 4000 rounds (peaks at 1600: 0.83676) | 0.83652 | .83669 .83676 .83557 .83733 .83632 |
| glmte_pairs_cat_d4 | CatBoost depth 4 on the GLM start, lr 0.05, 3000 rounds (peaks at 1200-1800) | 0.83657 | .83686 .83683 .83561 .83725 .83631 |
| glmte_lgb_l4 | 4-leaf LightGBM from a GLM on the in-fold TE columns, value TE + rules | 0.83666 | .83669 .83695 .83574 .83754 .83643 |
| glmte_pairs_lgb_l15 | 15-leaf LightGBM on the GLM start, lr 0.02, 3000 rounds | 0.83671 | .83676 .83699 .83583 .83743 .83654 |
| glmte_pairs_lgb_l4 | glmte_lgb_l4, GLM also gets TE of the 10 pair cells | 0.83676 | .83683 .83706 .83586 .83752 .83653 |
| glmte_pairs_xgb_d3_r1600 | glmte_pairs_xgb_d3 with 1600 rounds (chosen from that run) | 0.83676 | .83680 .83699 .83590 .83756 .83658 |
| glmte_pairs_orig_lgb_l4 | glmte_pairs_lgb_l4 + original-dataset rates and kNN rates | 0.83677 | .83678 .83706 .83594 .83756 .83655 |
| realmlp | RealMLP (pytabkit, Demidov's recipe), 3 fixed epochs, seed 42, GPU | 0.83678 | .83683 .83705 .83594 .83755 .83658 |
| realmlp_5seed | RealMLP seeds 42-46, mean logit (43-46 run on CPU, same scores as GPU) | 0.83682 | |
| stack_v1 | rank-logit LR (C=0.01), nested CV: glmte_pairs_lgb_l4, lgb_te_l3, xgb_te_d3, glm_pairs, lgb_raw | 0.83697 (mean fold) | .83697 .83732 .83604 .83777 .83674 |
| stack_v3 | stack_v1 members + realmlp, nested CV | 0.83711 (mean fold) | .83714 .83743 .83619 .83790 .83689 |
| stack_v4 | stack_v1 members + RealMLP 5-seed mean (seeds 42-46) | 0.83711 (mean fold) | .83715 .83743 .83620 .83790 .83689 |

The final stacks are in the next section. Rule for keeping a change: pooled gain of at least 0.0002 over the current best and positive on at
least 4 of 5 folds, set before each run.

- Pair cells in the GLM: +0.00018 over glm_hot, 5/5 folds. Below the threshold; kept as an option
  (`--pairs`, `--glm-pairs`), not adopted.
- Trees started from the one-hot GLM (`--glm-init`, margin cross-fitted on inner folds): rejected,
  -0.00115 against lgb_te_l3. The trees add little to that GLM's margin.
- Trees started from a small GLM on the in-fold TE columns (`--glm-te`): +0.00015 over lgb_te_l3,
  5/5 folds, below the threshold. With TE of the pair cells in the GLM only (`--glm-pairs`):
  +0.00025, 5/5 folds. **Kept: glmte_pairs_lgb_l4 is the best single tree model.**
- stack_v1 (`stack.py`, weights learned on 4 folds and scored on the 5th): +0.00021 mean fold gain
  over glmte_pairs_lgb_l4, 5/5 folds. **Kept: the base for the later stacks.** Ranks are taken within OOF and within
  test, a per-set statistic over the test rows. The raw LightGBM and the GLM get large weights:
  diversity matters more than single-model score.
- XGBoost on the GLM start overfits past 1600 rounds; at 1600 (chosen by CV) it ties the LightGBM.
  CatBoost depth 4 on the same start was added for diversity.
- Features from the labelled original dataset (`--orig`): its per-value attrition rate of
  every column and the attrition rate among each row's 10/50/200 nearest original rows. To be kept at
  +0.0002 over glmte_pairs_lgb_l4 on at least 4 of 5 folds. Idea from Sofiya Maslennikova's
  Parzen-kNN notebook (original-only density features reach AUC 0.824).
  Result: rejected, +0.00001 (folds -5, 0, +8, +4, +2 in 1e-5). The kNN rates alone reach AUC
  0.815 at k=200, but 700k synthetic rows already carry that signal.
- stack_v2 (nine members: stack_v1 + glmte_pairs_xgb_d3_r1600, glmte_lgb_l4, glm_hot,
  glmte_pairs_orig_lgb_l4): mean fold 0.83701, +0.00004 over stack_v1 on 5/5 folds. Below the
  threshold; more tree members have stopped paying.
- RealMLP, one seed, epochs fixed at 3 with pytabkit's `stop_epoch` (its first run failed: no
  `use_best_epoch` argument in pytabkit 1.8).
  Result: alone 0.83678. stack_v3 (stack_v1 + realmlp) gains +0.00014 over stack_v1 on 5/5 folds
  (+17, +11, +15, +13, +15 in 1e-5), RealMLP taking the largest weight. Consistent but below the
  0.0002 threshold, so not adopted on its own.
- Five RealMLP seeds (0.83682 as a mean) add no more to the stack than one: stack_v4 +0.00015 over
  stack_v1 on 5/5 folds, still below the threshold.
- Our first generative field-token transformer (PyTorch, GPU) was never run (GPU quota) and was removed;
  a later JAX rewrite for TPU is covered under "What is left" below.

## Stack of public and own members (2026-12-12)

`bank.py` collects 435 single-model predictions (10 ours, the rest public) that use the shared
5-fold split or the 10-fold split with the same seed, which nests inside it. Stacks, blends and
copies (r > 0.9999) are left out. `llr.py` adds six CPU members of ours, trained on samet's
per-token log-likelihood ratios with our target encodings. `stack_bank.py` fits an L2 logistic
regression on the standardised logits; its weights are learned on four folds and scored on the fifth.

| run | members | mean fold AUC | against the bank (1e-5) |
|---|---|---|---|
| bank, signed, C=0.005 | 435 | 0.837855 | |
| bank, weights >= 0 (C=0.01) | 435 | 0.837686 | -16 against signed C=0.01, 0/5 folds |
| bank without 10-fold members (C=0.01) | 391 | 0.837673 | -17 against all at C=0.01, 0/5 |
| bank without our ten members (C=0.01) | 425 | 0.837848 | no change |
| bank + 39 per-token columns | 474 | 0.837822 | -3.3, 0/5 |
| **bank + llr members (stack_ext_llr)** | 441 | **0.837875** | +2.0, 5/5 |
| same, shrunk towards the weights >= 0 solution | 441 | 0.837877 | +2.2, 5/5 |

- Best single models: llr_te_lr 0.837227 (logistic regression on the ratios and our target encodings)
  and llr_lgb_l4 0.837224. The best public single is samet's fieldllr_lr, 0.837211.
- The bank beats stack_v1 (0.83697) by 0.0009, far over the 0.0002 rule. The llr members add only
  0.00002. That is under the rule; they are kept because the gain holds on 5/5 folds and costs nothing.
  The last row of the table is not used: its extra 0.000002 is noise and it is more complex.
- These scores carry some optimism: C and the variant were picked on the same folds, and some public
  members chose their rounds on the fold they are scored on (at most about 0.00004 per model).
- Clean test of the stacker (`nested.py`, 22 cheap members retrained inside each of the
  five outer folds): signed weights beat weights >= 0 by 0.00002 on 5/5 folds, so they are not overfitting.
- Re-solving the weights for the test members' own covariance (`fixed` in `stack_bank.py`) gained at
  most 0.000007 at C=0.01 on the clean test (5/5 folds, small ridge) and is unstable on 435 members without a large ridge. Not used.
- Statistics over test rows: `bank.py` compares each member's test and out-of-fold covariance to spot
  mismatched files (none was dropped for it). Predictions of stack_ext_llr use no test-batch statistic.
- Public notebooks near 0.8390 on the public leaderboard add chains of small nudges picked by that
  leaderboard. We do not use them.

### What is left (`probe.py`, 2026-12-13)

- Noise: on random draws the size of the public part (60k rows) the AUC difference between stack_ext_llr
  and a strong single member has a standard deviation of about 0.0002; on the private part (240k rows),
  about 0.0001. Public gaps of a few 1e-4 between close stacks are luck.
- Residual signal: ten corrections fitted on top of the stack's OOF logit, each learned and scored inside
  one block of the 10-fold split (whole-number cells, decimal digits, career-rule gaps, pair and triple
  cells, the 39 token ratios, small LightGBMs). All lose, by 0.0001 to 0.0006, on 9-10 of 10 blocks.
  The control (the same corrections on top of `lgb_raw`) still finds +0.00012 to +0.00014 from the token
  ratios, so the probe can detect a gain; the stack has none left.
- Generative transformers: the mean of k public 5-fold GenTF members rises from 0.83671 (k=1) to 0.83714
  (k=12) and is flat after that. The bank already holds about 20 of them, so more seeds of the same family,
  ours included, would add nothing measurable.
- Our JAX rewrite of the GenTF (`gentf.py`, TPU) passed a small CPU smoke test; its 8-fold TPU pilot was
  cancelled before it ran and is not pursued, for the reason above.
- The Super-Bank added 21 members on 2026-12-14; its own nested stack moved from 0.837720 to 0.837724.
  Two bank refreshes followed, below.

Public leaderboard on 2026-12-15: top 0.83958, about 20 teams between 0.83907 and 0.83930, ours 0.83884.
Probe-sized noise (0.0002 public) covers most of that gap, so nothing here is changed to chase it.

### Trust check (`stack_bank.py --mode trust`, rule set 2026-12-15 before the run)

Out-of-fold scores cannot reveal a public member whose OOF file is optimistic (for example target encoding
fitted on all rows): the stacker trusts it, and the private score pays. Of the 435 bank members, 112 have
folds "assumed" by the Super-Bank (no folds file), 39 have a fold mismatch, and 46 come from datasets outside
it (41 of them sadamtorres, licence not stated). The signed stack's weights sum to 1.65 in total but 19.3 in
absolute value, so it leans on differences between members.

Test: the same stack (signed, C=0.005, + llr members) on trusted members only: ours, samet's, and Super-Bank
members with folds checked as exact, declared 10-fold or partition. Also weights >= 0 on both sets.
Rule: if the trusted stack is within 0.00003 of stack_ext_llr (mean fold, paired), it replaces the weights >= 0
stack as the second final, since it costs nothing measurable and drops unverified and unlicensed files. If it
loses more, the unverified members carry signal we cannot tell from leakage, and the choice is reported.

Result (kernel `s6e12-stack-trust`; the baseline reproduces 0.837875):

| stack | members | mean fold AUC | against stack_ext_llr (1e-5) |
|---|---|---|---|
| all + llr (stack_ext_llr) | 441 | 0.837875 | |
| trusted + llr | 245 | 0.837854 | -2.1 (se 0.7), 0/5 folds |
| all + llr, weights >= 0 | 441 | 0.837686 | -18.8 (se 2.9), 0/5 |
| trusted + llr, weights >= 0 | 245 | 0.837684 | -19.0 (se 2.4), 0/5 |

The 196 unverified members add only 0.00002 together, so even if some of them were optimistic, they cannot
have inflated the stack's score by more than that. The trusted stack is within the rule and becomes the
second final.

### Stacker bake-off (`stack_bank.py --mode bakeoff`, rule set 2026-12-15 before the run)

Two stackers top teams use, against ours (signed L2 logistic, C=0.005), on the same 441 members and the same
folds; each is fitted on four folds and scored on the fifth.
- Hill climbing (Caruana ensemble selection with replacement): greedy steps adding the member that most raises
  AUC on a fixed 150k-row sample of the training folds, at most 80 steps, stopping when no step helps.
- LightGBM on the 441 standardised member logits: 7 leaves, learning rate 0.03, at least 2,000 rows per leaf,
  30% of members per tree, L2 10. Rounds stop on one of the four training folds (200 rounds patience), never
  on the scored fold.

Rule: a stacker replaces stack_ext_llr only with a mean fold gain of at least 0.00002, positive on at least
4 of 5 folds.

Result (kernel `s6e12-stack-bakeoff`; the baseline reproduces 0.837875):

| stacker | mean fold AUC | against the logistic stack (1e-5) |
|---|---|---|
| signed L2 logistic, C=0.005 (stack_ext_llr) | 0.837875 | |
| hill climbing, 13-44 steps, 14-25 members | 0.837610 | -26.5 (se 3.5), 0/5 folds |
| LightGBM stacker, 125-621 rounds | 0.837458 | -41.7 (se 3.5), 0/5 |

Both rejected. Hill climbing scored 0.8385-0.8395 on the sample it chose members on but 0.8366-0.8384 on
the held-out fold: greedy selection fits its own sample. It also uses only positive weights, which already
cost 0.00019. The logistic stack stays.

### Bank refresh (bank_v2, rule set 2026-12-15 before the run)

`bank.py` rerun with the same sources and filters (kernel `s6e12-bank-v2`); the Super-Bank now holds 21 more
members. Then `stack_bank.py --mode trust` on bank_v2, unchanged settings (signed, C=0.005, + llr), scored
paired against stack_ext_llr's own out-of-fold predictions.
Rule: the bank_v2 stack (all, and trusted) replaces its bank_v1 counterpart as a final only with a mean
fold gain of at least 0.00002, positive on at least 4 of 5 folds. Otherwise the finals stay as they are.

Result (kernels `s6e12-bank-v2`, `s6e12-stack-trust-v2`): bank_v2 keeps 448 members (435 before).

| stack on bank_v2 | members | mean fold AUC | against stack_ext_llr (1e-5) |
|---|---|---|---|
| all + llr | 454 | 0.837866 | -0.9 (se 0.4), 1/5 folds |
| trusted + llr | 251 | 0.837855 | -2.0 (se 0.6), 0/5; +0.1 against trusted on bank_v1 |
| all + llr, weights >= 0 | 454 | 0.837686 | -18.8 |

No gain: the 13 new members add nothing the bank did not already hold. The finals stay as they are. Another
refresh is only worth it if a new model family appears in public files before the deadline.

### New public notebooks (checked 2026-12-21)

- Most new notebooks are rank blends of public submissions tuned on the public leaderboard ("0.83947 rank blend
  verified", "public lab"). Not used.
- next2060, *Adding Public OOFs: Which Gains Are Real?*: tests each public bank against shuffled-row copies and
  other split seeds, and warns about OOF and test files from different models (his S6E11 private loss). Our
  checks cover the same ground: the bank's gain over our own stack (+0.0009) is far above the price of useless
  columns he measures (about -0.0001 for 79), the pair check drops mismatched files, and the trust check bounds
  the unverified members at 0.00002. Nothing to change.
- TabPFN-4 (liamob96, single model 0.8365, needs the Prior Labs API) and an additive-signal EDA (shubham1111):
  weaker than members the bank already holds.

### Audit of 2026-12-30 and last bank refresh (bank_v3, rule set before the run)

The top of the public leaderboard rose from 0.8396 to 0.8481 between 12-21 and 12-30, and about 20 public notebooks score 0.844-0.846.
These are not better models. They use the scores of hundreds of public files to work out the hidden labels of the public 20% and re-sort
the test rows (Omralinov Tamerlan's NARWHAL, which says so itself). vedant26s replayed it on training rows: public +0.0040, private -0.0026,
in 10 of 10 splits. It is a fit to the public labels, not a feature of the inputs, so it breaks our rules and is not used.
Honest stacks published since then score 0.83784 to 0.83796 in nested CV, level with ours (0.837875).
zhenruiweng gained 0.00026 in nested CV from more members on the same folds and nothing on the public leaderboard.

One new model family has appeared: language models that read a row as text. The refresh adds vedant26s's GPT-2 (0.83703), next2060's two GPT-2s
and two generative transformers (up to 0.83735), subodhdahal's 18 models and manmandeai's two larger generative transformers.
The first two and the last carry a fold column that `bank.py` compares with our split. subodhdahal's models with several seeds use other splits, so all
18 count as unverified.

`bank.py` (bank_v3), then `stack_bank.py --mode refresh` with unchanged settings (signed, C=0.005, + llr members).
Two published checks changed the rule before any result was seen:
- dhananjayk2609 and jinusun: members trained on other folds than the stack's (10-fold ones above all) raise a 5-fold stack's nested CV by
  0.00017 to 0.00020 and its public score by 0.00001 to 0.00002. Their out-of-fold files know part of the fold; their test files have no such
  advantage. Our bank holds such members, and leaving out the declared 10-fold ones cost 0.00017 of CV above, so 0.837875 is likely too high
  by about that much. The predictions are not worse for it, but CV cannot compare stacks with different shares of these members.
- jinusun: amanatar's bank and, less clearly, subodhdahal's carry label information. The Super-Bank took both in after our last refresh, so
  bank_v3 read 25 and 17 models from them. Both are left out of every stack. The banks behind our two submissions (bank_v1) hold neither.
  A first run (`s6e12-stack-refresh`) counted them as old members; it was dropped unread and is replaced by `s6e12-stack-refresh2`.
- "New verified members" are the seven text models above and three of dimitriostsiakoulias's, the only others added since whose folds the
  Super-Bank confirms. giraffe's five have assumed folds only.

Rule: a fold fingerprint of every member splits off those that never saw their fold. Inside that 5-fold set the new verified members must gain at least
0.00002 mean fold AUC on at least 4 of 5 folds, on the shared folds and on a second split (seed 7), and a copy of their contribution learned from test
rows only (no labels) must keep at least half of the gain. If so, the finals become (1) all old members + the new ones and (2) the 5-fold set + the
new ones, whose CV is not inflated. Otherwise the finals stay as they are.

`s6e12-stack-refresh2` (2026-12-30) could not apply this rule. The fingerprint kept only members at or below 0, which left 45 of 454 old members
and none of the new ones, so "5-fold" and "5-fold + new" were the same stack. The threshold is wrong: it also rejects 3 of our own 10
five-fold models and all seven text models whose fold column equals our split. A better model scores higher on it even with clean folds. What the run
did show: old + new 0.837938 against 0.837875 (+6.3, 5/5 folds; second split 0.837905 against 0.837828), but that set holds the 10-fold members.

Amended before the next run (`s6e12-stack-refresh3`), with no 5-fold result for the new members seen: the 5-fold set is our own models, the seven text models
and every shared Super-Bank member whose folds it checked as "exact" (assumed, mismatched and 10-fold members and the llr members are out). The gain, fold,
second-split and copy conditions stay as they were.

Result of `s6e12-stack-refresh3` (2026-12-30): **the rule fails on the copy condition, so the finals stay.**

| 5-fold set | members | mean fold AUC | gain (1e-5) | folds won | gain on second split |
|---|---|---|---|---|---|
| old members | 208 | 0.837701 | | | |
| + 10 new | 218 | 0.837788 | +8.7 | 5/5 | +8.9 (5/5) |
| + 7 text models only | 215 | 0.837784 | +8.3 | 5/5 | +8.5 (5/5) |

The gain conditions pass on both splits. The label-free copy keeps none of the gain (-0.1 of 8.6, leftover z = 11.4; text models only -0.2 of 8.2,
z = 11.5), where at least half was required. This does not prove a leak: jinusun, whose check it is, saw z = 9.1 for vedant26s's GPT-2 and notes that the
check cannot tell label information from real signal that a tree copy cannot imitate. The gain is therefore unconfirmed, not disproved.
The condition was set before the run and is not relaxed after it. No new file was built.

**Audit scope** (2026-12-30): 599 public notebooks found (593 listed, 6 more from 36 technique searches), all sources downloaded and scanned by a script
for claimed scores and technique keywords. About 40 that stood out were read, most of them only in their text cells. No technique is worth adopting beyond the text models above.

- monya1 claims the highest clean-looking CV (0.837947) from two bagged seeds of a 355M GPT-2; the models are not published.
- superduperspacezebra's giraffe v6 (neighbours in the generator's space, weights that depend on risk) gains 0.00001 on a strong stack, half our bar.
- simarbirsinghsandhu: 78 members from other splits raise nested CV by 0.0001 and lower the public score (0.83873 against 0.83879).
- zhenruiweng: nested-CV gains of 0.0001 to 0.00026 moved the public score three times by nothing.
- mathsonchain: a GPT-2 added to 31 clean members gains 0.00002 to 0.00003 CV and 0.00001 to 0.00002 public.
- fujunhao919: choosing the best of 32 blends by public score gains 0.00011 on the visible part and 0.00001 on the hidden part.
- dikshabarnwal123: six of seven popular ideas (original data, pseudo-labels, pair features and others) change nothing, one hurts.

### Final submissions (decided 2026-12-30)

1. stack_ext_llr, the best model by CV (0.837875).
2. Hedge: trusted + llr (0.837854), the same stack without the 196 members whose folds or licence are
   unverified. Chosen by the rule above, not by public score. The weights >= 0 stack is dropped as hedge:
   it costs 0.00019 on CV, about 1.7 private-split standard deviations.
   Submitted 2026-12-15 (`sub_stack_trust.csv`, kernel `s6e12-sub-stack-trust`): public 0.83880, 0.00004 under
   stack_ext_llr, in line with the 0.00002 CV gap and well inside public noise. The submission checks the file only.

Submitted 2026-12-12: `sub_stack_ext_llr.csv` from kernel `s6e12-sub-stack-ext-llr` (`submit.py`), mean fold AUC
0.837875, public LB 0.83884 (about 290 of 1,570 teams above it that day).

### Sources of public members

- Dariush Afshar, *S6E12 OOF Super-Bank* (CC BY 4.0), which credits each original author in its
  `members.csv`; the largest contributors are Sofiya Maslennikova, Georgy Mamarin, monya1, goodpjw2008,
  areebbb, qiuqiuh, Dimitrios Tsiakoulias, abulrob and megayak.
- samet, *S6E12 OOF Bank: Field-LLR GenTF, GLM-Boost, GAM*: members and the per-token ratios. The
  transformer behind them is jindata's, with goodpjw2008's tokenizer.
- sadamtorres (*s6e12-attrition-v2-artifacts*, licence not stated), lucifer19 (*Golden Signal S6E12
  members*, licence "other"), Mikhail Naumov (*Single XGB*), Omralinov Tamerlan (*NARWHAL*, HALNet).
- The signed logistic stack on logits and the test-versus-OOF pair check follow Davut Kursun's *Nested
  Stack of Public OOFs*.

## Ideas credited so far

Value-level and digit encoding, 3-digit income chunks, career-timeline rules, the 10 pair cells and trees started
from a GLM's logit come from public notebooks by goodpjw2008 (*Staircase GAM Boost*), megayak
(*Per-Value TE + GLM-Boosted Shallow Trees*) and monya1 (*Sparse Staircase GLM + Shallow GPU Stack*).
The GLM-on-TE start and the RealMLP recipe follow next2060 (*Own Only | GLMBoost+RealMLP*) and
Vladimir Demidov (*PS|S6|E12: RealMLP - PyTabKit*); aphoristicartist (*pair target encoding GLM vs
trees*) measured that pair cells help a GLM but not trees. The code here is our own, under the [MIT licence](LICENSE.md); public predictions and data keep their authors' licences.

## Run

All computation runs on Kaggle kernels. From `src/`:

```
uv run python kaggle_run.py push eda.py -- eda
uv run python kaggle_run.py push gbdt.py -- lgb_te_l3 --model lgb --te --rules --leaves 3 --lr 0.06 --rounds 4000
uv run python kaggle_run.py watch s6e12-eda s6e12-lgb-te-l3
uv run python kaggle_run.py push submit.py --after s6e12-stack-ext -- sub_stack_ext_llr --stack stack_ext_llr
```

| script | what it does |
|---|---|
| `common.py`, `features.py` | data, folds and out-of-fold helpers; feature builders |
| `eda.py`, `probe.py`, `compare.py` | data checks; what the stack misses; distance to public files |
| `glm.py`, `gbdt.py`, `mlp.py`, `gentf.py`, `llr.py` | single models |
| `bank.py` | collects public and own out-of-fold members and checks their folds |
| `stack.py`, `nested.py`, `stack_bank.py` | stacks with nested validation; `stack_bank.py` makes the final ones |
| `submit.py` | builds and checks a submission file, submits nothing |
| `kaggle_run.py` | pushes, watches and fetches Kaggle kernels |

The docstrings of the scripts hold their push commands and options.
