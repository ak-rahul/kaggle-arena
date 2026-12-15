# Enveda CASMI 2026 - Molecule ID From Mass Spectra

Competition: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
Metric: MRR@25 per molecule, matched on tautomer-canonical InChIKey14 (RDKit 2026.03.3)

Identify about 400 hidden molecules from about 1,500 timsTOF MS/MS spectra. For each molecule,
submit up to 25 ranked SMILES.

## Facts

- Deadlines (23:59 UTC): entry and team merger 2026-12-07, final submission 2026-12-14.
- Five submissions a day, two final selections, team size up to five.
- Code competition: notebook, 9 hours CPU or GPU, internet off, output `submission.csv`.
- External data and pretrained models are allowed when public and free.
- Competition data is CC BY-NC 4.0. Winners release code under MIT.
- The hidden test mixes three classes in unknown proportion: 1 has public spectra, 2 is in
  PubChem or COCONUT without spectra, 3 is in neither.
- The visible `test.parquet` is train rows and is replaced when a notebook is rerun.
- Data tab (re-read 2026-12-09): class 1 "may be found by similarity to the training spectra",
  and train aggregates the public libraries, so a class 1 answer has reference spectra in
  train.parquet, mostly from other instruments. enveda-180 is "synthetic drug-like ... a different
  region of chemical space from the test molecules", so panels built on it (tany) do not measure
  the test's chemistry. enveda-np-examples is "the closest library to the test set", but its
  compounds are "deliberately common". The suggested resources include FragHub, GNPS propagated
  annotations, MIST-CF, matchms and GeMS/DreaMS.
- RDKit is not in the Kaggle image. Attach `metric/rdkit-2026-3-3-wheel`.

## Approach

1. Neutral mass from precursor m/z and adduct (`src/common.py`).
2. Candidates within 10 ppm: train structures (`src/library.py`) and about 106 million PubChem
   structures (`src/tier.py`).
3. Evidence per candidate (`src/features.py`): spectral match to its own references, fingerprint
   vote from similar spectra, mass error, and PubChem/LOTUS documentation.
   With `--analogs`, generated candidates are added for molecules no database holds
   (`src/analogs.py`). Library spectra one or two biotransformations away from the query must
   match it under modified cosine. That edit is then applied to the library structure.
4. Weights compared on held-out molecules (`src/tune.py`).

`src/baseline.py` is the train-only version of steps 1 to 3 and is kept as the reference point.
All of it runs on private Kaggle kernels through `src/kaggle_run.py`.

## The public-stack rebuild (pub.py), from 2026-12-13

`src/pub.py` is a second entry point: the public late-stage stack (José Pedro Solano's V66AG and
the frozen 0.465 pipeline it pins, then jnliang's e160 / STRAT and sanpier / ozertuu's C2) rebuilt stage by stage in our own orchestration code, with
public engines, featurisers and models imported from their datasets as libraries (MIT, Apache-2.0,
CC0) and data/weights under their own licences. Stage order and constants follow the original;
each module's docstring names its source cell and lists deviations. RESEARCH.md has the log.

    uv run --no-project python src/kaggle_run.py push pub-smoke --after josepedrosolano/casmi26-v66ag --data <list in RESEARCH.md> -- pub.py --max-mols 5 --p5 --post mass,network,dualmass,extlib,p5,fr,aprior,uniq,npx,npf,e180x,analog,e160,strat,c2,neon17
    uv run --no-project python src/kaggle_run.py notebook sub-pubN --gpu --after josepedrosolano/casmi26-v66ag --data <...> -- pub.py --commit-smoke 12 --p5 --post <same>

## Validation

- `examples`: the 250 `enveda-np-examples` molecules, whole library hidden. `class1` keeps the
  molecule's spectra from other libraries; `class2` hides every spectrum of it and removes it
  from the train candidates, so only PubChem can supply it.
- `np`: natural products drawn from the other libraries, `class2` only, two draws (seeds 42
  and 7). Less famous molecules than `examples`, but other instruments.
- `class3` (with `--analogs`): as `class2`, and the answer is also removed from the PubChem
  tier (by InChIKey and by metric key), so only the analog channel (`src/analogs.py`) can
  produce it, as for a real class 3 molecule. Without `--analogs` class 3 scores 0 by
  construction.
- `baseline.py cv` leaves the answer in the train candidates for its `class2`, so that number is
  optimistic and not comparable with the PubChem one.
- The documentation prior favours well-known molecules. The `examples` molecules are
  deliberately common, so a gain from the prior there may not carry over to the hidden test.

## Results

MRR@25 +/- standard error. Every row is scored on molecules that did not fit the weights, in two
independent draws (A and B, see `src/tune.py`). Class 3 is not measured.

| Ranker | class1 examples (A / B) | class2 examples (A / B) | class2 np (A / B) |
|--------|-------------------------|-------------------------|-------------------|
| Documentation prior only | 0.823 / 0.766 | 0.812 / 0.819 | 0.411 / 0.412 |
| Linear | 0.871 / 0.788 | 0.855 / 0.832 | 0.448 / 0.445 |
| LightGBM | 0.871 / 0.809 | 0.864 / 0.844 | 0.546 / 0.493 |
| LightGBM + reference gate | 0.897 / 0.860 | 0.824 / 0.843 | 0.533 / 0.482 |
| LightGBM + fingerprint model | 0.903 / 0.855 | 0.892 / 0.890 | 0.615 / 0.560 |
| LightGBM + fingerprint model + gate | 0.906 / 0.884 | 0.851 / 0.888 | 0.600 / 0.544 |
| LightGBM + fingerprint model + ICEBERG | 0.912 / 0.923 | 0.896 / 0.931 | 0.650 / 0.635 |
| LightGBM + fingerprint model + DreaMS + ICEBERG | 0.925 / 0.933 | 0.909 / 0.940 | 0.671 / 0.643 |

The fingerprint rows come from `tune-fp` on the `ff-*` tables, whose shortlists also keep the
model's top candidates (class2 np recall 0.913 to 0.930). Against LightGBM without it on the same
rows, it gains 0.03 to 0.08 in every set on both sides. Every panel molecule was held out of the
model's training (`fp_prep.held_keys`, tautomers included).

The ICEBERG row comes from `tune-msg`. Each query's top 60 under a ranker fitted without its
molecule were simulated (`ice-v1`, 42,724 candidates); `ice`, `ice_gap` and `ice_rank` are
ranker features, and the gate is no longer picked. The checkpoint was trained on MassSpecGym,
which holds 58% of the np molecules and 96% of the examples molecules, so part of this is
memory. On the np molecules outside MassSpecGym it scores 0.500 / 0.524 against 0.526 / 0.459
without it (n = 126 / 123, standard error 0.037): a wash, not a loss. The same-formula fusion
of the ICEBERG dataset's notes lost on every set and was dropped.

The DreaMS row comes from `tune-final` on the `fd-*` tables with `ice-v2` (ICEBERG rerun on
their shortlists). DreaMS neighbours add a second analog vote (`analog_d`, `analog_d_max`).
Against the same ranker without them: np +0.016 / +0.017, class1 +0.001 / +0.006, class2 a tie;
on np molecules outside MassSpecGym 0.519 / 0.534 against 0.506 / 0.512.

Standard errors are 0.021 to 0.031 for examples and 0.023 to 0.024 for np. The gate helps class 1
and costs class 2, so the net effect depends on the hidden class mix.

Train-only baseline (`baseline.py cv`, 250 molecules): class1 0.927 +/- 0.013, class2 0.180 +/-
0.015. Its class2 keeps the answer in the train candidates and has no PubChem distractors, so it
is not comparable with the table.

How to read these numbers:

- They are optimistic for the hidden test. The np panel is drawn from LOTUS/NPAtlas and both
  panels are molecules somebody measured, so documentation features favour the answer by
  construction. A leaderboard score is needed to calibrate them.
- Most of the ranking still comes from documentation, not from the spectrum.
- Discarded result: an earlier LightGBM reached 0.94 (class2 examples) and 0.60 to 0.63 (np).
  `src/audit.py` showed that "documented but without references" alone, with no use of the
  spectrum, scored 0.934 on class2 examples, because only the answer had been stripped from the
  library. The analog vote now ignores every same-mass structure, and `direct` is only a gate.

## Leaderboard

| Submission | Notebook | Public LB | CV (class1 / class2 / np, A/B) |
|---|---|---|---|
| 59352525 (2026-12-04) | `casmi-sub-v1` v1: gate 9.0, fp, DreaMS, own ICEBERG runner | 0.339 | .902/.925, .887/.935, .647/.622 |
| 59363174 (2026-12-04) | `casmi-sub-v2` v1: sub-v1 + analog channel (`--analogs`) + external library (`--ext`) | 0.331 | .907/.905, .916/.903, .621/.622; class 3 .496/.419 (examples), .206/.212 (np) |
| 59425046 (2026-12-06) | `casmi-sub-v3` v2: sub-v2 + COCONUT and PubChem-supplement candidates (`--pool`) | 0.330 | .903/.907, .926/.907, .653/.666 (B/A); class 3 .477/.422 (examples), .202/.204 (np) |
| 59450604 (2026-12-06) | `casmi-sub-v4` v1: sub-v3 + GLACIER ranker features (`--gl`) | 0.358 | .916/.911, .930/.911, .668/.685 (B/A); class 3 .489/.441 (examples), .212/.215 (np) |
| 59522805 (2026-12-07) | `casmi-sub-v5` v1: sub-v4 + one-edit virtual channel (`--virtual`) | 0.352 | .928/.900, .936/.899, .663/.715 (B/A); class 3 .718/.728 (examples), .507/.491 (np) |
| 59602797 (2026-12-09) | `casmi-sub-v6` v1: sub-v5 + whole-window FPNet channel (`--fpw`) | 0.361 | .935/.912, .941/.903, .684/.696 (B/A); class 3 .730/.734, .501/.490; tany class 2 .375/.458 (no ICEBERG) |
| 59604193 (2026-12-09) | `casmi-sub-v7` v1: sub-v6 fitted on the timsTOF panel too | 0.360 | .935/.892, .932/.892, .665/.687 (B/A); class 3 .732/.725, .490/.489; tany class 2 .796/.827 |
| 59615053 (2026-12-09) | `casmi-sub-v8a` v1: LB A/B control, sub-v6 on CPU without GLACIER and ICEBERG | 0.305 | none (LB A/B arm, owner-approved) |
| 59616445 (2026-12-09) | `casmi-sub-v8c` v1: sub-v8a + gate 0.8 (own-library cosine match forced to rank 1) | 0.296 | none (LB A/B arm, owner-approved) |
| 59684619 (2026-12-11) | `casmi-sub-v12e` v2: CPU + `--ae`, engine list leading the fusion (`--lead-eng`) | 0.303 | LOFO np + examples class 2 0.811, against 0.702 for our list alone (rca27); 7-set mean 0.420 against 0.568 |
| 59736643 (2026-12-12) | `casmi-sub-v13` v1: GPU, gpu-t25 ranker with ICEBERG and GLACIER (`--ice --gl --top-w 0.25`) | 0.350 | LOFO 7-set 0.617 (v6 0.599), within families 0.658 |
| 59736655 (2026-12-12) | `casmi-sub-v15` v1: GPU, full assembly (`--stack --lead ours`), engine ranker on simq-0..4 | 0.403 | LOFO 7-set 0.582, np-like 0.828, class 3 + tany 0.386 (no PubChem merge in CV) |
| 59754215 (2026-12-12) | `casmi-sub-v14` v1: stack, engine leads, engine ranker on simq-0/1 | 0.397 | LOFO 7-set 0.474, np-like 0.882 |
| 59796857 (2026-12-13) | `casmi-sub-pub3` v1: `pub.py`, rebuild of the public 0.532 stack | 0.463 | none (parity check) |
| 59819460 (2026-12-13) | `casmi-sub-pub4` v4: sub-pub3 + virtual tier (`vt`), lists saved after every stage | 0.494 | none |
| 59824404 (2026-12-13) | `casmi-sub-pub5` v1: sub-pub4 + PubChem proposals ordered on S, raw key test in the prior stages | 0.483 | none; the PubChem proposals equal the public ones (`chanparity`) |
| 59835986 (2026-12-14) | `casmi-sub-pub6` v1: sub-pub5 + ICEBERG and GLACIER scored with the public recipe (`simscore.py`) | 0.523 | none; scores equal the public ones (correlation 0.999 or higher) |
| 59845241 (2026-12-14) | `casmi-sub-pub7` v1: sub-pub6 + generated structures grouped as published, public GLACIER input path, prior seed 0 | 0.530 | none; parity with the public code |
| 59880605 (2026-12-14) | `casmi-sub-pub8` v3: sub-pub7 + tie handling and empty-simulator fallback as published; v66 may load the wrong model (fixed in sub-pub10) | 0.530 (private 0.369) | none; parity with the public code |
| 59882694 (2026-12-14) | `casmi-sub-pub10` v1: sub-pub8 + neon17 library shield as published, public scorer pinned by SHA-256 in v66 | 0.530 (private 0.370) | none; parity with the public code |

sub-v3 scored 0.330: the candidate pool, which raised np recall from 0.95 to 0.99 and np MRR by
0.03 to 0.04 on both sides, did not move the public score either. Three quite different versions
score 0.330 to 0.339, so our panels do not measure what the public score measures. The visible
test is made of `enveda-180` rows (Enveda's own timsTOF library, 1.15 million spectra of 183k
structures, `audit_inputs.py`), while the `np` panel is queried with other instruments' spectra.
The `tims` panel (`features.py --panel tims`) queries natural products with their `enveda-180`
spectra and hides the structure everywhere, to check whether it tracks the public score.

sub-v2 scored 0.331 against 0.339 for sub-v1: the analog channel and the external library did not
move the public score. Public notebooks reach 0.52 with an analog channel worth about +0.004, so
class 3 cannot be the main gap, and the earlier reading (about half the hidden test is class 3)
is withdrawn. Two other causes were checked or are being checked:

- Mass error: on timsTOF (`ppm_audit.py`, 1.15 million train spectra) the median error is 0.98 ppm,
  99% are within 4.4 ppm and none exceed 10 ppm, so the 10 ppm window loses nothing.
- Candidate source: the public notebooks search training structures plus COCONUT (710,701
  structures) first and PubChem only outside it. We search PubChem ranked by documentation, so
  a poorly documented natural product competes with thousands of PubChem structures
  (`coverage.py` measures how much of COCONUT our PubChem tier holds).

Candidate recall (`recall.py`, 2026-12-07, the `fc-*` tables): the answer is in the candidate
list for 100% of class 1 and class 2 examples and 98.8% of class 2 np, but only 57.6% of class 3
examples, 35.7% of class 3 np and 28% of class 3 `tims` (n=46). The ranker reaches MRR 0.6 on
class 3 np when the answer is in the list (0.21 / 0.357), so for new structures the ceiling is
candidate generation, not ranking.

`--wide 2` (`fw2-*` tables, `tune-fw2`, 2026-12-07) raises class 3 recall on all three tables
(examples 0.576 to 0.612, np draw 42 0.367 to 0.393, np draw 7 0.343 to 0.370). Against the
sub-v4 ranker (`tune-fpn` "lgb no fpn", same ICEBERG and GLACIER scores), B / A: class 3
examples +0.012 / +0.020, class 3 np +0.021 / +0.014, np -0.010 / +0.001, np with little
documentation -0.010 / -0.013, class 2 examples -0.007 / -0.002, class 1 -0.001 / -0.006. Class 3
gains on both draws of both panels, but every gap is below one standard error, and class 2 loses
about as much, so it is not kept on its own.

timsTOF panel (`features.py --panel tany`, tables `tany-42` / `tany-7`, 2026-12-07): 300
enveda-180 molecules per draw, queried with their own timsTOF spectra, as the hidden test is.
Candidate recall is only 0.223 / 0.227 for class 2 and 0.130 / 0.123 for class 3
(`recall-tany`): most of these structures are synthetic, absent from COCONUT, and fall outside
the 1,500 best-documented PubChem structures we keep per window. The ranker scores 0.09 to 0.12
on it, so the panel does not resemble the leaderboard (0.36) and is report-only. Fitting the
ranker on it as well (`tune-tany`, "lgb" against "lgb no tany fit") gains on tany (+0.015 /
+0.017) but loses on np (-0.017 / -0.012) and class 2 examples (-0.012 / +0.006): not kept.

Adduct-pattern prior (`aprior.py`, `tune-ap`, 2026-12-07): one LightGBM classifier per ion form,
trained on enveda-180 structures with every panel answer held out (holdout AUC [M+H]+ 0.85,
[M-H]- 0.95, formate 0.94); a candidate's `ap_ll` is the log-likelihood of the query's ion
pattern. "lgb" against "lgb no ap", B / A: class 1 +0.009 / +0.002, class 2 examples +0.012 /
+0.002, class 3 examples -0.006 / +0.011, np -0.001 / +0.008, class 3 np +0.003 / -0.003, tany
-0.007 / +0.004. All within one standard error: not kept on its own.

One-edit reach of class 3 answers (`vtrecall.py`, 2026-12-07): applying each single edit of
`analog_gen.py` to every pool structure one edit away in mass (the answer never its own parent)
produces 87.2% of class 3 np answers (now 35.9%, union 88.4%) and 89.2% of class 3 examples
(now 57.6%, union 91.2%), at a median 2,200 new structures per query (p90 8,700). Most answers
come from +OH (296), -OH (107), +Me(O) (91) and +Me(C) (52). `features.py --virtual` adds that
channel, keeping the 150 new structures the fingerprint model scores best (tables `fv-*`).

Virtual channel results (2026-12-07). Recall with the answer in the list (`recall-fv`): class 3
examples 0.812 (from 0.576), class 3 np 0.721 (from 0.357), classes 1 and 2 unchanged at about
1.0; lists grow from about 300 to about 500 candidates. Tune without ICEBERG or GLACIER on both
sides, since those scores cover only the old candidates (`tune-fv-noice` against
`tune-fc-noice`, "lgb", held B / held A):

| Set | fc tables | fv tables | change |
|-----|-----------|-----------|--------|
| ex-class1 | 0.893 / 0.871 | 0.875 / 0.874 | -0.018 / +0.003 |
| ex-class2 | 0.924 / 0.873 | 0.913 / 0.874 | -0.011 / +0.001 |
| ex-class3 | 0.455 / 0.396 | 0.703 / 0.676 | +0.248 / +0.279 |
| np | 0.602 / 0.623 | 0.615 / 0.659 | +0.012 / +0.036 |
| np-class3 | 0.182 / 0.209 | 0.442 / 0.468 | +0.260 / +0.259 |
| np-lowdoc | 0.459 / 0.572 | 0.480 / 0.632 | +0.021 / +0.060 |

Standard errors are 0.02 to 0.04. Class 3 gains are six to seven standard errors on both draws;
classes 1 and 2 move within one. Dropping the `vt_*` flags ("lgb no vt flags") loses most of
the class 3 gain (0.514 / 0.477 examples, 0.265 / 0.276 np), so the ranker relies on them.
Caveat: the panel answers are pool structures whose relatives are also in the pool; how often
hidden class 3 molecules sit one edit from a pool structure is unknown.

With ICEBERG and GLACIER rescored on the new shortlists (`ice-v8a/b`, `gl-v2a/b`, only new rows
simulated), `tune-fv-full` against `tune-fc-full` ("lgb", held B / held A): class 1 examples
0.928 / 0.900 against 0.913 / 0.893, class 2 examples 0.936 / 0.899 against 0.927 / 0.893,
class 3 examples 0.718 / 0.728 against 0.493 / 0.435, np 0.663 / 0.715 against 0.677 / 0.685,
class 3 np 0.507 / 0.491 against 0.213 / 0.213, low-documentation np 0.548 / 0.682 against
0.563 / 0.648. Kept: candidate notebook `sub-v5` (`predict.py ... --virtual`). A CPU timing run
of `predict.py --virtual` without the forward models (`time-vt`) took 4,322 s for the 400 visible
test molecules. sub-v5 (6,199 s on the visible test) scored 0.352 on the public leaderboard
against 0.358 for sub-v4, a difference well inside the leaderboard's standard error (about
0.035). Like the analog channel before it (sub-v1 0.339, sub-v2 0.331), a large class 3 gain on
our panels does not show on the leaderboard: the public part of the hidden test is not mostly
molecules one edit from a pool structure.

Wider virtual cuts (`--n-virtual 400 --vt-keep 200`, tables `fvw-*`): class 3 recall 0.840 on
examples (0.812 at 150 / 100) and 0.757 on np-7 (0.703), about 3% more build time.

Whole-window PubChem audit (`shortlist_audit.py`, `sl-audit`, 2026-12-08). dmitriigluzdov's
public "Data Behind Spectra to Structures" (0.465 on the board) scores every PubChem structure in
the 10 ppm window with the fold-safe FPNet, and reports that dropping its PubChem-only candidates
costs 0.055. Our lists keep the best-documented PubChem structures, so we measured where the
answer ranks in the whole window, before any cut, with each panel molecule scored only by the
FPNet fold model that never saw it (200 molecules per draw; `@K` is the share with the answer in
the top K):

| Panel | Score | MRR@25 | @25 | @100 | @300 |
|-------|-------|--------|-----|------|------|
| tany-42 | documentation prior | 0.000 | 0.000 | 0.015 | 0.020 |
| tany-42 | FPNet | 0.400 | 0.857 | 0.929 | 0.964 |
| tany-7 | documentation prior | 0.000 | 0.000 | 0.005 | 0.041 |
| tany-7 | FPNet | 0.392 | 0.878 | 0.959 | 0.985 |
| np-42 | documentation prior | 0.100 | 0.403 | 0.761 | 0.915 |
| np-42 | FPNet | 0.090 | 0.403 | 0.682 | 0.841 |
| np-42 | FPNet z + 0.25 prior | 0.152 | 0.534 | 0.841 | 0.972 |

The answer is a tier structure for 98% of timsTOF molecules and 88% of natural products. On the
timsTOF panel our lists hold the answer for 22%; FPNet alone puts it in the top 100 of the whole
window (median 12,000 structures) for 93% / 96%. `features.py --fpw` adds that channel: the 300
best tier structures by standardised FPNet and the 300 best by FPNet plus 0.25 times the prior join
the candidates, and every candidate gets `fpw_z`, `fpw_zp` and its log rank in the window
(`fpw_wrank`). Fingerprints come from the popularity-prior dataset through our own reader
(`tierfp.py`), so the window needs no RDKit. Panel molecules use their fold model only;
`predict.py --fpw` averages all five.

Tables `fq-*` (2026-12-08) are the `fv-*` tables plus `--fpw`. Candidate recall, class 2 / class 3:
tany 0.953 / 0.133 (draw 7) and 0.963 / 0.140 (draw 42), up from 0.227 / 0.123 and 0.223 / 0.130;
np 0.997 / 0.707 and 0.990 / 0.737 (`fv`: 0.997 / 0.703, 0.990 / 0.730); examples unchanged
(1.000 / 0.812). Ranker without ICEBERG or GLACIER, `tune-fq-noice` against `tune-fv-noice`, "lgb",
B / A: class 1 +0.007 / +0.001, class 2 examples +0.004 / -0.006, class 3 examples -0.007 /
+0.001, np +0.003 / +0.008, class 3 np +0.016 / +0.016, np with little documentation +0.005 /
+0.003, all within one standard error. On the timsTOF panel (`tune-fq-tany`) "lgb no tany fit"
rises from 0.12 / 0.09 (`tune-tany`) to 0.375 / 0.458, and fitting on tany as well gives 0.772 /
0.769 (class 3 tany 0.110 / 0.117, unchanged), at a cost on np of -0.016 / -0.028 against "lgb
no tany fit". Inside `tune-fq-tany`, dropping the `fpw` features but keeping the candidates gives
tany 0.763 / 0.739, so most of the gain is recall.

With ICEBERG and GLACIER rescored on the new shortlists (`ice-v9a/b`, `gl-v3a/b`), `tune-fq-full`
against `tune-fv-full`, "lgb", B / A: class 1 +0.008 / +0.012, class 2 examples +0.005 / +0.004,
class 3 examples +0.012 / +0.006, np +0.021 / -0.019, class 3 np -0.006 / -0.001, np with little
documentation +0.018 / -0.036. The examples gain on both draws, np splits, all within one
standard error. "lgb no fpw" (new candidates, old features) loses np A -0.025, so the extra
candidates add some distractors there and the `fpw` features win most of it back.

All seven tables with ICEBERG and GLACIER everywhere (`tune-fq-all`; `gl-tq` complete, `ice-tq`
hit its 6 h CPU budget at 14,099 of 35,996 tany rows): on tany "lgb no tany fit" scores 0.584 /
0.562 and "lgb", fitted on tany as well, 0.796 / 0.827, about ten standard errors apart on both
draws (class 3 tany 0.106 / 0.129 against 0.095 / 0.106). The cost of the tany fit elsewhere,
B / A: class 1 -0.000 / -0.020, class 2 examples -0.009 / -0.011, class 3 examples +0.002 /
-0.009, np -0.019 / -0.009, class 3 np -0.011 / -0.002, np with little documentation -0.021 /
-0.015, each within one standard error but nearly all negative. Candidate `sub-v6` is fitted
without tany (`--after` the five `fq` tables of the examples and np panels); `sub-v7` adds the
tany tables and their ICEBERG and GLACIER scores.

Down-weighting the tany sets (`tune-fq-tw`, complete tany ICEBERG `ice-tq2`; `fit_lgb(tany_w)`),
B / A: tany 0.799 / 0.824 at full weight, 0.797 / 0.786 at 0.5, 0.777 / 0.783 at 0.25, 0.593 /
0.566 without; np 0.669 / 0.687, 0.662 / 0.688, 0.670 / 0.690 and 0.684 / 0.696. A smaller weight
gives up tany without winning np back, so full weight (sub-v7) stays.

Public scores: sub-v6 0.361 and sub-v7 0.360, against 0.358 for sub-v4. Tany class 2 rose from
0.1 to 0.8 on CV without moving the public score, so the public test molecules are not mostly
documented PubChem structures that our lists missed. One edit of a pool structure reaches only
0.118 of the tany class 3 answers (`vtrecall-tq`, union with today's lists 0.144; np 0.872): those
answers are synthetic, so `vtpubchem.py` tests PubChem parents chosen by FPNet instead.
`vtpc` (200 tany class 3 answers): the answer is one edit from one of the top k PubChem parents
for 0.075 at k = 1, 0.265 at 25 and 0.295 at 200; with today's lists 0.32 against 0.155, at a
median 7,446 products per query. Parked: a modest ceiling on a panel that does not track the board.

Change of course (2026-12-09). The public notebooks now reach 0.531 (sanpier, "Neural Rank-1
Swap") and the board's top is 0.578, while our seven submissions sit at 0.33 to 0.36. The gap is
about 0.17, five leaderboard standard errors, and our panels have not predicted the leaderboard
once: they rose by 0.3 to 0.6 on class 3 and tany while the public score stayed flat. The public
stack is built on dmitriigluzdov's 0.465 pipeline (two engines over the 710,701-structure pool,
a gated PubChem channel, ICEBERG and GLACIER fusion), with neural spectrum scorers, the V66AG
analog channel, the virtual natural-product tier, six-model isomer fusion and a neural rank-1
swap layered on it. We do not run it: its methods are read, tested one at a time against ours
on Kaggle, and the ones that explain the gap are rebuilt in our own code. The host's
reproducibility ruling (every loaded artifact must be reproducible from public code) is a second
reason not to load the stack's unreproducible scorer weights.

sub-v8a (0.305) against sub-v6 (0.361): ICEBERG and GLACIER are worth 0.056 on the board,
against 0.01 to 0.02 on the panels. Spectrum-against-structure evidence counts far more on the
hidden molecules than on our famous panel molecules, where documentation decides. sub-v8c
(0.296) puts the gate at 0.8 and loses 0.009, within noise but in the direction the panels
predict unless class 1 is a large share. The root-cause analysis of the gap to 0.465 is in
RESEARCH.md ("Root-cause analysis 2026-12-09/10").

Leaderboard A/B arms (2026-12-09/10), all on CPU without GLACIER and ICEBERG, so they compare
with each other and not with sub-v6: `sub-v8a` the control, `sub-v8c` gate 0.8 (a strong
own-library match is forced to rank 1, our own idea). `sub-v8b` and `sub-v8d` carried a first,
loose copy of the 0.465 PubChem merge and were not submitted: checked line by line against
their code, it used a different library score (mean cosine, not maximum entropy similarity), a
different bold-slot test, an uncalibrated promotion score and no raw-margin promotion, and on
the visible test (train rows, so every spectrum finds itself) the rule could not fire at all. A
loss would not have said whether their idea or our copy failed. `pcmerge.py` (`--pc-merge`) is
the faithful rebuild: their constants, their FPNet A+B + fold 0 logits at their scale, their
popularity prior, entropy `lib_max` through the MIT `casmi` library, and unit tests that include
their own merge self-test. `pcmerge.py` run alone checks the stored tier bits against RDKit and
reports the branch inputs on the visible test.

## Next

1. `--pool`: COCONUT (460k structures, 11% of the pool missing from the PubChem tier, see
   `coverage.py`) and the two PubChem supplements (47k structures, none in the tier) as
   candidates, with a COCONUT-membership feature. Feature runs `fc-*`, then ICEBERG and a tune.
2. `--wide 2` for the analog channel: class 3 recall 0.576 to 0.612 on examples (`fw-ex`), about
   2% more run time. Needs a tune before it is kept.
3. A stronger fingerprint model.

## Credits and licences

| Source | Used for | Licence |
|--------|----------|---------|
| Competition data (Enveda) | references, validation | CC BY-NC 4.0 |
| dmitriigluzdov/casmi26-pubchem-popularity-prior | PubChem candidates and documentation | Mixed: PubChem public domain, LOTUS CC BY 4.0, NPAtlas CC BY-NC 4.0 |
| ahmedberatozer/casmi26-pubchem-tier | original of the PubChem tier copied in the dataset above | Other (source licences, non-commercial with attribution) |
| dmitriigluzdov/casmi26-natural-product-knowledge-table | choosing the `np` panel | LOTUS CC BY 4.0, NPAtlas CC BY-NC 4.0 |
| metric/rdkit-2026-3-3-wheel | RDKit 2026.03.3 | BSD 3-Clause |
| ahmedberatozer/casmi26-iceberg | ICEBERG weights (MassSpecGym), ms-pred source subset, unmodified PyPI wheels | ms-pred MIT; Lightning and torchmetrics Apache-2.0; einops MIT. The dataset's runner and shims state no licence, so we do not run them: `ice_worker.py`, `minidgl.py` and `miniscatter.py` are our own (MIT) |
| ahmedberatozer/casmi26-glacier | GLACIER weights (MassSpecGym) and the ms-pred source subset holding its modules (`ice.py --model glacier`) | ms-pred MIT (weights published by the ms-pred authors under the repository's MIT licence); dataset "Other". Its runner and shims state no licence, so we do not run them: the worker is `ice_worker.py` and LinSATNet's one inference call is our `minilinsat.py` (MIT) |
| alexchilton/rdkit-2025-3-6-cp313 | RDKit 2025.03.6 rebuilt for Python 3.13, for ICEBERG | RDKit BSD 3-Clause; dataset "Other" |
| goodpjw2008 / omerfarukmerey public notebooks (APRIOR stage, 0.500 LB) | idea of the adduct-pattern prior (`aprior.py`, report-only); no code copied | Apache 2.0 (Kaggle public notebooks) |
| ishankarnick/casmi26-vt0, casmi26-vt-training-code | idea of the one-edit virtual channel (`vtrecall.py`, `features.py --virtual`); no code or data used | code MIT; tier built from the pool |
| ishankarnick/casmi26-vt0, casmi26-vtlp, casmi26-vtpid, casmi-scorer-x1full | `pub.py` late stage `vt` (`vt.py`, `post_vt.py`): virtual tier, learned prior, parent structures, one spectrum scorer; our own code | CC BY-NC-SA 4.0 |
| taeyangg4/casmi26-extlib-gnps-full | external reference spectra (`--ext`), NIST-derived rows dropped | compilation CC BY-NC-SA 4.0; upstream per row (GNPS CC0, MassBank CC BY / CC BY-SA, ...) |
| ahmedberatozer/casmi26-v2-pool | COCONUT candidates (`--pool`, `tier.Extra`): `pool_meta.parquet` rows with src >= 2. Reproducible from public code: our builder `src/pool_build.py` (`pool-build` v3, COCONUT lite dumps 2025-08, 2025-12, 2026-04 and 2026-12, keys by the metric's `ik14`, the recipe `pool_recipe.py` identified) reproduces 99.99% of its 462,261 COCONUT keys (53 missing) and agrees on mass within 1 mDa for 99.6% of them | Dataset "Other": data only, built from `train.parquet` and COCONUT (CC BY 4.0, attribution: Sorokina et al., COCONUT online, J. Cheminform. 2021). The pool's documentation arrays (`pool_*.npy`) and PubChem supplements (`delta_pc_*`, `growth_pc_*`) come from the popularity-prior dataset above |
| dmitriigluzdov/casmi26-fold-safe-fpnet | tested only, not in any submission (`tune-fpn` within noise, see RESEARCH.md). Fold-safe FPNet feature (`fpn.py`, `predict.py --fpn`): five checkpoints, model k trained without identity fold k; CV uses only the model that never saw the molecule, the hidden test the average of all five. Training scripts (`train_fpnet.py`, `train_fivefold.py`) are in the dataset, so the weights are reproducible | Dataset "Other": checkpoints under competition data terms with attribution |
| dmitriigluzdov/casmi26-identity-disjoint-validation-folds | fold of each training structure, to pick the leak-free FPNet model on CV | Competition data terms; build script `build_folds.py` included |
| ahmedberatozer/casmi26-v3-models, `code/casmi` only | FPNet architecture, peak preparation and fingerprint featurizer, imported by `fpn.py` from the attached dataset | Code MIT (Ahmed Berat Özer) |
| hengck23/hengck23-dreams-enveda-casmi26 | DreaMS weights and minimal model file | MIT (DreaMS: Bushuiev et al., 2025) |
| José Pedro Solano, Kaggle notebook "CASMI26 V66AG" (josepedrosolano/casmi26-v66ag, version 376615142), file `analog_gen.py` | `src/analog_gen.py`: biotransformation edit table and structure editor, copied unchanged with a credit header; the analog-channel idea | Apache 2.0 (Kaggle public notebook) |

Rule 5.a.3 exempts input data with an incompatible licence from the winner's open-source grant.
The documentation prior follows the formula published on the popularity dataset's page.
Public notebooks reviewed for ideas: ozertuu, ishankarnick, alex chilton, prvsiyan, kozykappa,
koushikrudra, ionwraith. Their code was read, not run. Code copied from them: only `analog_gen.py` (row above).

Read for the reverse engineering of 2026-12-09, not run: kozykappa/casmi26-lb-0-505,
mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap, sanpier/casmi26-lb-0-531-neural-rank-1-swap
and the 0.465 pipeline embedded in them (dmitriigluzdov, "The Data Behind Spectra to Structures",
building on canqiang E006 and ahmedberatozer v4n). Each method we rebuild from them is credited
in the row of the module that implements it.
