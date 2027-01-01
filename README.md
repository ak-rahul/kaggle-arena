<div align="center">

<img src="https://cdn.simpleicons.org/kaggle/20BEFF" alt="Kaggle logo" height="64">

# kaggle-arena

**Kaggle competitions, hackathons and practice, with the code and the reasoning behind every score.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2C7A3F)
![XGBoost](https://img.shields.io/badge/XGBoost-1A6FB5)
![uv](https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white)

</div>

## Competitions

| Competition | Problem | Score | Rank | |
|:--|:--|:--|:--|:--|
| [**Playground S6E12**](https://www.kaggle.com/competitions/playground-series-s6e12) | Employee attrition | 0.83881 ROC AUC | **493 / 3,524** (top 14%) | [Write-up](competitions/playground-series-s6e12/README.md) · [Code](competitions/playground-series-s6e12/src/) |
| [**Playground S6E11**](https://www.kaggle.com/competitions/playground-series-s6e11) | Credit card fraud | 0.94953 ROC AUC | **110 / 3,768** (top 3%) | [Write-up](competitions/playground-series-s6e11/README.md) · [Code](competitions/playground-series-s6e11/src/) |
| [**VR Calibration-Free EMG**](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg) | Hand gestures from muscle signals | 0.69747 macro F1 | **150 / 458** | Code to follow |
| [**Titanic**](https://www.kaggle.com/competitions/titanic) | Passenger survival | 0.79904 accuracy | 1,166 / 11,000 | [Write-up](competitions/titanic/README.md) · [Notebook](competitions/titanic/titanic.ipynb) |

<sub>Private leaderboard for S6E11 and EMG, as shown on 2026-12-01, and for S6E12 on 2027-01-01. Titanic has only a rolling public leaderboard, so its rank is approximate.</sub>

## Highlights

- **Credit card fraud.** Ten of my own models plus 223 credited public ones, stacked with
  nested validation and no leaderboard-tuned blends. It sat at 990 on the public board and
  finished 110th on the private one.
- **Muscle-signal gestures.** Recognises gestures in recordings the model has never seen, using
  features re-centred per recording. It finished 242nd on the public board and 150th on the
  private one, below its cross-validation score of 0.718.
- **Titanic.** A simple family-survival rule beat gradient boosting on the leaderboard,
  0.799 to 0.780.

## Principles

| | |
|:--|:--|
| **Validate honestly** | Cross-validation before leaderboard, split by group where rows belong together |
| **No leaks** | Only the inputs the test provides; any statistic over test rows is declared |
| **Give credit** | Public work a solution builds on is named in its write-up |
| **Show the misses** | Ideas that didn't help are listed next to the ones that did |

## License

Licences are set per competition folder. [Playground S6E11](competitions/playground-series-s6e11/LICENSE.md)
and [Playground S6E12](competitions/playground-series-s6e12/LICENSE.md) are MIT; folders without a
licence file are not licensed for reuse. Competition data is not included, and public models used
belong to their credited authors.
