# Spam or ham: a reproducible SMS classifier

## What is this project about?

Which of Naive Bayes, Random Forest, k-nearest neighbours and SVC detects SMS
spam best, and does the answer depend on the train/test split?

Author: Alfaridzi Dieza

## Is there a related publication?

None for this project. It is based on the Kaggle notebook by Karnika Kapoor,
<https://www.kaggle.com/code/karnikakapoor/spam-or-ham-sms-classifier>;
changes are listed in `docs/decisions.md`.

## What is in this repository?

| Path | Content |
|---|---|
| `config/config.toml` | Analysis settings |
| `scripts/` | Download and training code |
| `reports/report.qmd` | Quarto report |
| `metadata/` | Data source, checksum, expected metrics |
| `docs/decisions.md` | Decision log |
| `data/raw/`, `results/` | Created by the run, not committed |

## What hardware does it need?

Measured on 2026-12-29 (Intel(R) Core(TM) 5 210H, WSL2): 2.2G of disk for the software environment; the GitHub Actions run takes under a minute.

## How do I reproduce the analysis?

Requires [Pixi](https://pixi.sh) and Git (Linux, or Windows with WSL2).

    git clone https://github.com/dieza-alf4/sms-spam-reproducible.git
    cd sms-spam-reproducible
    pixi run reproduce

## What outputs should I expect?

`results/metrics.csv` (20 rows: 4 models, 5 seeds) and `reports/report.html`.
The run fails if the metrics differ from `metadata/expected_metrics.csv`.

## How can I contact the author?

Open an issue on GitHub.

## Data availability

SMS Spam Collection Dataset, version 1,
<https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset>.
It is downloaded by `scripts/download_data.py` and not stored here. Its terms
of use are those stated on that page.

## License

Code: MIT (`LICENSE`). Report text and figures: CC BY 4.0. The data is not
covered by these licenses.
