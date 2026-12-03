# Trillion Dollar Words: master's thesis

Aaryan Pradhan and Suhani Singh, VGSOM, IIT Kharagpur.

We study *Trillion Dollar Words: A New Financial Dataset, Task & Market
Analysis* (Shah, Paturi and Chava, ACL 2023). The paper labels sentences from
the US Federal Reserve as hawkish, dovish or neutral, fine-tunes RoBERTa to do
it, and tests the resulting tone score against inflation, Treasury yields and
stock returns. We present the paper and rebuild its market analysis from the
released scores.

## Contents

| File | What it is | Used in |
|---|---|---|
| [content/numbers.md](content/numbers.md) | Every number we use, with its source | Both decks, thesis |
| [content/aaryan.md](content/aaryan.md) | Deck script, method and Q&A: data pipeline, RoBERTa-large, score, inflation, QQQ trade | Aaryan's deck; thesis chapters on data, model and market tests |
| [content/suhani.md](content/suhani.md) | Deck script, method and Q&A: baselines, RoBERTa-base, Treasury regression | Suhani's deck; thesis chapters on baselines and bonds |
| [thesis/report.pdf](thesis/report.pdf) | The thesis report, 74 pages; source in [thesis/report.tex](thesis/report.tex) and [thesis/chapters/](thesis/chapters/) | Submission |
| [thesis/derivations.tex](thesis/derivations.tex) | Step-by-step derivations of every equation on a slide | Report appendix; standalone via [thesis/appendix.tex](thesis/appendix.tex) |
| [analysis/recompute.py](analysis/recompute.py) | Recomputes Table 6 (score vs CPI/PPI) and Figure 2 (QQQ trade) | Our contribution |
| [analysis/robustness.py](analysis/robustness.py) | Hit rates, drawdown, permutation test and trading costs for the QQQ trade | Our contribution |

## Reproduce

```
uv run analysis/recompute.py
python3 analysis/robustness.py
```

Downloads the paper's released scores, FRED inflation data and QQQ prices,
prints every number next to the paper's value, writes `analysis/out/*.csv`,
and fails if a number drifts from the paper. The second script needs only
the standard library and writes `analysis/out/equity_curve.csv`.

Build the report from `thesis/`: run `pdflatex report.tex` three times.

## Source

Paper and data: github.com/gtfintechlab/fomc-hawkish-dovish (CC BY-NC 4.0).
