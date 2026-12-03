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
| [thesis/appendix.tex](thesis/appendix.tex) | Step-by-step derivations of every equation on a slide | Thesis appendix |
| [analysis/recompute.py](analysis/recompute.py) | Recomputes Table 6 (score vs CPI/PPI) and Figure 2 (QQQ trade) | Our contribution |

## Reproduce

```
uv run analysis/recompute.py
```

Downloads the paper's released scores, FRED inflation data and QQQ prices,
prints every number next to the paper's value, writes `analysis/out/*.csv`,
and fails if a number drifts from the paper.

## Source

Paper and data: github.com/gtfintechlab/fomc-hawkish-dovish (CC BY-NC 4.0).
