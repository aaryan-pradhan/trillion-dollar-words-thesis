# Numbers

Every number used in the decks and the thesis, with where it comes from.
If a number is not on this page, it does not go on a slide.

Source paper: Agam Shah, Suvan Paturi and Sudheer Chava. 2023.
*Trillion Dollar Words: A New Financial Dataset, Task & Market Analysis.*
ACL 2023 (main), pages 6664–6679. arXiv:2305.07972.
Code and data: github.com/gtfintechlab/fomc-hawkish-dovish (CC BY-NC 4.0).

## The hook (Section 1)

| Fact | Value |
|---|---|
| Date of Powell's Jackson Hole speech | 26 August 2022 |
| Length of the speech | 8 minutes |
| US equity value lost that day | almost $3 trillion |
| US equity value lost over the next 3 days | more than $6 trillion |

## The Fed and the three labels (Section 1, footnote 2; Section 3.1)

- The FOMC sets US interest rates. Its two goals: price stability and maximum employment.
- **Dovish**: the sentence points to future monetary policy *easing*
  (more money in the economy, lower rates).
- **Hawkish**: the sentence points to future monetary policy *tightening*
  (less money, higher rates).
- **Neutral**: mixed tone, no change in policy, or not about policy.
- Label codes in the data: 0 = Dovish, 1 = Hawkish, 2 = Neutral.

## Raw and filtered data (Table 3)

Release window: 1 January 1996 to 15 October 2022
(press conferences: 27 April 2011 to 15 October 2022).

| Source | Years | Files | Sentences before filter | Words before | Avg words/sentence before | Sentences after filter | Words after | Avg words/sentence after |
|---|---|---|---|---|---|---|---|---|
| Meeting minutes (MM) | 1996–2022 | 214 | 44,923 | 1,346,674 | 29.98 | 20,618 | 692,759 | 33.60 |
| Press conferences (PC) | 2011–2022 | 63 | 19,068 | 468,941 | 24.59 | 5,086 | 160,574 | 31.57 |
| Speeches (SP) | 1996–2022 | 1,026 → 201 | 108,463 | 3,222,285 | 29.71 | 12,465 | 447,974 | 37.62 |
| **Total after filter** | | 478 | | | | **38,169** | | |

- 38,169 = 20,618 + 5,086 + 12,465 (our sum).
- Press conferences keep only sentences spoken by the Fed Chair that are not questions.
- A typical English sentence has 15–20 words (Cutts, 2020); Fed sentences average 25–38.

## Speech title filter (Table 2)

| Speech group | Files | Sentences | Target sentences | Target sentences per file |
|---|---|---|---|---|
| All speech titles | 1,026 | 108,463 | 27,221 | 26.53 |
| Titles that fail the filter | 825 | 84,833 | 14,756 | 17.89 |
| Titles that pass the filter | 201 | 23,630 | 12,465 | 62.01 |

## Keyword dictionary (Table 1, from Gorodnichenko et al. 2021)

| Panel | Words |
|---|---|
| A1 | inflation expectation, interest rate, bank rate, fund rate, price, economic activity, inflation, employment |
| A2 | anchor, cut, subdue, decline, decrease, reduce, low, drop, fall, fell, decelerate, slow, pause, pausing, stable, non-accelerating, downward, tighten |
| B1 | unemployment, growth, exchange rate, productivity, deficit, demand, job market, monetary policy |
| B2 | ease, easing, rise, rising, increase, expand, improve, strong, upward, raise, high, rapid |
| C (negation) | weren't, were not, wasn't, was not, did not, didn't, do not, don't, will not, won't |

- **Filter**: keep a sentence if it contains any word from A1 or B1.
- **Rule-based classifier** (Section 4.1): dovish if (A1 and A2) or (B1 and B2);
  hawkish if (A1 and B2) or (A2 and B1); a word from C flips the label.

## Labelled data (Section 3.1, Table 4, Table 9)

- Sampling: 5 random filtered sentences per file; all of them if a file has fewer than 5.
- Check: 214 × 5 = 1,070 (MM) and 63 × 5 = 315 (PC) match exactly.
  For SP, 201 × 5 = 1,005, but some files had fewer than 5 sentences, giving 994.

| Source | Before split | After split | Annotator agreement (after split) |
|---|---|---|---|
| Meeting minutes | 1,070 | 1,132 | 89.04% |
| Press conferences | 315 | 322 | 95.03% |
| Speeches | 994 | 1,026 | 91.13% |
| **Total** | **2,379** | **2,480** | 90.68% (combined) |

- Two independent annotators; disagreements settled with the annotation guide (Appendix C).
- **Sentence splitting**: split at "but", "however", "even though", "although", "while", ";".
  A split is kept only if every part contains a Table 1 keyword. Splitting added 101 sentences.

## Training setup (Sections 4–5)

- Split: 80% train / 20% test; the train part is split again 80/20 into train and validation.
  So the final shares are 64% train, 16% validation, 20% test.
- Seeds: 5768, 78516, 944601. Every reported F1 is the mean of the 3 seeds.
- Grid search for each language model: learning rates {1e-4, 1e-5, 1e-6, 1e-7} ×
  batch sizes {32, 16, 8, 4} = 16 settings, each run with 3 seeds = 48 runs per dataset.
- Metric: weighted F1.
- Hardware: NVIDIA RTX A6000. Models from Hugging Face; no extra pre-training.
- LSTM: vocabulary of 2,000 words (covers >99% of MM and PC words, ~91% of SP words);
  one layer; 32,379 parameters (LSTM), 32,735 (Bi-LSTM); epochs {10, 20, 30}; batch {4, 8, 16, 32}.
- ChatGPT: gpt-3.5-turbo, zero-shot, temperature 0.0, max 1,000 output tokens, called on 3–4 May 2023.

## Model results: weighted F1, mean of 3 seeds (Table 5)

`-S` = after sentence splitting. Standard deviation in brackets.

| Model | MM | MM-S | PC | PC-S | SP | SP-S | Combined | Combined-S |
|---|---|---|---|---|---|---|---|---|
| Rule-based | 0.5216 (0.0432) | 0.5200 (0.0298) | 0.4927 (0.0387) | 0.5114 (0.0661) | 0.5449 (0.0286) | 0.5388 (0.0038) | 0.4966 (0.0041) | 0.5165 (0.0064) |
| LSTM | 0.4982 (0.0396) | 0.5192 (0.0315) | 0.3373 (0.0172) | 0.2877 (0.1287) | 0.4828 (0.0564) | 0.5352 (0.0450) | 0.4917 (0.0270) | 0.5247 (0.0251) |
| Bi-LSTM | 0.4906 (0.0679) | 0.5175 (0.0310) | 0.3321 (0.0876) | 0.3186 (0.0853) | 0.5296 (0.0334) | 0.5106 (0.0712) | 0.5387 (0.0213) | 0.5089 (0.0608) |
| BERT-base | 0.5889 (0.0525) | 0.6115 (0.0419) | 0.4676 (0.0883) | 0.5227 (0.0472) | 0.6151 (0.0201) | 0.6007 (0.0524) | 0.6310 (0.0086) | 0.6360 (0.0225) |
| FinBERT-base | 0.6173 (0.0413) | 0.6486 (0.0126) | 0.4631 (0.0368) | 0.5452 (0.0587) | 0.6595 (0.0053) | 0.6291 (0.0300) | 0.6325 (0.0172) | 0.6304 (0.0217) |
| FLANG-BERT-base | 0.6334 (0.0258) | 0.6360 (0.0201) | 0.4647 (0.0726) | 0.5132 (0.0830) | 0.6412 (0.0308) | 0.6355 (0.0489) | 0.6307 (0.0192) | 0.6443 (0.0117) |
| FLANG-RoBERTa-base | 0.6446 (0.0185) | 0.6854 (0.0035) | 0.4995 (0.0413) | 0.4666 (0.0732) | 0.6745 (0.0141) | 0.5561 (0.1559) | 0.6618 (0.0065) | 0.6348 (0.0021) |
| **RoBERTa-base** | 0.6741 (0.0096) | 0.6752 (0.0119) | 0.5371 (0.0102) | 0.5527 (0.0589) | 0.6885 (0.0261) | 0.6725 (0.0147) | 0.6755 (0.0267) | 0.6981 (0.0097) |
| BERT-large | 0.6843 (0.0486) | 0.6560 (0.0058) | 0.4013 (0.0752) | 0.5231 (0.0275) | 0.6208 (0.0581) | 0.6434 (0.0076) | 0.6579 (0.0195) | 0.6619 (0.0123) |
| **RoBERTa-large** | **0.7150** (0.0096) | **0.7128** (0.0137) | **0.5517** (0.0526) | 0.5346 (0.0580) | **0.7169** (0.0125) | **0.7049** (0.0298) | **0.7171** (0.0164) | **0.7113** (0.0106) |
| ChatGPT-3.5 (zero-shot) | 0.5671 (0.0359) | 0.5997 (0.0186) | 0.4869 (0.0370) | 0.5222 (0.0882) | 0.6446 (0.0377) | 0.6120 (0.0153) | 0.5872 (0.0199) | 0.5868 (0.0131) |

Rounded to two places for slides (Combined column):
LSTM 0.49 · Rule-based 0.50 · Bi-LSTM 0.54 · ChatGPT 0.59 · BERT-base 0.63 · FinBERT 0.63 ·
BERT-large 0.66 · FLANG-RoBERTa 0.66 · RoBERTa-base 0.68 · RoBERTa-large 0.72.

What the paper says about Table 5:
- RoBERTa-large is best overall and in every column except PC-S.
- Among base-size models, RoBERTa-base is best everywhere except MM-S
  (FLANG-RoBERTa-base 0.6854 vs 0.6752). The paper's text also says FLANG-RoBERTa
  is best "on PC", but its own Table 5 shows RoBERTa-base higher there (0.5371 vs 0.4995).
  Trust the table.
- Press conferences are the hardest source (smallest dataset).
- Sentence splitting helps MM and PC, not SP; it helps base models more than large ones.

## Other model checks (Appendices A, B, D)

| Check | Result |
|---|---|
| FinBERT *sentiment* model used as hawkish/dovish (positive→dovish, negative→hawkish), Combined | 0.4254 (Combined-S 0.4304) — Table 8 |
| RoBERTa-large trained on MM+PC, tested on speeches | 0.6625 vs 0.7169 when trained on speeches — Appendix B |
| RoBERTa-large, time split (train 1996–2019, test 2020–2022), Combined-S | 0.7114 — no look-ahead bias (Appendix D) |

## The hawkishness score (Section 5.2)

$$M_i = \frac{\#\text{Hawkish}_i - \#\text{Dovish}_i}{\#\text{Total}_i}$$

- $i$ is one document (one set of minutes, one speech, one press conference).
- Labels come from RoBERTa-large fine-tuned on the Combined data, run on all filtered sentences.
- $\#\text{Total}_i$ = all filtered sentences in the document, neutral ones included.
- $M_i$ always lies between −1 (all dovish) and +1 (all hawkish).

## Score vs inflation (Table 6)

Pearson correlation of the score with the *next* CPI or PPI release
(year-on-year % change). p-value in brackets. Every value is significant.

| Sample | CPI | PPI | Avg delay (days) |
|---|---|---|---|
| Full sample, MM (1996–2022) | 0.54 (1.2e-17) | 0.45 (4.1e-12) | 29.78 |
| Greenspan (1996–2006) | 0.46 (2.0e-5) | 0.42 (8.4e-5) | 44.15 |
| Bernanke (2006–2014) | 0.51 (1.9e-5) | 0.40 (1.0e-3) | 20.97 |
| Yellen (2014–2018) | 0.55 (1.2e-3) | 0.57 (6.2e-4) | 21.00 |
| Powell (2018–2022) | 0.81 (8.4e-10) | 0.71 (9.9e-7) | 21.13 |
| Speeches (1996–2022) | 0.58 (2.6e-19) | 0.39 (1.2e-8) | 0 |
| Press conferences (2011–2022) | 0.78 (6.3e-14) | 0.68 (8.6e-10) | 0 |

- Correlation rises with each chair: the paper reads this as the Fed communicating more clearly.
- Press conferences: every other meeting from 2011, every meeting from 2019.
- Figure 1: the minutes-based score follows CPI and PPI; the Fed reacting fast (2001, 2008) controls inflation and deflation better.

## Score vs Treasury yields (Table 7, Equation 1)

$$\text{Yield}_{t,T} = \alpha_T + \beta_T \cdot M_t + \varepsilon_{t,T}$$

$T$ = maturity, $t$ = release date of the document.

| Source | Maturity | α | β |
|---|---|---|---|
| Meeting minutes (1996–2022) | 3 months | 1.94*** | 4.91*** |
| | 1 year | 2.17*** | **5.23***** |
| | 10 years | 3.54*** | 3.12*** |
| Speeches (1996–2022) | 3 months | 2.64*** | 1.69** |
| | 1 year | 2.82*** | 2.21*** |
| | 10 years | 3.81*** | 1.79*** |
| Press conferences (2011–2022) | 3 months | 0.76*** | 1.27** |
| | 1 year | 0.98*** | 1.97*** |
| | 10 years | 2.10*** | 1.10** |

\*\* = significant at 5%, \*\*\* = at 1%. Yields are in percentage points.
The 1-year yield is the most sensitive to the score.

## Trading test (Figure 2, Section 5.3)

- Rule: score > 0 (hawkish) → short QQQ; score ≤ 0 → long QQQ
  (the paper's notebook counts a score of exactly 0 as long).
  Benchmark: always long QQQ (buy and hold).
- Score used: press conferences, because they are public the same day
  (minutes come out at least 21 days after the meeting).
- Holding period: close on conference day k to close on conference day k+1.
  Position set by the score of conference k.
- Period: press-conference era (from 27 April 2011) to 21 September 2022.
- Result, as **portfolio values of $100** (the paper's "673.29%" is the value
  of $100, not a percentage return):
  strategy **$100 → $673.29**, buy and hold **$100 → $509.89**,
  gap **$163.40** on a $100 start.
- No transaction costs (the paper argues it is low-frequency trading).
- QQQ: dividend-adjusted close ("Adj Close") from Yahoo Finance. The plain
  close, or yfinance's `auto_adjust=True`, does not reproduce the paper.

### Our recompute (analysis/recompute.py)

- Reproduces the paper to the cent: $673.29 and $509.89.
- 60 holding periods, not 62. The emergency press conference on Sunday
  15 March 2020 has no closing price. In the paper's code the gap spreads
  to its neighbours, so both series sit in cash from 3 March to
  29 April 2020 (the COVID crash and rebound).
- 44 periods long (38 of them QQQ rose), 16 short (7 of them QQQ fell).
- The edge comes from 2022. At the press conference of 15 Dec 2021 the
  strategy stood at $509.59 and buy and hold at $709.57 (the strategy was
  behind). The six hawkish shorts from Dec 2021 to Jul 2022 turned that
  into $673.29 vs $509.89.
- Value at the last conference of each year (strategy / buy and hold):
  2011 $118.83 / $102.85 · 2013 $182.11 / $157.63 · 2016 $275.93 / $238.84 ·
  2018 $301.10 / $304.83 · 2020 $561.85 / $568.81 · 2021 $576.40 / $616.54 ·
  end $673.29 / $509.89.
- Annualised over 11.4 years: strategy 18.2% a year, buy and hold 15.4%.
- Corrected variant: take the close of the first trading day on or after
  each conference. No window is skipped (62 periods).
  Strategy **$1,040.21**, buy and hold **$534.20**. The gain comes from
  short 3–16 Mar 2020 (score +0.21) and long 16 Mar–29 Apr 2020 (score −0.41).
  Shows the result is sensitive to a handful of periods.

Worked example, 2022 (QQQ return from that conference to the next):

| Conference | Score | Position | QQQ return | Strategy after | Buy and hold after |
|---|---|---|---|---|---|
| 15 Dec 2021 | +0.3396 | short | −13.11% | $576.40 | $616.54 |
| 26 Jan 2022 | +0.3981 | short | −1.23% | $583.51 | $608.93 |
| 16 Mar 2022 | +0.5349 | short | −3.03% | $601.19 | $590.48 |
| 4 May 2022 | +0.2821 | short | −14.20% | $686.55 | $506.64 |
| 15 Jun 2022 | +0.4853 | short | +8.70% | $626.83 | $550.71 |
| 27 Jul 2022 | +0.4464 | short | −7.41% | $673.29 | $509.89 |

The last period (27 Jul → 21 Sep 2022) contains Powell's Jackson Hole
speech of 26 Aug 2022, the paper's opening hook.

## Limits the paper states

- Only minutes, speeches and press conferences (no testimonies, Beige Book, etc.).
- Text only: no audio or video.
- Sentence splitting is a simple rule.
- No transaction costs in the trade.
- Only the US Fed; one female chair in 27 years (gender and geographic bias).
