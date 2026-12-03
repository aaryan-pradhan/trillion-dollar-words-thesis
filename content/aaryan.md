# Aaryan Pradhan: deck script, method, Q&A

Part of the joint presentation on *Trillion Dollar Words* (Shah, Paturi and
Chava, ACL 2023). Aaryan presents the data pipeline, RoBERTa-large, the
hawkishness score, the inflation correlations and the QQQ trade.
Suhani presents the baselines, RoBERTa-base and the Treasury yield regression.

Rules for this file:

- Every number comes from [numbers.md](numbers.md). If it is not there, it is not on a slide.
- Every equation is derived step by step in [../thesis/appendix.tex](../thesis/appendix.tex); the slide names the section (D2–D11).
- Example sentences marked *our example* are written by us to illustrate a label. They are not Fed quotes.

Target length: about 10 minutes for the 15 main slides. Backup slides B1–B5 come up only if asked.

---

## Deck script

### 1. Title (15 s)

**Headline:** Reading the Fed

**On slide:** *Trillion Dollar Words: hawkish, dovish and what markets do next.*
Aaryan Pradhan · VGSOM, IIT Kharagpur · with Suhani Singh.
Paper: Shah, Paturi & Chava, ACL 2023.

**Visual:** Full-bleed photo of Jerome Powell at a press conference.

**Speaker notes:** "Good evening. Our thesis studies one question: can a
machine read the tone of the US Federal Reserve, and does that tone line up
with what happens to prices and markets? I'll take you through the data, the
model, and the market tests. Suhani will cover the baselines and the bond-yield
regression."

---

### 2. The hook (40 s)

**Headline:** 8 minutes. $3 trillion.

**On slide:**
- 26 August 2022, Jackson Hole. Jerome Powell speaks for 8 minutes.
- US stocks lose almost **$3 trillion** that day, and more than **$6 trillion** over the next 3 days.

**Visual:** Two big numbers side by side: "8 min" and "$3T". Small source line: Shah et al. 2023, Section 1.

**Speaker notes:** "On 26 August 2022 Powell spoke for eight minutes. He did
not change interest rates that day. He only changed the tone. US stocks lost
almost three trillion dollars that day and more than six trillion over the next
three days. So words from the Fed move money. If we can measure the tone of
those words, we can study what it does to markets. That is what this paper
does."

---

### 3. Three labels (45 s)

**Headline:** Hawkish, dovish, neutral

**On slide:**

| Label | Means | Our example |
|---|---|---|
| Hawkish | Policy will tighten: higher rates, less money | "Inflation remains well above our goal, and further increases in the target range may be appropriate." |
| Dovish | Policy will ease: lower rates, more money | "With unemployment rising, the Committee is prepared to lower the target range." |
| Neutral | No change, mixed, or not about policy | "The Committee will meet again in March." |

**Visual:** Three columns, hawk in red (`--hawk`), dove in blue (`--dove`), neutral in grey.

**Speaker notes:** "The paper gives every sentence one of three labels.
Hawkish means the Fed is leaning toward tightening: higher rates, less money.
Dovish means easing. Neutral is everything else. Why not ordinary sentiment?
Because the word *increase* is good news next to *employment* and bad news
next to *inflation*. A positive/negative model calls both positive. FinBERT's
sentiment model scores only 0.43 on this task, so we need a new one."

---

### 4. Data pipeline (50 s)

**Headline:** From 1,303 files to 2,480 labelled sentences

**On slide:** Five steps across the slide:

1. **Collect** 1996–2022: 214 meeting minutes, 63 press conferences, 1,026 speeches.
2. **Filter speeches by title**: 1,026 → 201 speeches about policy.
3. **Keyword filter**: keep a sentence if it has a policy word (Gorodnichenko dictionary). **38,169** sentences remain.
4. **Sample** 5 sentences per file: 1,070 + 315 + 994 = **2,379**.
5. **Split and label**: 2,480 sentences, two annotators, **90.68%** agreement.

**Visual:** `.steps` row, each step a number on top and one line below. Numbers shrink left to right.

**Maths:** none.

**Speaker notes:** "The data comes from three sources: meeting minutes,
press conferences and speeches, from 1996 to 2022. Speeches are filtered by
title first, because most are not about policy: 1,026 become 201. Then every
sentence must contain a word from an economics dictionary, such as inflation,
interest rate or employment. That leaves about 38,000 sentences. From each
file the authors sample five sentences. Two annotators label them by hand.
They agree on about 91% of sentences."

---

### 5. Sentence splitting (35 s)

**Headline:** One sentence, two signals

**On slide:**
*Our example:* "Inflation has come down, **but** the labour market remains very tight."
→ "Inflation has come down" (dovish) + "the labour market remains very tight" (hawkish).
- Split at: *but, however, even though, although, while, ;*
- Kept only if every part still has a policy keyword. Adds 101 sentences (2,379 → 2,480).

**Visual:** The sentence with a vertical cut at "but"; left half blue, right half red.

**Speaker notes:** "Fed sentences are long, 25 to 38 words against 15 to 20
in normal English. Often one sentence carries both signals. So the authors split
at words like *but* and *however*, and keep a split only if both halves still
talk about policy. This gives the '-S' versions of each dataset you will see in
the results."

---

### 6. The model: RoBERTa-large (50 s)

**Headline:** Every word looks at every other word

**On slide:**

$$\text{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

*Each word asks a question (query), every word offers a label (key) and a content (value). A word's new meaning is a weighted average of the contents, weighted by how well each label answers its question.*

- RoBERTa-large: 24 layers × 16 attention heads, $d_k=64$.
- The $\sqrt{d_k}$ keeps the scores at variance 1 so the softmax does not saturate. → Appendix D2

**Visual:** Small attention diagram: the word "increases" with arrows to "inflation" (thick) and "Committee" (thin).

**Speaker notes:** "I fine-tuned RoBERTa-large on the labelled sentences. The
core of the model is attention. Each word builds a query, every word offers a
key and a value. The weights are a softmax of query-times-key, and the word's
new meaning is the weighted sum of values. This is how *increases* learns that
it sits next to *inflation* and so is hawkish. A dictionary looks at one word
at a time and cannot do this. The division by root-d keeps the scores from
growing with the dimension; the full proof is in Appendix D2."

---

### 7. How it learns (45 s)

**Headline:** Predicted minus true

**On slide:**

$$p_c=\frac{e^{z_c}}{\sum_{c'}e^{z_{c'}}}\qquad
\mathcal{L}=-\log p_{\text{true}}\qquad
\frac{\partial\mathcal{L}}{\partial z_c}=p_c-y_c$$

*Three scores become three probabilities. The loss is large when the true label gets a low probability. The correction to each score is just predicted minus true.*

Worked: hawkish sentence, $p=(0.18,\,0.66,\,0.16)$ → loss $0.42$ → push $(+0.18,\,-0.34,\,+0.16)$. → Appendix D5

**Visual:** Three bars D/H/N for $p$, with a dashed outline at the true one-hot $y=(0,1,0)$; the gap is shaded.

**Speaker notes:** "On top of RoBERTa sits a small head that outputs three
numbers, one per label. Softmax turns them into probabilities. The loss is
minus the log of the probability given to the right answer. The nice result,
derived in D5, is that the gradient is simply predicted minus true. In this
example the model gives 66% to hawkish, so the hawkish score is pushed up by
0.34 and the others down."

---

### 8. Fair testing (40 s)

**Headline:** 48 runs, one honest number

**On slide:**

$$\mathrm{F1}_w=\sum_{c}\frac{n_c}{N}\cdot\frac{2P_cR_c}{P_c+R_c}$$

*For each label, balance "was I right when I said hawkish?" (precision) against "did I find all the hawkish ones?" (recall). Average across labels, weighted by how common each is.*

- Split 64% train / 16% validation / 20% test.
- 4 learning rates × 4 batch sizes = 16 settings, × 3 seeds = 48 runs per dataset.
- Pick the setting on validation; report the mean test F1 over seeds 5768, 78516, 944601. → Appendix D7, D8

**Visual:** 4 × 4 grid of small squares (learning rate × batch size), one highlighted.

**Speaker notes:** "Each model is tuned on a grid: four learning rates times
four batch sizes, each with three random seeds. The setting is chosen on the
validation set, so the test set stays untouched. The score is weighted F1. We
use it instead of accuracy because neutral is the largest class, and accuracy
would reward a model that just says neutral."

---

### 9. Results (45 s)

**Headline:** RoBERTa-large reads the Fed best

**On slide:** Horizontal bars, weighted F1 on all data combined:
Rule-based 0.50 · LSTM 0.49 · Bi-LSTM 0.54 · ChatGPT (zero-shot) 0.59 · BERT-base 0.63 · FinBERT 0.63 · BERT-large 0.66 · FLANG-RoBERTa 0.66 · RoBERTa-base 0.68 · **RoBERTa-large 0.72**

- Best in every column of Table 5 except one (press conferences after splitting).
- Trained on 1996–2019 only, tested on 2020–2022: **0.71**. No look-ahead.

**Visual:** `.hbars`, sorted, RoBERTa-large bar in ink, RoBERTa-base in lavender (Suhani's model), others grey.

**Speaker notes:** "Here is the scoreboard. The dictionary rules and the LSTMs
sit around 0.5. ChatGPT without training gets 0.59. Fine-tuned transformers
reach the 0.6s, and RoBERTa-large is best at 0.72; Suhani will cover the
baselines and RoBERTa-base in detail. One worry: a model that has seen 2022
text could cheat when labelling 2010. So the authors trained only up to 2019
and tested on 2020 to 2022. The score is the same, 0.71."

---

### 10. From sentences to one number (40 s)

**Headline:** A hawkishness score for every document

**On slide:**

$$M_i=\frac{H_i-D_i}{T_i}\in[-1,\,1]$$

*Count hawkish sentences, subtract dovish ones, divide by all sentences. Positive means hawkish, negative means dovish.*

- RoBERTa-large labels all 38,169 filtered sentences.
- One $M_i$ per set of minutes, per speech, per press conference.
- Example: press conference of 15 June 2022 (75 bp hike): $M=+0.49$. → Appendix D9

**Visual:** A number line from −1 (dove) to +1 (hawk), with 15 Jun 2022 marked at +0.49.

**Speaker notes:** "Now the model labels every sentence, not just the sample.
For each document we take hawkish minus dovish over the total. It always sits
between minus one and one. Neutral sentences pull it toward zero. For example
the press conference of June 2022, when the Fed raised rates by 75 basis points,
scores plus 0.49: strongly hawkish."

---

### 11. Does the tone match inflation? (50 s)

**Headline:** Under Powell, tone tracks inflation at 0.81

**On slide:** Pearson $r$ between the minutes score and the next CPI reading:

| Chair | Greenspan | Bernanke | Yellen | Powell |
|---|---|---|---|---|
| CPI $r$ | 0.46 | 0.51 | 0.55 | **0.81** |
| PPI $r$ | 0.42 | 0.40 | 0.57 | 0.71 |

$$t=\frac{r\sqrt{n-2}}{\sqrt{1-r^2}}=\frac{0.8147\sqrt{35}}{\sqrt{1-0.8147^2}}\approx 8.3,\qquad p\approx 8\times10^{-10}$$

*$r$ near 1 means the two move together. The t-test asks whether a value this big could be luck; here it could not.*

- **We recomputed every value** from the paper's released scores and FRED data: all match.

**Visual:** `.vbars`, four bars rising left to right, Powell in ink. → Appendix D10

**Speaker notes:** "Does the tone mean anything? Pair each set of minutes
with the next inflation number. Across the full sample the correlation is
0.54. By chair it rises: 0.46 under Greenspan, 0.81 under Powell. The paper
reads this as the Fed communicating more clearly over time. We rebuilt this
table ourselves from the released scores, pairing each release with the first
monthly reading after it, and got the same numbers. With 37 Powell meetings
the t-statistic is about 8, so it is not chance. One caution: this is
correlation, not a forecast."

---

### 12. A trading rule (40 s)

**Headline:** Trade the tone

**On slide:**

$$p_k=\begin{cases}+1\ \text{(long QQQ)} & M_k\le0\\-1\ \text{(short QQQ)} & M_k>0\end{cases}
\qquad V_K=V_0\prod_{k=1}^{K}(1+p_kr_k)$$

*After each press conference: if the Fed sounded dovish, bet on tech stocks rising; if hawkish, bet on them falling. Hold until the next press conference, then repeat. Compare with simply holding QQQ.*

- Press conferences only: their tone is public the same day.
- QQQ = Nasdaq-100 fund; dividend-adjusted closes; no trading costs. → Appendix D11

**Visual:** A timeline of press-conference dots; each gap between dots labelled "long" or "short".

**Speaker notes:** "Can you trade on it? The rule is simple. On the day of
each press conference, if the score is zero or below, buy QQQ, the Nasdaq-100
fund. If it is above zero, short it. Hold until the next press conference.
Each period multiplies the pot by one plus the signed return. We use press
conferences because the tone is public on the same day, while minutes come out
three weeks later."

---

### 13. Worked example: 2022 (60 s)

**Headline:** Six hawkish calls in 2022

**On slide:**

| Conference | Score | Call | QQQ to next | Strategy | Hold QQQ |
|---|---|---|---|---|---|
| 15 Dec 2021 | +0.34 | short | −13.1% | $576 | $617 |
| 26 Jan 2022 | +0.40 | short | −1.2% | $584 | $609 |
| 16 Mar 2022 | +0.53 | short | −3.0% | $601 | $590 |
| 4 May 2022 | +0.28 | short | −14.2% | $687 | $507 |
| 15 Jun 2022 | +0.49 | short | +8.7% | $627 | $551 |
| 27 Jul 2022 | +0.45 | short | −7.4% | **$673** | **$510** |

One step: $576.40 \times (1 - (-0.0123)) = 576.40\times1.0123 \approx 583.5$.

**Visual:** `.trade` table; rows where the call was right get a thin dove-blue check, the June row a hawk-red cross.

**Speaker notes:** "Here is the rule on real 2022 data. Every press
conference from December 2021 was hawkish, so the strategy is short all year.
Take January: the strategy holds $576. QQQ falls 1.2%, the short gains 1.2%,
and the pot becomes $583.51. In May QQQ falls 14%, and the strategy pulls far
ahead. June is wrong: QQQ rises 8.7% and the short loses. The last period
contains Powell's Jackson Hole speech from our first slide. The strategy ends
at $673 against $510 for holding."

---

### 14. Result, read honestly (45 s)

**Headline:** $100 → $673 vs $510

**On slide:**
- 27 Apr 2011 → 21 Sep 2022, 60 holding periods. Strategy **$673.29**, hold QQQ **$509.89**. We reproduce the paper to the cent.
- About **18.2%** a year vs **15.4%**.
- Our finding 1: the edge comes from **2022**. On 15 Dec 2021 the strategy was *behind*: $510 vs $710.
- Our finding 2: shorts were right only **7 of 16** times; longs **38 of 44**.
- Our finding 3: the paper's code skips 3 Mar–29 Apr 2020 (a Sunday press conference has no price). Trading the next day instead gives **$1,040** vs $534: the result swings on a few periods.
- No trading or borrowing costs.

**Visual:** Line chart of both portfolio values (from `analysis/out/qqq_trade.csv`), with the Dec 2021 crossover marked.

**Speaker notes:** "The paper reports $673 against $510. A note on units:
the paper writes 673 percent, but it is the value of a hundred dollars, so the
return is 573 percent. We rebuilt the trade and land on the same cents. Then we
looked closer. Until the end of 2021 the strategy was behind buy and hold. All
of the edge comes from 2022, when the Fed was hawkish and stocks fell. Shorts
were right less than half the time. And the paper's code accidentally sits out
the COVID crash; fixing that gives over $1,000. So the signal is real but the
dollar result depends on a few big periods. Treat it as evidence that tone
carries information, not as a ready strategy."

---

### 15. Bonds, and what it all means (35 s)

**Headline:** Words move rates, then markets

**On slide:**
- Suhani's regression: minutes score +0.1 ↔ 1-year Treasury yield about **+0.52 pp** ($\beta=5.23$, significant at 1%).
- Model: RoBERTa-large reads Fed tone at 0.72 weighted F1, well above dictionaries (0.50) and ChatGPT (0.59).
- Tone tracks inflation (0.81 under Powell), bond yields, and stock returns.
- Limits: only minutes, speeches and press conferences; text only; no trading costs; association, not cause.

**Visual:** Three stacked lines on lavender: text → rates → stocks.

**Speaker notes:** "Suhani will show the bond side: when the minutes are
more hawkish, the one-year Treasury yield is higher, about half a percentage
point for every 0.1 of score. Put together: a fine-tuned model reads Fed tone
far better than dictionaries or ChatGPT, and that tone lines up with
inflation, bond yields and stock returns. The limits: three text sources only,
no audio, no trading costs, and every test is an association. Thank you."

---

**Total main deck:** 15 + 40 + 45 + 50 + 35 + 50 + 45 + 40 + 45 + 40 + 50 + 40 + 60 + 45 + 35 = **615 s ≈ 10 min.**

### Backup slides

- **B1. Full Table 5:** all ten models × eight columns with standard deviations (numbers.md, Table 5).
- **B2. Full Table 6:** full sample, four chairs, speeches (CPI 0.58), press conferences (CPI 0.78), with p-values and average delays.
- **B3. Year by year:** strategy vs hold at each year's last conference (numbers.md, trading section).
- **B4. The dictionary:** Table 1 panels A1–C and the rule-based classifier.
- **B5. Why not sentiment:** FinBERT sentiment as hawkish/dovish scores 0.4254; RoBERTa-large 0.7171.

---

## Method in detail

This section is the thesis text for Aaryan's chapters. It follows the
pipeline in order.

### M1. Data collection

The FOMC publishes three kinds of text. **Meeting minutes** (MM) summarise
each of the eight scheduled meetings a year and are released about three
weeks later. **Press conferences** (PC) follow meetings live: every other
meeting from April 2011, every meeting from 2019. Only sentences spoken by the
Chair are kept, and questions are removed. **Speeches** (SP) are given by
Board members throughout the year. The window is 1 January 1996 to
15 October 2022. Raw counts: 214 minutes, 63 press conferences and
1,026 speeches (Table 3).

### M2. Filtering

Two filters keep only text about monetary policy.

1. **Speech titles.** A speech is kept only if its title signals policy.
   This removes 825 of 1,026 speeches. The 201 kept speeches have 62.01
   target sentences per file against 17.89 for those removed (Table 2).
2. **Keyword dictionary.** A sentence is kept if it contains at least one
   word from panel A1 or B1 of the Gorodnichenko et al. (2021) dictionary,
   for example *inflation*, *interest rate*, *employment*, *growth*.

After both filters: 20,618 MM + 5,086 PC + 12,465 SP = **38,169 sentences**.
Fed sentences are long: 31.6 to 37.6 words on average after filtering.

### M3. Sampling and annotation

From each file, 5 sentences are drawn at random, or all of them if a file has
fewer than 5. This gives 1,070 MM (214 × 5), 315 PC (63 × 5) and 994 SP
(some of the 201 files had fewer than 5): **2,379 sentences**. Two annotators
label each sentence hawkish, dovish or neutral using an annotation guide built
on categories such as economic status, Fed expectations, money supply and
labour (paper, Appendix C). Disagreements are settled by the guide. Agreement
after splitting is 89.04% (MM), 95.03% (PC), 91.13% (SP), 90.68% overall.

### M4. Sentence splitting

A sentence is split at *but*, *however*, *even though*, *although*, *while*
or a semicolon, and the split is kept only if every part contains a
dictionary keyword. This adds 101 sentences (2,379 → 2,480). Each dataset
therefore exists in two versions, plain and split (-S); together with the
three sources and their union (Combined) that gives eight datasets.

### M5. Model and training

RoBERTa-large (24 layers, 16 heads per layer, hidden size 1,024) is loaded
from Hugging Face with no extra pre-training. A classification head on the
first token outputs three logits. Training minimises cross-entropy
(Appendix D5) with the gradient flowing through all layers.

Protocol (Appendix D7):
- Split 80/20 into train and test, then the train part 80/20 into train and
  validation: 64/16/20.
- Grid: learning rate ∈ {1e-4, 1e-5, 1e-6, 1e-7} × batch size ∈ {32, 16, 8, 4}.
- Seeds 5768, 78516, 944601. The best setting is chosen on validation F1;
  the reported number is the mean test weighted F1 over the three seeds
  (Appendix D8).
- Hardware: one NVIDIA RTX A6000.

We use the results the authors report; the thesis does not retrain the
models (agreed with our supervisor).

### M6. Model results

RoBERTa-large is the best model on seven of the eight datasets (Table 5).
Combined: 0.7171 (sd 0.0164). Combined-S: 0.7113. The exception is PC-S,
where RoBERTa-base scores 0.5527 against 0.5346. Press conferences are the
hardest source in every model, because they have the fewest labelled
sentences (322). Splitting helps on MM and PC more than on SP, and helps
base-size models more than large ones.

Two checks support using RoBERTa-large for the market tests:

- **Time split** (paper, Appendix D): trained on 1996–2019, tested on
  2020–2022, Combined-S F1 = 0.7114. So the model does not rely on future
  knowledge (no look-ahead bias).
- **Transfer** (Appendix B): trained on MM+PC only, it still scores 0.6625 on
  speeches (vs 0.7169 when trained on speeches).

### M7. The hawkishness score

RoBERTa-large fine-tuned on Combined labels every filtered sentence. For each
document $i$:

$$M_i=\frac{H_i-D_i}{T_i}$$

where $H_i$, $D_i$ and $T_i$ are the hawkish, dovish and total filtered
sentences. $M_i\in[-1,1]$ (Appendix D9). The authors release $M_i$ for every
document; we use these released files.

### M8. Score and inflation (our recompute of Table 6)

For each set of minutes we take the first monthly CPI reading dated on or
after its release date, as year-on-year % change (FRED series CPIAUCSL, the
paper's own file; PPI is FRED's PPIACO). Pearson's $r$ and its two-sided
p-value (Appendix D10) are computed on the full sample and on each chair's
meetings: Greenspan (meetings 1–81), Bernanke (82–145), Yellen (146–177),
Powell (178–214).

Result (`analysis/recompute.py`): CPI $r$ = 0.5408, 0.4547, 0.5074, 0.5476,
0.8147; PPI $r$ = 0.4508, 0.4228, 0.4002, 0.5722, 0.7070. All agree with the
paper's Table 6 to two decimals, and the p-values match.

### M9. The trading test (our recompute of Figure 2)

Inputs: the press-conference score and QQQ's dividend-adjusted daily close
from Yahoo Finance. For press conference $k$, $P_k$ is the close on that day
and $r_k=P_{k+1}/P_k-1$. Position $p_k=+1$ if $M_k\le0$, $-1$ if $M_k>0$.
Portfolio $V_K=100\prod_k(1+p_kr_k)$; benchmark with $p_k=+1$ throughout
(Appendix D11).

Result: strategy $673.29, buy and hold $509.89, over 60 periods from
27 April 2011 to 21 September 2022, matching the paper exactly.

What we add:

1. **Units.** The paper's "673.29%" is the value of $100, a 573.29% return.
2. **The edge is concentrated.** On 15 December 2021 the strategy stood at
   $509.60 against $709.53. Six consecutive hawkish shorts during the 2022
   tightening turned this into $673.29 against $509.89.
3. **Hit rate.** Longs were right 38 of 44 times (QQQ rose in a bull market);
   shorts 7 of 16.
4. **A data gap.** The emergency press conference of Sunday 15 March 2020 has
   no closing price. In the paper's code the missing value removes both
   neighbouring periods, so both portfolios sit in cash from 3 March to
   29 April 2020. Using the close of the next trading day instead gives
   $1,040.21 against $534.20. The ranking holds, but the size of the gap
   depends on a few periods.

Limits: no transaction or short-borrowing costs, one asset, 60 decisions, no
risk measures (Sharpe ratio, drawdown).

---

## Q&A prep

**Q: Did you train the models yourselves?**
We report the paper's training results; our supervisor agreed that retraining
is outside the scope. What we rebuilt ourselves is the market analysis: the
inflation correlations and the trade, from the paper's released scores. Both
match to the decimal, and the trade analysis found three things the paper does
not report.

**Q: Why RoBERTa and not BERT?**
Same architecture, but RoBERTa is pre-trained longer, on more data, with
dynamic masking and without next-sentence prediction. On this task
RoBERTa-base (0.68) already beats BERT-large (0.66).

**Q: Why is ChatGPT worse than a fine-tuned model?**
It was used zero-shot: no labelled examples, temperature 0. It does not know
the annotators' definition of hawkish and neutral. Fine-tuning learns that
definition from 2,480 examples.

**Q: Why divide by √d_k?**
With $d_k=64$ independent terms of variance 1, a dot product has variance 64,
standard deviation 8. Scores that big push the softmax to one-hot and its
gradient to zero. Dividing by 8 brings the variance back to 1 (Appendix D2).

**Q: Why weighted F1 and not accuracy?**
Neutral is the biggest class. Accuracy rewards leaning neutral. Weighted F1
checks precision and recall for each label, weighted by its share (Appendix D8).

**Q: Is 0.72 good?**
The annotators themselves agree on about 91% of sentences, so the task is
hard even for people. 0.72 is 0.22 above the dictionary and 0.13 above ChatGPT.

**Q: Could the model see the future (look-ahead bias)?**
The authors trained only on 1996–2019 and tested on 2020–2022. F1 was 0.7114,
the same as the random split.

**Q: Why does the correlation rise from Greenspan to Powell?**
The paper's reading: the Fed communicates more clearly, with press
conferences from 2011 and forward guidance. Our caution: the Powell era
includes the 2021–22 inflation surge, a large single swing that raises $r$.
37 meetings is a small sample.

**Q: Correlation with the *next* CPI: is that a forecast?**
No. CPI is persistent: next month's inflation is close to this month's, which
the Fed already sees. So the score may be describing inflation the Fed already
knows. A forecast test would control for current inflation.

**Q: How did you pair minutes with CPI?**
For each minutes release, the first monthly CPI observation dated on or after
the release date, year-on-year change. This is exactly the paper's code, and it
reproduces their numbers.

**Q: Why press conferences for the trade and not minutes?**
Minutes come out about three weeks after the meeting (21 days on average
under Bernanke, Yellen and Powell). Press conferences are live, so trading at
that day's close uses only public information.

**Q: Is $673 vs $510 a real trading edge?**
It is evidence that tone carries information, not a strategy. The whole edge
comes from 2022; shorts were right 7 of 16 times; there are no costs; and
fixing one missing price changes the result from $673 to $1,040. A real test
would add costs, risk measures and more assets.

**Q: What would shorting cost?**
Little. The position changes only 6 times in 60 periods (shorts come in
runs: 2011, 2017, 2018, and 10 in a row from June 2021), so only 14 units of
value are traded. At 10 basis points per unit the strategy ends at $663.92
instead of $673.29. QQQ is cheap to borrow. The paper does not model costs.

**Q: What does $M_i = 0$ mean, and why is it "long"?**
Equal hawkish and dovish sentences. The paper's code goes long when
$M_i\le0$, so a tie counts as dovish.

**Q: What is your contribution beyond the paper?**
(1) An independent recompute of Table 6 and Figure 2 from released data, both
exact. (2) The unit correction: $100 → $673, a 573% return. (3) The
concentration of the edge in 2022, the 7/16 short hit rate, and the 2020 data
gap with its corrected result of $1,040.
