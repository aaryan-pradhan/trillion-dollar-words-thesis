# Suhani Singh: deck script, method, Q&A

Part of the joint presentation on *Trillion Dollar Words* (Shah, Paturi and
Chava, ACL 2023). Suhani presents the baselines (dictionary rules, LSTM and
Bi-LSTM, ChatGPT, FinBERT sentiment), RoBERTa-base and the Treasury yield
regression. Aaryan presents the data pipeline, RoBERTa-large, the score, the
inflation correlations and the QQQ trade.

Rules for this file:

- Every number comes from [numbers.md](numbers.md).
- The OLS derivation is in [../thesis/appendix.tex](../thesis/appendix.tex), section D12.
- Example sentences marked *our example* are written by us to illustrate a rule. They are not Fed quotes.

Target length: about 10 minutes for the 15 main slides. Backup slides B1–B4 come up only if asked.

---

## Deck script

### 1. Title (15 s)

**Headline:** How hard is it to read the Fed?

**On slide:** *Trillion Dollar Words: baselines, RoBERTa-base and the bond market.*
Suhani Singh · VGSOM, IIT Kharagpur · with Aaryan Pradhan.
Paper: Shah, Paturi & Chava, ACL 2023.

**Speaker notes:** "Our thesis asks whether a machine can read the tone of
the US Federal Reserve, and whether that tone lines up with markets. I will
show how simpler methods do, why a mid-sized transformer does well, and what
the tone does to bond yields."

---

### 2. The hook (35 s)

**Headline:** 8 minutes. $3 trillion.

**On slide:** 26 August 2022: Powell speaks for 8 minutes at Jackson Hole.
US stocks lose almost **$3 trillion** that day and more than **$6 trillion** over three days.

**Speaker notes:** "Powell's Jackson Hole speech lasted eight minutes and
changed no rates. Stocks lost three trillion dollars that day. The Fed moves
markets with words, so it is worth measuring the words."

---

### 3. The task (40 s)

**Headline:** Hawkish, dovish, neutral

**On slide:**
- **Hawkish**: points to tighter policy (higher rates). **Dovish**: points to easier policy. **Neutral**: neither.
- 2,480 hand-labelled sentences from minutes, press conferences and speeches, 1996–2022 (Aaryan's pipeline).
- Score: weighted F1, from 0 to 1. Mean of three random seeds.

**Speaker notes:** "Each sentence gets one of three labels. Aaryan built the
dataset: about 2,500 sentences labelled by two people. Every model I show is
scored with weighted F1 on the same held-out test sentences, averaged over
three random splits."

---

### 4. Why not plain sentiment? (40 s)

**Headline:** "Increase" is good news and bad news

**On slide:**
- "Employment **increased**" → good news for the economy.
- "Inflation **increased**" → bad news for the economy.
- Sentiment models call both positive. Neither tells you which way rates will go.
- FinBERT's sentiment model, mapped positive→dovish, negative→hawkish: **0.43** weighted F1.

**Visual:** One word, "increase", with two arrows: to *employment* and to *inflation*, each tagged "positive" by a sentiment model.

**Speaker notes:** "Why not use a sentiment model off the shelf? Because
monetary tone is not positive versus negative. The same word, *increase*,
means different things next to employment and next to inflation. When the
authors used FinBERT's sentiment model as a hawk-dove classifier, it scored
0.43, below even the dictionary rules at 0.50."

---

### 5. Baseline 1: the dictionary (50 s)

**Headline:** Rules from economists

**On slide:**

$$\text{Dovish}=(A_1\wedge A_2)\vee(B_1\wedge B_2)\qquad
\text{Hawkish}=(A_1\wedge B_2)\vee(A_2\wedge B_1)$$

*If the sentence has a word from list A1 and from list A2, call it dovish; and so on. A negation word ("did not", "won't") flips the label.*

| List | Examples |
|---|---|
| A1 | inflation, interest rate, price, employment |
| A2 | cut, decline, low, slow, pause |
| B1 | unemployment, growth, demand, monetary policy |
| B2 | ease, rise, increase, strong, high |

*Our example:* "**Inflation** continues to **rise**." → A1 + B2 → hawkish. ✓

**Speaker notes:** "The first baseline is the dictionary of Gorodnichenko and
co-authors. A sentence is dovish if it pairs a price word with a falling word,
or a growth word with a rising word. Hawkish is the opposite pairing. A
negation flips it. Transparent and cheap, but it scores 0.50. It cannot tell
which noun a verb belongs to, and when a sentence matches both patterns it has
no way to choose."

---

### 6. Baseline 2: LSTM and Bi-LSTM (50 s)

**Headline:** Reading left to right, with memory

**On slide:**

$$c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\qquad h_t=o_t\odot\tanh(c_t)$$

*A running memory $c_t$: at each word, a forget gate decides what to drop, an input gate what to add. The Bi-LSTM reads the sentence both ways.*

- Vocabulary of 2,000 words; one layer; about 32,000 parameters.
- Combined F1: LSTM **0.49**, Bi-LSTM **0.54**. Press conferences: 0.34 and 0.33.

**Visual:** A chain of small boxes over the words of a sentence, a line running through them (the memory).

**Speaker notes:** "The second baseline is a recurrent network that reads one
word at a time and keeps a memory. Gates in the 0-to-1 range decide what to
forget and what to add. It is small, about 32,000 parameters, and learns from
our 2,500 sentences only. That is too little data to learn English from
scratch: it does no better than the dictionary, and on press conferences it
falls to about 0.33."

---

### 7. Baseline 3: ChatGPT, zero-shot (45 s)

**Headline:** A big model with no examples

**On slide:**
- gpt-3.5-turbo, temperature 0, May 2023. No training examples, only a prompt.
- Prompt (shortened): *act as an expert sentence classifier; label HAWKISH for tightening, DOVISH for easing, NEUTRAL otherwise.*
- Combined F1: **0.59**. Better than the dictionary and LSTMs; worse than every fine-tuned transformer.

**Speaker notes:** "Third, ChatGPT with no examples, just instructions.
Temperature zero so it is repeatable. It reaches 0.59: it knows what hawkish
means in general, but not where these annotators draw the line between
hawkish and neutral. Even the smallest fine-tuned transformer beats it."

---

### 8. RoBERTa-base (50 s)

**Headline:** Pre-train on the world, fine-tune on the Fed

**On slide:**
- Pre-trained on general English text to fill in masked words; then fine-tuned on our 2,480 labels.
- 12 layers, 12 heads, about 125 million parameters (RoBERTa-large: 24 layers, about 355 million).
- Combined F1 **0.68**; after splitting **0.70**. Best base-size model on 7 of 8 datasets.
- Beats RoBERTa-large on split press conferences: **0.55** vs 0.53.

**Visual:** Two stacks of layers side by side: 12 (base, lavender) and 24 (large, ink).

**Speaker notes:** "My model is RoBERTa-base. It first learns English by
filling in masked words in a huge general corpus, so it arrives already
understanding grammar and context. Then it is fine-tuned on our labels. With a
third of the parameters of RoBERTa-large it gets 0.68, rising to 0.70 on the
split data, and is the best of the five base-size models almost everywhere."

---

### 9. The scoreboard (45 s)

**Headline:** Context beats keywords

**On slide:** Horizontal bars, Combined weighted F1:
Rule-based 0.50 · LSTM 0.49 · Bi-LSTM 0.54 · ChatGPT 0.59 · BERT-base 0.63 · FinBERT 0.63 · BERT-large 0.66 · FLANG-RoBERTa 0.66 · **RoBERTa-base 0.68** · RoBERTa-large 0.72

**Visual:** `.hbars`, RoBERTa-base highlighted in lavender, RoBERTa-large in ink.

**Speaker notes:** "Put together: methods that look at words alone sit near
0.5. A large general model without training sits near 0.6. Pre-trained and
fine-tuned transformers reach 0.63 to 0.72. RoBERTa-base gets 94% of
RoBERTa-large's score, and RoBERTa-large is the best overall, as Aaryan
showed."

---

### 10. What helps and what is hard (35 s)

**Headline:** Splitting helps small models; press conferences are hard

**On slide:**
- Splitting at *but / however*: RoBERTa-base 0.6755 → **0.6981**; RoBERTa-large 0.7171 → 0.7113.
- Press conferences are the hardest source for every model (only 322 labelled sentences): best F1 0.55.
- Results are stable: RoBERTa-base Combined-S standard deviation 0.0097 across seeds.

**Speaker notes:** "Two patterns. Splitting long sentences helps the base
model by about two points, but not the large one, which can already handle
the mixed signal. And press conferences are hardest for everyone: spoken
language, and the smallest dataset."

---

### 11. From sentences to a score (30 s)

**Headline:** One number per document

**On slide:**

$$M_i=\frac{H_i-D_i}{T_i}\in[-1,1]$$

*Hawkish sentences minus dovish ones, over all sentences. RoBERTa-large labels every sentence.*

**Speaker notes:** "To link text to markets, the best model labels every
filtered sentence, and each document gets one score: hawkish minus dovish over
total. Aaryan showed this score tracks inflation. I test it against bond
yields."

---

### 12. The bond test (50 s)

**Headline:** Does hawkish talk come with higher yields?

**On slide:**

$$\text{Yield}_{t,T}=\alpha_T+\beta_T\,M_t+\varepsilon_{t,T}
\qquad\hat\beta=(X^\top X)^{-1}X^\top y$$

*For each document, take the Treasury yield on its release day. Fit the straight line that best explains the yield from the score. $\beta$ says how much higher the yield is when the score is one unit higher.*

- Maturities $T$: 3 months, 1 year, 10 years. Yields from the US Treasury.
- Run separately for minutes, speeches and press conferences. → Appendix D12

**Visual:** Scatter of score (x) against yield (y), one fitted line. (Illustrative shape; we have not refitted the data.)

**Speaker notes:** "The Fed sets short rates directly, and markets price
longer rates from its expected path. So a hawkish tone should come with higher
yields. The test is ordinary least squares: yield on the day of the release,
explained by the score. The estimate comes from the normal equations, derived
in D12."

---

### 13. Results (50 s)

**Headline:** The 1-year yield reacts most

**On slide:** β, percentage points of yield per unit of score:

| Source | 3 months | 1 year | 10 years |
|---|---|---|---|
| Minutes (1996–2022) | 4.91*** | **5.23***** | 3.12*** |
| Speeches (1996–2022) | 1.69** | **2.21***** | 1.79*** |
| Press conf. (2011–2022) | 1.27** | **1.97***** | 1.10** |

*** significant at 1%, ** at 5%.

**Visual:** Grouped bars by source, the 1-year bar in ink in each group.

**Speaker notes:** "Every coefficient is positive and significant. In every
source the one-year yield reacts most. That fits the economics: three-month
yields are pinned to today's rate, ten-year yields mix in long-run growth and
inflation, but the one-year yield is the market's bet on the Fed's next moves.
Minutes have the largest betas, which fits them being the most detailed
account of policy."

---

### 14. Reading β (40 s)

**Headline:** +0.1 in tone ≈ +52 basis points

**On slide:**
$$\Delta\text{Yield}_{1y}=\hat\beta\cdot\Delta M=5.23\times0.1=0.52\ \text{pp}$$
*If the minutes become more hawkish by 0.1, for example from 0.0 to 0.1, the 1-year yield is on average about half a percentage point higher.*

- Association, not cause: yields and tone both follow the economy.
- Yields are persistent over time, so standard errors may be too small (Appendix D12, caveat).

**Speaker notes:** "To read the coefficient: a 0.1 rise in the minutes score
goes with a one-year yield about 52 basis points higher. That is large. Two
cautions: this does not show the words cause the yields, since both respond to
the economy, and yields are persistent, which can overstate significance."

---

### 15. Conclusion (35 s)

**Headline:** Fed tone is measurable and it matters

**On slide:**
- Keywords (0.50) and zero-shot ChatGPT (0.59) are not enough; fine-tuned RoBERTa reads tone at 0.68–0.72.
- RoBERTa-base: 94% of the large model's score at a third of the size.
- The score lines up with inflation (Aaryan), Treasury yields, and stock returns.
- Limits: three text sources, text only, association not causation.

**Speaker notes:** "To close: reading the Fed needs context, which
dictionaries, small recurrent nets and zero-shot ChatGPT lack. A fine-tuned
RoBERTa gets it, and even the base model is close to the best. The tone it
measures lines up with inflation, bond yields and stock returns. Thank you."

---

**Total main deck:** 15 + 35 + 40 + 40 + 50 + 50 + 45 + 50 + 45 + 35 + 30 + 50 + 50 + 40 + 35 = **590 s ≈ 10 min.**

### Backup slides

- **B1. Full Table 5:** all models, all eight datasets, with standard deviations.
- **B2. Full Table 7:** α and β for all sources and maturities.
- **B3. The full dictionary:** Table 1, panels A1–C.
- **B4. FinBERT sentiment by dataset:** Table 8 (Combined 0.4254, Combined-S 0.4304).

---

## Method in detail

This section is the thesis text for Suhani's chapters.

### S1. Evaluation setup

All models use the same data splits: 80% train and 20% test, then 80/20 on
the train part for validation (64/16/20). Seeds 5768, 78516 and 944601. The
metric is weighted F1: per-label F1 weighted by the label's share of the test
set (Appendix D8). Results are the mean over the three seeds.

### S2. Rule-based classifier

From Gorodnichenko et al. (2021), using the Table 1 dictionary. A sentence is
dovish if it has words from A1 and A2, or from B1 and B2. Otherwise it is
hawkish if it has words from A1 and B2, or from A2 and B1. A word from panel C
(negations such as *did not*, *won't*) reverses the label. A sentence that
matches no pattern is neutral. Applied to the 20% test sets.
Combined F1: 0.4966 (Combined-S 0.5165).

Weaknesses: the rule cannot attach a verb to the right noun; a sentence that
matches both patterns gets the dovish label because that test comes first;
negation is a fixed list.

### S3. LSTM and Bi-LSTM

Text is lower-cased, punctuation removed, and split into words. A vocabulary
of the 2,000 most frequent training words covers over 99% of MM and PC words
and about 91% of SP words; other words map to a placeholder. Sentences are
padded to the longest training sentence, with masking on the padding. One
recurrent layer (LSTM 32,379 parameters; Bi-LSTM 32,735) with dropout; epochs
{10, 20, 30} × batch {4, 8, 16, 32}; TensorFlow.

The LSTM cell (one step):

$$f_t=\sigma(W_f[h_{t-1},x_t]+b_f),\quad i_t=\sigma(W_i[h_{t-1},x_t]+b_i),\quad o_t=\sigma(W_o[h_{t-1},x_t]+b_o)$$
$$\tilde c_t=\tanh(W_c[h_{t-1},x_t]+b_c),\quad c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\quad h_t=o_t\odot\tanh(c_t)$$

$\sigma$ squashes to (0, 1), so each gate is a soft switch. The additive
update of $c_t$ lets information survive many steps. Combined F1: LSTM 0.4917,
Bi-LSTM 0.5387. On press conferences: 0.3373 and 0.3321.

### S4. ChatGPT zero-shot

Model gpt-3.5-turbo, temperature 0.0, at most 1,000 output tokens, called on
3–4 May 2023. The prompt asks the model to act as an expert classifier and
label each FOMC sentence HAWKISH (tightening), DOVISH (easing) or NEUTRAL,
with a short explanation. No examples are given. Combined F1: 0.5872.

### S5. FinBERT sentiment as a stance classifier

FinBERT's sentiment model is used with positive→dovish, negative→hawkish,
neutral→neutral, with no fine-tuning (paper, Appendix A). Combined F1:
0.4254. This shows that financial sentiment and monetary stance are different
tasks.

### S6. RoBERTa-base

RoBERTa (Liu et al., 2019) is BERT's architecture pre-trained longer, on more
text, with dynamic masking and without next-sentence prediction. The base
model has 12 layers, 12 attention heads and about 125 million parameters. It
is loaded from Hugging Face without further pre-training and fine-tuned with
cross-entropy (Appendix D5), using the same grid as all transformers: learning
rates {1e-4, 1e-5, 1e-6, 1e-7} × batch sizes {32, 16, 8, 4}.

Results (Table 5): Combined 0.6755, Combined-S 0.6981. It is the best of the
five base-size models on every dataset except MM-S, where FLANG-RoBERTa-base
scores 0.6854 against 0.6752. On PC-S it beats RoBERTa-large (0.5527 vs
0.5346). Sentence splitting raises its Combined score by 0.023, while
RoBERTa-large drops by 0.006.

Note: the paper's text says FLANG-RoBERTa is best "on PC", but its own
Table 5 shows RoBERTa-base higher there (0.5371 vs 0.4995). We follow the table.

We use the results the authors report; the thesis does not retrain the
models (agreed with our supervisor).

### S7. Treasury yield regression

Daily yields for 3-month, 1-year and 10-year Treasuries come from the US
Department of the Treasury. For each document released on day $t$:

$$\text{Yield}_{t,T}=\alpha_T+\beta_T M_t+\varepsilon_{t,T}$$

estimated by ordinary least squares (Appendix D12), separately for each source
and maturity: 9 regressions.

Results (Table 7): every β is positive and significant at 5% or better.
Minutes: 4.91, 5.23, 3.12 (3 months, 1 year, 10 years). Speeches: 1.69, 2.21,
1.79. Press conferences: 1.27, 1.97, 1.10. The 1-year maturity has the largest
β in every source. Press conferences start in 2011 and cover years of near-zero
rates, which explains the low constant (α = 0.76 at 3 months).

Interpretation: a 0.1 increase in the minutes score goes with a 1-year yield
0.523 percentage points higher.

Limits: no control variables; yields and the score are both persistent time
series, so the errors are likely autocorrelated and the stars may overstate
significance; association, not causation. We report the paper's estimates;
refitting them with Treasury data is possible future work.

Note: the paper's text says the regressions use "meeting minutes, speeches,
and testimonies", but Table 7 reports press conferences. We follow the table.

---

## Q&A prep

**Q: Why does the dictionary do so badly?**
It sees words, not structure. It cannot tell which noun a verb refers to, and
the A/B lists were built for a different purpose. It also never learns from
the labels.

**Q: Why is the LSTM no better than the dictionary?**
It learns language from 2,480 sentences only, with 2,000 words. Transformers
arrive pre-trained on billions of words. On press conferences (322 sentences)
the LSTM falls to about 0.33.

**Q: Why not give ChatGPT a few examples (few-shot)?**
The paper tests zero-shot only. A few examples would probably help, because
the main gap is where the annotators draw the hawkish/neutral line. That is
future work.

**Q: Why RoBERTa-base and not FinBERT, which is finance-specific?**
On this task RoBERTa-base wins: 0.68 vs 0.63 Combined. FinBERT was trained for
sentiment, and stance is a different task. RoBERTa's longer, larger
pre-training matters more here than finance vocabulary.

**Q: Base vs large: which would you deploy?**
Large is about 4 points better (0.72 vs 0.68). Base is about a third of the
size and faster. For a daily signal either is cheap; for scoring large volumes
of text in real time, base is the practical choice.

**Q: Why is the 1-year yield most sensitive?**
The 3-month yield is tied to the current policy rate. The 10-year yield
reflects long-run growth and inflation. The 1-year yield is mainly the
market's expectation of the Fed's next few moves, which is exactly what the
tone signals.

**Q: Isn't this regression spurious? Both series trend.**
That is the main risk. The paper uses plain OLS with no controls or
correction for autocorrelation. The betas show association. A stronger test
would use changes in yields around release days, or Newey–West standard errors.

**Q: Why are the press-conference betas smaller?**
They cover 2011–2022, when rates were near zero for years, so yields moved
little. Also the paper's Table 7 constant for press conferences is low
(0.76 at 3 months).

**Q: How do you read β = 5.23?**
A score one unit higher goes with a yield 5.23 percentage points higher. The
score moves in tenths, so: +0.1 in score, about +0.52 percentage points on the
1-year yield.

**Q: Did you recompute the Treasury results?**
No: we report the paper's estimates. Aaryan recomputed the inflation and
trading results, and both match the paper exactly, which gives us confidence
in the released scores. Refitting Table 7 with Treasury data is a natural next
step.
