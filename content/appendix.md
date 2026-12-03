# Appendix: derivations

Every equation on a slide is derived here, one step at a time.
Each step gives its reason on the right, after the `⟵`.
Assumptions are named before they are used, as **A1, A2, …** in each section.

Sections D1–D7 belong to Aaryan's part; D8 belongs to Suhani's part.

---

## D1. Scaled dot-product attention

**Slide equation**

$$\text{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

**Plain English.** Each word asks a question (its query), every word offers a
label (its key) and a content (its value). A word's new meaning is the average
of all contents, weighted by how well each label answers its question.

**Setting.** A sentence has $n$ tokens. Token $i$ enters the layer as a row
vector $x_i\in\mathbb{R}^{d}$. In RoBERTa-large $d=1024$, there are 16 heads,
and each head works in $d_k=d/16=64$ dimensions.

1. $q_i = x_i W_Q,\quad k_j = x_j W_K,\quad v_j = x_j W_V$, with
   $W_Q,W_K,W_V\in\mathbb{R}^{d\times d_k}$. ⟵ definition; the three matrices are learned.
2. Stack the rows: $Q=XW_Q$, $K=XW_K$, $V=XW_V$, each $n\times d_k$. ⟵ step 1 for all $i$ at once.
3. The match between token $i$ and token $j$ is $s_{ij}=q_i\cdot k_j=\sum_{m=1}^{d_k} q_{im}k_{jm}$.
   ⟵ the dot product is large when the two vectors point the same way.
4. In matrix form, $S=QK^\top$, an $n\times n$ table of matches. ⟵ entry $(i,j)$ of $QK^\top$ is row $i$ of $Q$ times column $j$ of $K^\top$, which is step 3.

*Why divide by $\sqrt{d_k}$.*

- **A1.** At initialisation the components $q_{im}$ and $k_{jm}$ are independent, with mean 0 and variance 1.

5. $\mathbb{E}[q_{im}k_{jm}]=\mathbb{E}[q_{im}]\,\mathbb{E}[k_{jm}]=0$. ⟵ A1, independence.
6. $\operatorname{Var}(q_{im}k_{jm})=\mathbb{E}[q_{im}^2]\,\mathbb{E}[k_{jm}^2]-0^2=1\cdot1=1$. ⟵ A1; $\mathbb{E}[x^2]=\operatorname{Var}(x)+\mathbb{E}[x]^2=1$.
7. $\operatorname{Var}(s_{ij})=\sum_{m=1}^{d_k}\operatorname{Var}(q_{im}k_{jm})=d_k$. ⟵ step 3; the $d_k$ terms are independent (A1), so variances add.
8. So $s_{ij}$ has standard deviation $\sqrt{d_k}=8$. ⟵ step 7 with $d_k=64$.
9. $\operatorname{Var}\!\left(s_{ij}/\sqrt{d_k}\right)=d_k/d_k=1$. ⟵ $\operatorname{Var}(cX)=c^2\operatorname{Var}(X)$ with $c=1/\sqrt{d_k}$.
10. Without the division, scores of size ±8 to ±16 enter the softmax. The softmax then gives almost all weight to one token, and its gradient is close to 0 (see D2, step 6). Learning stalls. ⟵ steps 8 and D2.

*Turning matches into weights.*

11. $a_{ij}=\dfrac{\exp(s_{ij}/\sqrt{d_k})}{\sum_{l=1}^{n}\exp(s_{il}/\sqrt{d_k})}$. ⟵ softmax over row $i$ (defined in D2).
12. $a_{ij}>0$ and $\sum_j a_{ij}=1$. ⟵ $\exp>0$; numerator summed over $j$ equals the denominator.
13. New vector for token $i$: $z_i=\sum_{j=1}^{n}a_{ij}v_j$. ⟵ a weighted average of values, weights from step 11.
14. In matrix form $Z=AV=\operatorname{softmax}(QK^\top/\sqrt{d_k})\,V$. ⟵ steps 4, 11 and 13. ∎

**Why it matters for Fed text.** In *"inflation remains elevated, so further
increases may be appropriate"*, the word "increases" can attend to
"inflation" and become hawkish. A dictionary that looks at words one at a
time cannot do this.

**What happens after attention.** RoBERTa-large stacks 24 such layers
(16 heads each). The vector of the first token `<s>` from the last layer goes
into a small head that outputs three numbers $z=(z_D,z_H,z_N)$, one per label.

---

## D2. Softmax and cross-entropy loss

**Slide equations**

$$p_c=\frac{e^{z_c}}{\sum_{c'}e^{z_{c'}}}\qquad
\mathcal{L}=-\sum_{c}y_c\log p_c=-\log p_{\text{true}}\qquad
\frac{\partial\mathcal{L}}{\partial z_c}=p_c-y_c$$

**Plain English.** The model turns three raw scores into three probabilities.
The loss is large when it gives low probability to the right label. The push
on each score is simply "what you predicted minus what was true".

- **A1.** Labels are one-hot: $y_c=1$ for the true class, 0 otherwise, so $\sum_c y_c=1$.
- **A2.** Classes $c\in\{D,H,N\}$ (dovish, hawkish, neutral).

1. $p_c=e^{z_c}/S$ with $S=\sum_{c'}e^{z_{c'}}$. ⟵ definition of softmax.
2. $p_c\in(0,1)$ and $\sum_c p_c=1$. ⟵ every term positive; numerators sum to $S$.
3. $\mathcal{L}=-\sum_c y_c\log p_c$. ⟵ definition of cross-entropy.
4. $\mathcal{L}=-\log p_t$, where $t$ is the true class. ⟵ A1: only one $y_c$ is non-zero.
5. $\log p_c = z_c-\log S$. ⟵ log of step 1.
6. $\dfrac{\partial p_c}{\partial z_k}=p_c(\delta_{ck}-p_k)$, where $\delta_{ck}=1$ if $c=k$ else 0.
   ⟵ quotient rule on step 1: $\partial S/\partial z_k=e^{z_k}$.
   (When one $p_c$ is near 1, every $p_c(\delta_{ck}-p_k)$ is near 0: this is why D1 step 10 stalls.)
7. $\dfrac{\partial \log S}{\partial z_k}=\dfrac{e^{z_k}}{S}=p_k$. ⟵ chain rule, step 1.
8. $\mathcal{L}=-\sum_c y_c(z_c-\log S)=-\sum_c y_c z_c+\log S\sum_c y_c=-\sum_c y_c z_c+\log S$. ⟵ steps 3, 5 and A1.
9. $\dfrac{\partial\mathcal{L}}{\partial z_k}=-y_k+p_k$. ⟵ differentiate step 8 term by term, using step 7. ∎

**Worked number.** A hawkish sentence ($y=(0,1,0)$) with scores $z=(0.2,\,1.5,\,0.1)$:

- $e^{z}=(1.221,\;4.482,\;1.105)$, $S=6.808$. ⟵ step 1.
- $p=(0.179,\;0.658,\;0.162)$. ⟵ divide by $S$.
- $\mathcal{L}=-\log 0.658=0.418$. ⟵ step 4.
- Gradient $p-y=(0.179,\;-0.342,\;0.162)$. ⟵ step 9. Gradient descent moves
  $z_H$ up and $z_D$, $z_N$ down.

**Training loop (no maths needed on the slide).** The gradient flows back
through all 24 layers by the chain rule. The optimiser updates every weight by
$w\leftarrow w-\eta\,\partial\mathcal{L}/\partial w$ (in practice Adam, a
scaled version of this step). $\eta$ is the learning rate from the grid search (D3).

---

## D3. Grid search, seeds, and the reported number

**Slide equations**

$$(\eta^*,b^*)=\arg\max_{\eta\in\{10^{-4},\dots,10^{-7}\},\;b\in\{32,16,8,4\}}\;\mathrm{F1}_{\text{val}}(\eta,b)
\qquad \overline{\mathrm{F1}}=\tfrac13\sum_{s=1}^{3}\mathrm{F1}_{\text{test}}^{(s)}$$

**Plain English.** Try 16 settings, keep the one that does best on data the
model did not train on, then report the test score averaged over three random
starts.

- **A1.** Validation and test sets never touch training.
- **A2.** The three seeds 5768, 78516, 944601 change the data split and the starting weights.

1. Data split: 80% train+val, 20% test; then 80/20 again. Shares: $0.8\times0.8=0.64$ train, $0.8\times0.2=0.16$ val, $0.2$ test. ⟵ arithmetic.
2. Settings: $4$ learning rates $\times\ 4$ batch sizes $=16$. ⟵ counting.
3. Runs: $16\times3$ seeds $=48$ per dataset. ⟵ counting.
4. Pick $(\eta^*,b^*)$ by validation F1 only. ⟵ A1: the test set stays unseen, so the score is honest.
5. Report mean and standard deviation of test F1 over the 3 seeds:
   $\overline{F}=\frac13\sum_s F^{(s)}$, $\;\text{sd}=\sqrt{\frac{1}{3-1}\sum_s (F^{(s)}-\overline F)^2}$. ⟵ definitions (sample sd).
6. A small sd means the result does not depend on luck of the split. RoBERTa-large Combined: $0.7171\pm0.0164$. ⟵ Table 5.

**Look-ahead check (Appendix D of the paper).** Train only on 1996–2019, test
on 2020–2022. Combined-S F1 $=0.7114$, almost the same as the random split
($0.7113$). So the model does not need to see the future to label the past,
and the score $M_i$ built in D5 has no look-ahead bias.

---

## D4. Weighted F1

**Slide equation**

$$\mathrm{F1}_w=\sum_{c\in\{D,H,N\}}\frac{n_c}{N}\cdot\frac{2P_cR_c}{P_c+R_c}$$

**Plain English.** For each label, F1 balances "when I said hawkish, was I
right?" (precision) and "of all hawkish sentences, how many did I find?"
(recall). Then average the three F1s, giving each label weight by how often it
appears.

- **A1.** $n_c$ is the number of test sentences whose true label is $c$; $N=\sum_c n_c$.

1. $P_c=\dfrac{TP_c}{TP_c+FP_c}$. ⟵ precision: true positives over everything predicted as $c$.
2. $R_c=\dfrac{TP_c}{TP_c+FN_c}$. ⟵ recall: true positives over everything truly $c$; note $TP_c+FN_c=n_c$.
3. $\mathrm{F1}_c=\dfrac{2}{1/P_c+1/R_c}=\dfrac{2P_cR_c}{P_c+R_c}$. ⟵ harmonic mean; multiply top and bottom by $P_cR_c$.
4. The harmonic mean is pulled toward the smaller of $P_c$, $R_c$. A model cannot score well by being good at only one. ⟵ e.g. $P=1,R=0.1$ gives $0.18$, not $0.55$.
5. $\mathrm{F1}_w=\sum_c \dfrac{n_c}{N}\mathrm{F1}_c$. ⟵ weights $n_c/N$ are non-negative and sum to 1, so $\mathrm{F1}_w\in[0,1]$. ∎

**Worked number.** 10 test sentences: 5 neutral, 3 hawkish, 2 dovish. Suppose
$\mathrm{F1}_N=0.8$, $\mathrm{F1}_H=0.6$, $\mathrm{F1}_D=0.5$.
$\mathrm{F1}_w=0.5(0.8)+0.3(0.6)+0.2(0.5)=0.40+0.18+0.10=0.68.$

**Why weighted, not plain accuracy.** Neutral is the largest class. Accuracy
would reward a model that leans neutral. Weighted F1 still checks precision
and recall on hawkish and dovish separately.

---

## D5. The hawkishness score $M_i$

**Slide equation**

$$M_i=\frac{H_i-D_i}{T_i}$$

**Plain English.** Take one Fed document. Count hawkish sentences, subtract
dovish ones, divide by all sentences. Positive means hawkish, negative means
dovish.

- **A1.** $H_i,D_i,N_i\ge0$ are counts of sentences labelled hawkish, dovish, neutral by RoBERTa-large in document $i$.
- **A2.** $T_i=H_i+D_i+N_i\ge1$.

1. $M_i=\dfrac{H_i}{T_i}-\dfrac{D_i}{T_i}=h_i-d_i$, where $h_i,d_i$ are the shares. ⟵ split the fraction.
2. $0\le h_i\le1$ and $0\le d_i\le1$. ⟵ A1, A2: a part is no larger than the whole.
3. Upper bound: $M_i\le h_i\le 1$, equal to 1 only if $h_i=1,d_i=0$. ⟵ step 1 and $d_i\ge0$.
4. Lower bound: $M_i\ge -d_i\ge -1$, equal to $-1$ only if $d_i=1,h_i=0$. ⟵ step 1 and $h_i\ge0$.
5. So $-1\le M_i\le1$. ⟵ steps 3, 4. ∎
6. Neutral sentences dilute the score: two documents with the same $H-D$ but more neutral text have a smaller $|M_i|$. ⟵ $T_i$ grows with $N_i$; numerator unchanged.

**Worked number.** Press conference of 15 June 2022 (Powell, 75 bp hike):
the released file gives $M=0.4853$. With, say, $T=100$ sentences that means
$H-D\approx49$: roughly half the sentences lean hawkish beyond the dovish ones.
(The file gives $M$, not the counts; the 100 is for illustration.)

---

## D6. Pearson correlation and its p-value

**Slide equation**

$$r=\frac{\sum_i (M_i-\bar M)(\pi_i-\bar\pi)}{\sqrt{\sum_i (M_i-\bar M)^2}\sqrt{\sum_i(\pi_i-\bar\pi)^2}}
\qquad t=\frac{r\sqrt{n-2}}{\sqrt{1-r^2}}$$

$\pi_i$ = year-on-year CPI (or PPI) inflation in the first monthly reading on or after the minutes' release.

**Plain English.** $r$ measures how closely the score and next inflation move
together, from −1 to +1. The t-statistic asks whether an $r$ this big could
come from chance.

- **A1.** Pairs $(M_i,\pi_i)$ are independent draws.
- **A2.** For the p-value: $(M,\pi)$ is jointly normal and the true correlation is 0 under the null.

*$r$ lies in $[-1,1]$.*

1. Let $u_i=M_i-\bar M$ and $w_i=\pi_i-\bar\pi$. Then $r=\dfrac{u\cdot w}{\|u\|\,\|w\|}$. ⟵ rewrite the sums as vectors.
2. $|u\cdot w|\le\|u\|\,\|w\|$. ⟵ Cauchy–Schwarz inequality.
3. So $-1\le r\le1$, equal to ±1 only if $w$ is a multiple of $u$ (an exact straight line). ⟵ divide step 2 by $\|u\|\|w\|$. ∎

*Link to a regression.*

4. Regress $\pi$ on $M$: slope $b=\dfrac{u\cdot w}{\|u\|^2}$. ⟵ D8, step 8.
5. $r=b\,\dfrac{\|u\|}{\|w\|}=b\,\dfrac{s_M}{s_\pi}$. ⟵ divide step 1 by step 4.
6. $r^2=1-\dfrac{\text{SSR}}{\|w\|^2}$: the share of the variance of $\pi$ explained by $M$. ⟵ standard identity for simple regression.

*The p-value.*

7. Under A1, A2 and $\rho=0$: $t=\dfrac{r\sqrt{n-2}}{\sqrt{1-r^2}}\sim t_{n-2}$. ⟵ $t$ is the regression slope over its standard error, written in terms of $r$.
8. p-value $=2\,P(T_{n-2}>|t|)$. ⟵ two-sided test.

**Worked number (our recompute, Powell era).** $n=37$ minutes, $r=0.8147$.

- $r^2=0.6637$, $1-r^2=0.3363$, $\sqrt{1-r^2}=0.5799$. ⟵ arithmetic.
- $\sqrt{n-2}=\sqrt{35}=5.916$. ⟵ arithmetic.
- $t=0.8147\times5.916/0.5799=8.31$. ⟵ step 7.
- With 35 degrees of freedom, $p\approx8\times10^{-10}$ (paper: $8.4\times10^{-10}$). ⟵ step 8.
- $r^2=0.66$: two-thirds of the swing in next CPI inflation lines up with the score. ⟵ step 6.

**What correlation does not say.** It is not causation and not a forecast
test. Inflation is persistent, so part of $r$ may be both series following the
same trend. We say "moves with", never "predicts".

---

## D7. The QQQ long/short portfolio

**Slide equations**

$$p_k=\begin{cases}+1 & M_k\le0\\-1 & M_k>0\end{cases}
\qquad V_K=V_0\prod_{k=1}^{K}(1+p_k r_k)
\qquad \text{Gap}=V_K^{\text{strat}}-V_K^{\text{B\&H}}$$

$r_k=\dfrac{P_{k+1}}{P_k}-1$, where $P_k$ is QQQ's adjusted close on press-conference day $k$.

**Plain English.** After each press conference, bet the whole pot on QQQ going
up if the Fed sounded dovish, down if it sounded hawkish. Hold until the next
press conference. Let it compound.

- **A1.** Trade at the close of the conference day. The score is public that day (press conferences are live).
- **A2.** No trading costs, no borrowing cost for the short, no interest on idle cash.
- **A3.** The whole portfolio value is reinvested each period (full compounding).
- **A4.** A short of size $V$ earns $-r_k V$ over the period.
- **A5.** Adjusted close includes dividends, so $r_k$ is a total return.

1. Long, one period: $V_{k}=V_{k-1}(1+r_k)$. ⟵ definition of return, A3.
2. Short, one period: $V_{k}=V_{k-1}(1-r_k)$. ⟵ A4.
3. Both cases: $V_k=V_{k-1}(1+p_kr_k)$ with $p_k\in\{+1,-1\}$. ⟵ steps 1, 2.
4. $V_K=V_0\prod_{k=1}^K(1+p_kr_k)$. ⟵ apply step 3 $K$ times (induction on $k$).
5. Buy and hold: $p_k=+1$ for all $k$, so $V_K^{\text{B\&H}}=V_0\prod_k(1+r_k)$. ⟵ step 4.
6. The ratio: $\dfrac{V_K^{\text{strat}}}{V_K^{\text{B\&H}}}=\prod_{k:\,p_k=-1}\dfrac{1-r_k}{1+r_k}$. ⟵ divide step 4 by step 5; long periods cancel.
7. A short period helps exactly when $\frac{1-r_k}{1+r_k}>1$, i.e. when $r_k<0$. ⟵ for $r_k>-1$, multiply out: $1-r_k>1+r_k\iff r_k<0$.
8. A wrong short costs more than a right one earns, for the same $|r|$: $\frac{1-0.1}{1+0.1}=0.818$ but $\frac{1+0.1}{1-0.1}=1.222$, and $0.818\times1.222=1$. Over two periods with $\pm10\%$, being short in the fall and long in the rise ends level with buy and hold. The edge comes only from being short more often in falls than in rises. ⟵ step 6.
9. Total return: $R_K=V_K/V_0-1$. With $V_0=\$100$: strategy $673.29/100-1=573.29\%$, buy and hold $409.89\%$. ⟵ step 4; numbers from our recompute, equal to the paper's.
10. Annualised over 11.4 years (27 Apr 2011 to 21 Sep 2022): $(6.7329)^{1/11.4}-1=18.2\%$ and $(5.0989)^{1/11.4}-1=15.4\%$ per year. ⟵ geometric average: $(1+g)^{Y}=V_K/V_0$.

**What the paper's "673.29%" means.** It is the value of $100 after the
period, so $100 → $673.29. The return is 573.29%. Our slides say
"$100 → $673" to avoid the confusion.

**Caveats** (each is an assumption above being false in real life):
transaction and borrowing costs (A2); the score is from a model trained on
sentences up to 2022, partly answered by the time-split check in D3; one
asset, one strategy, 60 decisions, no Sharpe ratio or drawdown reported.

---

## D8. Ordinary least squares (Suhani: Treasury yields)

**Slide equation**

$$\text{Yield}_{t,T}=\alpha_T+\beta_T M_t+\varepsilon_{t,T}
\qquad \hat\beta=(X^\top X)^{-1}X^\top y$$

**Plain English.** Draw the straight line through the cloud of (score, yield)
points that keeps the squared vertical misses as small as possible. $\beta$
says how many percentage points the yield is higher when the score is one unit
higher.

- **A1.** $X=[\mathbf{1}\;\;M]$ is $n\times2$ with full column rank (the score is not constant).
- **A2.** $\mathbb{E}[\varepsilon\mid M]=0$ (needed only to call $\hat\beta$ unbiased).
- **A3.** For the stars: errors have constant variance and are uncorrelated.

1. Write the model as $y=X\theta+\varepsilon$, with $\theta=(\alpha,\beta)^\top$. ⟵ stack the $n$ observations.
2. Sum of squared errors: $S(\theta)=(y-X\theta)^\top(y-X\theta)$. ⟵ definition.
3. Expand: $S=y^\top y-2\theta^\top X^\top y+\theta^\top X^\top X\theta$. ⟵ $(y^\top X\theta)$ is a scalar, so it equals its transpose $\theta^\top X^\top y$.
4. Gradient: $\nabla_\theta S=-2X^\top y+2X^\top X\theta$. ⟵ $\nabla(\theta^\top a)=a$; $\nabla(\theta^\top A\theta)=2A\theta$ for symmetric $A$.
5. Set to zero: $X^\top X\hat\theta=X^\top y$ (the normal equations). ⟵ first-order condition.
6. $\hat\theta=(X^\top X)^{-1}X^\top y$. ⟵ A1 makes $X^\top X$ invertible.
7. It is a minimum: the Hessian $2X^\top X$ is positive definite. ⟵ A1: $v^\top X^\top Xv=\|Xv\|^2>0$ for $v\ne0$.
8. With one regressor this reduces to $\hat\beta=\dfrac{\sum(M_t-\bar M)(y_t-\bar y)}{\sum(M_t-\bar M)^2}$ and $\hat\alpha=\bar y-\hat\beta\bar M$. ⟵ write out the $2\times2$ inverse.
9. Standard error: $\text{se}(\hat\beta)=\sqrt{\hat\sigma^2/\sum(M_t-\bar M)^2}$ with $\hat\sigma^2=\frac{1}{n-2}\sum\hat\varepsilon_t^2$; then $t=\hat\beta/\text{se}$. ⟵ A3.
10. Stars: ** if $p<0.05$, *** if $p<0.01$. ⟵ paper's convention.

**Worked number.** Meeting minutes, 1-year yield: $\hat\beta=5.23$. A move in
the score of $+0.1$ (for example from 0.0 to 0.1) lines up with a 1-year yield
higher by $5.23\times0.1=0.52$ percentage points, about 52 basis points.

**Caveat.** Yields are persistent over time, so A3 is doubtful; with
autocorrelated errors the stars may overstate significance. Like D6, this is
association, not causation.
