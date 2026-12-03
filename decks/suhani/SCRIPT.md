# Suhani's slides and script

Trillion Dollar Words thesis, Suhani's part. One section per slide: the slide title, then what Suhani says. Slides B1–B5 are backups for questions.

Editable slides, script in the speaker notes: [suhani-slides.pptx](suhani-slides.pptx). Download it, then open it in Google Slides (Drive, New, File upload).

## Slide 1: How hard is it to read the Fed?

Thank you, Aaryan. Aaryan showed you how the data was built, and that RoBERTa-large reads the Fed best. I will answer two questions. First: how hard is this task? I will show you simpler methods, and why they fail. Second: does the tone matter? I will test it against inflation and bond yields.

## Slide 2: 8 minutes. $3 trillion.

Remember why this matters. On 26 August 2022, Powell spoke for eight minutes at Jackson Hole. He did not change rates. But US stocks lost almost three trillion dollars that day. Markets react to what the Fed says, not only to what it does. So reading the words well is worth a lot.

## Slide 3: Hawkish, dovish, neutral

The task is easy to state. Each Fed sentence gets one label. Hawkish means it points to higher rates. Dovish means lower rates. Neutral means neither. We have 2,480 sentences labelled by hand. We grade every model with weighted F1. For each label it asks two things: when the model says hawkish, is it right? And does it find all the hawkish sentences? It runs from 0 to 1, and each score is the average of three random splits. So why not just use a sentiment model?

## Slide 4: "Increase" is good news and bad news

Look at these two sentences. Employment increased is good news. Inflation increased is bad news. A sentiment model sees the same word, increased, and calls both positive. Sentiment tells us if news is good or bad. It does not tell us which way the Fed will move rates. When the paper used FinBERT's sentiment model as a hawk-dove label, it scored only 0.43. So we need tools built for stance. The first is a word list.

## Slide 5: Baseline 1: rules from economists

Our first baseline is a word list from economists: Gorodnichenko and others, 2021. There are four lists. A1 has price words, like inflation. A2 has falling words, like decline. B1 has activity words, like unemployment. B2 has rising words, like increase. Price words with falling words are dovish. Price words with rising words are hawkish. So inflation continues to rise is A1 plus B2: hawkish. A word like not flips the label. It is clear and cheap, but it scores only 0.50. It sees words, not grammar, so it cannot tell which verb goes with which noun. And it never learns from the labels. So next, a model that learns.

## Slide 6: Baseline 2: reading left to right, with memory

The LSTM reads a sentence one word at a time and keeps a memory, c t. At each word, a forget gate decides what to drop from the memory, and an input gate decides what new information to add. Each gate is a number between 0 and 1, like a dimmer switch. The memory is updated by adding, so information can last across a long sentence. The Bi-LSTM reads the sentence in both directions. These models are small, about 32,000 parameters, and they learn English only from our 2,500 sentences. That is far too little. The LSTM scores 0.49, the Bi-LSTM 0.54, and on press conferences only about 0.33. So what about a model that already knows English very well?

## Slide 7: Baseline 3: a big model with no examples

Next, ChatGPT, gpt-3.5-turbo, with no examples at all. We only give it instructions: label each sentence hawkish, dovish or neutral. The temperature is zero, so it gives the same answer every time. It scores 0.59, better than the word list and the LSTMs. It knows what hawkish means in general. But it does not know where our labellers draw the line between hawkish and neutral. That line can only be learned from the labels. That brings me to my model.

## Slide 8: RoBERTa-base: pre-train on the world, fine-tune on the Fed

My model is RoBERTa-base. It is trained in two steps. First, pre-training: it reads a huge amount of general English with some words hidden, and learns to fill them in. That teaches it grammar and context. Second, fine-tuning: we train it on our 2,480 labelled Fed sentences. It has 12 layers and about 125 million parameters. That is about a third of RoBERTa-large, the model Aaryan used. It scores 0.68, and 0.70 after splitting sentences. It is the best of the five base-size models on 7 of 8 datasets. Now let us put all the models side by side.

## Slide 9: Context beats keywords

Here is everything together. Methods that only look at words sit near 0.5. ChatGPT, with no training, reaches 0.59. Models that are pre-trained and then fine-tuned reach 0.63 to 0.72. So two things matter: knowing English, and learning from these labels. RoBERTa-base gets 94 percent of RoBERTa-large's score at a third of the size. RoBERTa-large is the best overall, so the rest of the work uses it.

## Slide 10: Splitting helps small models; press conferences are hard

Two more patterns. First, splitting long sentences at words like but helps the small model: 0.68 goes up to 0.70. It does not help the large model, which already handles mixed sentences. Second, press conferences are the hardest source for every model. People speak there, not write, and we have only 322 labelled sentences. The best score there is 0.55. The results are also stable: across three random splits, RoBERTa-base moves by less than 0.01. Now, how do we go from labels to markets?

## Slide 11: One number per document

RoBERTa-large labels every sentence in every document. Then each document gets one number: hawkish sentences minus dovish sentences, divided by all sentences. It goes from minus one, all dovish, to plus one, all hawkish. Neutral sentences pull it toward zero. Aaryan used this score to trade. I test it against two things: inflation, and bond yields.

## Slide 12: Under Powell, Fed tone tracks inflation at 0.81

First, inflation. For each set of minutes, we take its score and the next inflation reading, CPI. Then we measure how closely the two move together: the correlation. Under Greenspan it is 0.46. Under Bernanke 0.51, under Yellen 0.55, and under Powell 0.81. Is 0.81 just luck? With 37 meetings the t statistic is about 8.3, so the chance is almost zero. One caution: this does not mean the Fed predicts inflation. More likely, the Fed sounds hawkish because inflation is already high. We recomputed every number from the paper's data, and all of them match.

## Slide 13: Does hawkish talk come with higher yields?

Second, bonds. The Fed sets the short-term rate. Markets set longer rates from where they expect the Fed to go. So a hawkish tone should come with higher yields. We test this with a straight line. For each document, take the Treasury yield on the day it came out. Then fit: yield equals alpha plus beta times the score. Ordinary least squares picks the line with the smallest squared errors. Beta tells us how much higher the yield is when the score is one unit higher. We do this for 3-month, 1-year and 10-year yields, and for minutes, speeches and press conferences: nine regressions.

## Slide 14: The 1-year yield reacts most

Every beta is positive and significant. And in every row, the 1-year yield reacts most. That makes sense. The 3-month yield is tied to today's rate. The 10-year yield depends on long-run growth and inflation. The 1-year yield is the market's bet on the Fed's next few moves, and that is exactly what the tone tells us. Minutes have the largest betas, because they are the most detailed account of policy. So what does 5.23 actually mean?

## Slide 15: +0.1 in tone ≈ +52 basis points

Scores move in small steps, so take a step of 0.1. Beta is 5.23, and 5.23 times 0.1 is 0.52 percentage points, or 52 basis points. So if the minutes become a little more hawkish, by 0.1, the 1-year yield is about half a point higher. Two cautions. First, this is a link, not a cause: the tone and the yields both follow the economy. Second, yields change slowly from day to day, so the test may look more certain than it is. Better standard errors, and yield changes on release days, would fix this.

## Slide 16: Fed tone is measurable, and it matters

To sum up. Word lists and ChatGPT without training are not enough. A fine-tuned RoBERTa reads Fed tone at 0.68 to 0.72, and even the small base model comes close to the best. The tone it measures tracks inflation, 0.81 under Powell, and moves with the 1-year yield. Our limits: three kinds of text, text only, and links, not causes. Thank you. We are happy to take questions.

## Slide B1: Table 5 in full: weighted F1, mean of 3 seeds

Backup. This is Table 5 in full. Each column is a dataset: minutes, press conferences, speeches and all combined, each with and without splitting.
RoBERTa-large is best in almost every column. Press conferences are the hardest, with the best scores near 0.55.

## Slide B2: Table 7 in full: α and β for every source and maturity

Backup. Table 7 in full. Alpha is the yield when the score is zero, a neutral document. Beta is the slope.
Alpha rises with maturity, as the yield curve usually slopes up. Beta is largest at one year in every source.

## Slide B3: The keyword dictionary behind the filter and the rule baseline

Backup. This is the word list behind both the sentence filter and the rule baseline, from Gorodnichenko and others.
The filter keeps a sentence with any word from A1 or B1.
The rule says dovish if an A1 word comes with an A2 word, or B1 with B2; hawkish if A1 comes with B2, or A2 with B1.
A negation word from panel C flips the label.

## Slide B4: FinBERT sentiment, used as a hawk-dove label

Backup. When the sentiment model is used as a hawk-dove classifier, it scores 0.43 on the combined data, and 0.43 after splitting.
That is below the simple dictionary at 0.50. Sentiment and monetary stance are different things.

## Slide B5: Table 6 in full: score vs next CPI and PPI

Backup. This is Table 6 in full. Besides CPI, it also checks PPI, the prices producers get.
The pattern is the same: the link is strongest under Powell, 0.81 for CPI and 0.71 for PPI.
Speeches and press conferences have no delay, because they are public the same day. Minutes come out weeks after the meeting. We recomputed all the minutes rows.
