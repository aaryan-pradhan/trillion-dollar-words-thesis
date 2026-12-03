# Suhani's slides and script

Trillion Dollar Words thesis, Suhani's part. One section per slide: the slide title, then what Suhani says. Slides marked B are backups for questions.

Slides with the script in the speaker notes: [suhani-slides.pptx](suhani-slides.pptx).

## Slide 1: How hard is it to read the Fed?

Thank you, Aaryan. Aaryan showed you how the data was built, and that RoBERTa-large reads the Fed best. I will answer two questions. First, how hard is this task? I will show you simpler methods and why they fall short. Second, does the tone matter? I will test it against inflation and bond yields.

## Slide 2: Two questions.

My part has two questions. First, how hard is it to read the Fed? We put a word list, two small neural networks and ChatGPT against the fine-tuned RoBERTa models, all on the same 2,480 labelled sentences. Second, does the tone matter? We turn every Fed document into one score and check it against inflation and against Treasury yields.

## Slide 3: Why a sentiment model is not enough

Why not just use a sentiment model? Because the Fed's question is not whether news is good or bad. Employment increased is good news, inflation increased is bad news, yet a sentiment model calls both positive, and both point to higher rates. When the paper used FinBERT's sentiment model as a hawk-dove reader, it scored only 0.43. We grade every model with weighted F1, which runs from 0 to 1 and checks, for each label, how often the model is right and how much it finds.

## Slide 4: Three simple readers score between 0.50 and 0.59

We start with three simple readers. The first is a word list from economists. Price words with rising words are hawkish, so inflation continues to rise is hawkish. It sees words but not grammar, and it scores 0.50. The second is an LSTM, a small network that reads one word at a time with a memory. It has to learn English from just 2,480 sentences, so it scores 0.49, and the two-way version 0.54. The third is ChatGPT with no examples. It knows what hawkish means, but not where our labellers draw the line, and it scores 0.59.

## Slide 5: Fine-tuning closes the gap: RoBERTa-base reaches 0.68

My model is RoBERTa-base. It is trained in two steps. First it reads a huge amount of general English with some words hidden and learns to fill them in. Then we fine-tune it on our 2,480 labelled sentences. It is a third of the size of RoBERTa-large, yet it scores 0.68, 94 percent of the large model's 0.72, and it is the best base-size model on 7 of 8 datasets. The table shows the pattern: every model that is pre-trained and then fine-tuned beats every simple reader.

## Slide 6: Splitting helps the small model; press conferences are hardest

Two patterns stand out. Splitting long sentences at words like but helps the small model, from 0.68 to 0.70, but not the large one, which already handles mixed sentences. And press conferences are the hardest source for every model: people speak rather than write, and there are only 322 labelled sentences. The best score there is 0.55, against 0.72 for minutes and speeches. The results are stable across random splits, and a model trained only up to 2019 still scores 0.71 on the later years.

## Slide 7: The Fed's tone tracks inflation, at 0.81 under Powell

Now, does the tone matter? Each document gets one score: hawkish sentences minus dovish ones, divided by all its sentences. We pair each set of minutes with the next inflation reading and measure how closely they move together. Over all 214 minutes the correlation is 0.54. It grows under each Chair, from 0.46 under Greenspan to 0.81 under Powell, and even the bottom of Powell's likely range, 0.67, is above every earlier Chair. We recomputed every number from public data, and all of them match. One caution: this does not mean the Fed predicts inflation. It may simply sound hawkish because inflation is already high.

## Slide 8: Hawkish talk comes with higher Treasury yields

Second, bonds. The Fed sets the overnight rate, and markets set longer rates from where they expect the Fed to go. So a hawkish tone should come with higher yields. For each document we take the Treasury yield on its release day and fit a straight line on the score. Every slope is positive and significant, and the 1-year yield reacts most, because it is the market's bet on the next few Fed moves. For minutes, a tone 0.1 more hawkish comes with a 1-year yield about half a point higher. This is a link, not a cause, and because yields move slowly the test may look more certain than it is.

## Slide 9: Next semester: does the tone tell us anything new?

Next semester, my part asks whether the tone tells us anything new. With Aaryan, we collect Fed text from late 2022 to 2026 and label a new sample. I will give chat models a few labelled examples and see whether that closes the gap to RoBERTa-large. Then two sharper tests. Does the score still track inflation once today's inflation is held fixed? If it does, the tone looks ahead. And do yields move on the day a document comes out? That is a cleaner test than comparing levels.

## Slide 10: Reading the Fed is hard, and the tone matters

To sum up. Simple readers stop between 0.50 and 0.59, and a sentiment model does worse. Fine-tuned RoBERTa reads Fed tone at 0.68 to 0.72, and even the small model comes close. The tone tracks inflation, most of all under Powell, and hawkish talk comes with higher Treasury yields, most of all at one year. Next semester we test whether the tone tells us anything new. Thank you. We are happy to take questions.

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

## Slide B6: The word list and the LSTM, in equations

Backup. The word list in symbols: a sentence is dovish if it has a price word with a falling word, or an activity word with a rising word, and hawkish for the crossed pairs. A negation swaps the two labels.
The LSTM keeps a memory c t. At each word a forget gate decides what to drop and an input gate what to add, each a number between 0 and 1. Because the memory is updated by adding, information can last across a long sentence.

## Slide B7: Score, correlation and its likely range

Backup. The score is hawkish minus dovish sentences over all sentences, so it lies between minus one and one. The correlation r measures how closely the score and the next inflation reading move together. The t statistic asks whether an r this large could come from chance: for Powell, 37 meetings and r of 0.81 give t of 8.3.
For the likely range we use the Fisher transform, which is close to normal. All minutes give 0.44 to 0.63, Powell 0.67 to 0.90.

## Slide B8: The yield regression

Backup. For each document, the yield on its release day is regressed on its score, separately for each source and maturity. Ordinary least squares picks the line with the smallest squared errors, and the slope beta is the yield change per unit of score.
For minutes and the 1-year yield, beta is 5.23, so a step of 0.1 in tone lines up with 0.52 percentage points.
Yields move slowly, so the errors are correlated over time and the stars may overstate significance. Next semester we test changes on the release day with Newey-West errors.
