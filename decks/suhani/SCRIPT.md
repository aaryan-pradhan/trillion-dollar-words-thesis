# Suhani Singh's slides and script

Trillion Dollar Words thesis, Suhani Singh's part. One section per slide: the slide title, then what Suhani Singh says. Slides marked B are backups for questions.

Slides with the script in the speaker notes: [suhani-slides.pptx](suhani-slides.pptx).

## Slide 1: How hard is it to read the Fed?

Thank you, Aaryan. Good morning, Professor Mishra and Professor Nayak. I am Suhani Singh. Aaryan showed you how we built the data, and that a fine-tuned model reads the Fed best. My part asks two things: how hard this reading really is, and whether the tone the model finds tells us anything about the economy. The man in the photo is Jerome Powell, the Chair of the Federal Reserve, at one of his press conferences. Every sentence he says there is part of our data.

## Slide 2: Two questions.

My part has two questions. The first is: how hard is it to read the Fed? To answer it, we put four simpler methods against the fine-tuned RoBERTa models: a word list, two small neural networks, and ChatGPT. Every method is tested on the same 2,480 sentences Aaryan described, so the scores can be compared directly. The second question is: does the tone matter? We turn every Fed document into one tone score, and check it against the next inflation reading and against US Treasury yields. So I start where Aaryan stopped: 2,480 labelled sentences, RoBERTa-large at 0.72, and one tone score for every document. First, why do we need a special model at all?

## Slide 3: Why a sentiment model is not enough

A common first idea is a sentiment model, which asks whether news is good or bad. The Fed's question is different: which way will interest rates move? Hawkish means towards higher rates, dovish towards lower rates, and neutral means neither. Look at the table. Employment increased is good news, and a sentiment model calls it positive. Inflation increased is bad news, yet the model also calls it positive. Both push rates up, so both are hawkish. Unemployment increased is dovish, because the Fed would cut. The paper tested this with FinBERT, a sentiment model for finance, reading positive as dovish and negative as hawkish. It scored 0.43, the lowest of every method. How do we grade? With weighted F1, from 0 to 1. For each label it checks how often the model is right when it gives that label, and how many of the true cases it finds, and weighs each label by how common it is. Every score is the average of three random splits. Now, the simple methods.

## Slide 4: Three simple readers score between 0.50 and 0.59

Here are three simple readers, all scored on every document combined. First, a word list made by economists, Gorodnichenko and co-authors. It has lists of price words, activity words, rising words and falling words. A price word with a rising word is hawkish, so inflation continues to rise is hawkish, and a word like not flips the label. It scores 0.50. It fails because it sees words but not grammar, and it never learns from our labels. Second, the LSTM and Bi-LSTM: small neural networks that read a sentence one word at a time and keep a running memory. The Bi-LSTM also reads backwards. Each has about 32,000 parameters, and they score 0.49 and 0.54, because 2,480 sentences are far too few to learn English from. Third, ChatGPT with no examples, only an instruction, and temperature zero so the answer repeats. It scores 0.59. It knows what hawkish means in general, but not where our labellers draw the line. So no simple reader gets past 0.59. What closes the gap?

## Slide 5: Fine-tuning closes the gap: RoBERTa-base reaches 0.68

The answer is fine-tuning, in two steps. First, pre-training: the model reads a huge amount of general English with some words hidden, and learns to fill them in. That is how it learns grammar and meaning. Second, fine-tuning: we train it on our 2,480 labelled Fed sentences, so it learns where the line between hawkish and dovish lies. My focus is RoBERTa-base. It has 12 layers and 125 million parameters, about a third of RoBERTa-large's 355 million. It scores 0.68 on all documents, which is 94 percent of the large model's 0.72, and it is the best base-size model on 7 of the 8 datasets. Now read the table from top to bottom. The word list, the LSTMs and ChatGPT sit between 0.49 and 0.59. BERT-base, FinBERT, RoBERTa-base and RoBERTa-large sit between 0.63 and 0.72. Every model that first knows English and then learns from our labels beats every simple reader. Notice also that the press column is the lowest for every model. That is my next slide.

## Slide 6: Splitting helps the small model; press conferences are hardest

Two patterns stand out. The first is sentence splitting. Fed sentences often mix two signals joined by but or however. If we cut the sentence there, each half carries one signal. This lifts RoBERTa-base from 0.68 to 0.70. RoBERTa-large slips slightly, from 0.72 to 0.71, because it already handles mixed sentences. The second pattern: press conferences are the hardest source for every model. People speak there instead of writing, and only 322 sentences are labelled, so each test set holds about 64. The chart shows RoBERTa-large: 0.72 on minutes, 0.72 on speeches, and only 0.55 on press conferences. Two checks show the results are solid. Across three random splits, RoBERTa-base moves by less than 0.01. And a model trained only on 1996 to 2019 and tested on 2020 to 2022 scores 0.71, the same as a random split, so it does not use knowledge of the future. So the model reads tone well. Next: does that tone mean anything?

## Slide 7: The Fed's tone tracks inflation, at 0.81 under Powell

To answer that, we need one number per document. The score is the hawkish sentences minus the dovish ones, divided by all sentences. So it runs from minus one, fully dovish, to plus one, fully hawkish. We pair each set of minutes with the next yearly inflation reading, the CPI, and measure the correlation: how closely the two move together. Over all 214 sets of minutes, the correlation is 0.54, with a likely range of 0.44 to 0.63. The chart shows it by Chair, and it grows each time: 0.46 under Greenspan, 0.51 under Bernanke, 0.55 under Yellen, and 0.81 under Powell. Powell's likely range is 0.67 to 0.90, so even its lowest value is above every earlier Chair. We recomputed every value ourselves from the paper's released scores and public price data, and all of them match. One caution: this does not show that the Fed predicts inflation. It may simply sound hawkish because inflation is already high. We test that next semester. Inflation is the first link. The second is the bond market.

## Slide 8: Hawkish talk comes with higher Treasury yields

Why bonds? The Fed sets only the overnight interest rate. Markets set longer rates, like Treasury yields, from where they expect the Fed to go. So a hawkish tone should come with higher yields. The test: for each document, we take the Treasury yield on the day it is released, and fit the straight line that best explains the yield from the score. We do this for three sources and three maturities, 3 months, 1 year and 10 years, so nine lines. The table shows each slope: how much the yield rises per unit of score. Every value is positive and significant. Three stars means significant at 1 percent, two stars at 5 percent. The 1-year yield reacts most, because it is the market's bet on the Fed's next few moves. For minutes the slope is 5.23, so a tone 0.1 more hawkish comes with a 1-year yield about 0.52 percentage points higher, roughly two normal rate moves. One caution: this is a link, not a cause, and because yields move slowly, the test may look more certain than it is. That brings me to our plan.

## Slide 9: Next semester: does the tone tell us anything new?

Next semester my part asks one question: does the tone tell us anything new? Strand A, with Aaryan: we collect Fed text from October 2022 to 2026, which covers the last rate hikes, the pause and the cuts. We use the same filters and label a new sample ourselves. Strand B: chat models with examples. We show ChatGPT-class models a few labelled sentences and check whether that closes the gap between 0.59 and 0.72. Strand C has two sharper tests. First, does the score still track the next inflation reading once today's inflation is held fixed? If yes, the tone looks ahead; if not, it only describes what is already known. Second, do yields move on the day a document is released? We test the change on that day, with errors that allow for slow-moving yields. The table gives the months: January we collect, February we label, March the chat models, April the inflation and yield tests, and May we write the thesis. I lead strands B and C, Aaryan leads the newer models, the stance level and the trade, and we share A.

## Slide 10: Reading the Fed is hard, and the tone matters

To sum up my part. Simple readers stop between 0.50 and 0.59, and a sentiment model does worst, at 0.43. Fine-tuned RoBERTa reads Fed tone at 0.68 to 0.72, and the small model keeps 94 percent of the large model's score at a third of the size. Press conferences stay the hardest. The tone tracks inflation: 0.54 overall and 0.81 under Powell, and we recomputed every value. Hawkish talk comes with higher Treasury yields, most of all at one year: 0.1 more hawkish, about 0.52 points higher. Next semester we test whether the tone adds anything new, on data from 2023 to 2026. Thank you. We are happy to take your questions.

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
