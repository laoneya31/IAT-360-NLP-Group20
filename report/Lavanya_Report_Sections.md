# Lavanya: report sections

Report material for my sections. Numbers come from
[`notebooks/Lavanya_Labels_MaxLength_FinalEvaluation.ipynb`](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Lavanya_Labels_MaxLength_FinalEvaluation.ipynb)
and the files in [`results/`](https://github.com/laoneya31/IAT-360-NLP-Group20/tree/main/results).

## Introduction

Almost every app asks its users to accept its Terms of Service (ToS) before they can use it, but these documents are
long and written in legal language, so most people click *I agree* without reading them. Hidden in them are clauses
that can work against the user, such as the company being able to delete an account for any reason, change the terms
at any time, or avoid responsibility for lost data. Our project fine-tunes Legal-BERT (Chalkidis et al., 2020), a
BERT model pre-trained on legal text, to read a ToS one sentence at a time and flag clauses that may be unfair. This
is a supervised, multi-label text classification task: the model is trained on sentences labelled by legal experts
(LexGLUE UNFAIR-ToS), and each sentence can have any of eight unfair-clause labels (limitation of liability,
unilateral termination, unilateral change, content removal, contract by using, choice of law, jurisdiction and
arbitration) or none, meaning it is fair. Our target users are students and other everyday users who sign up for apps
such as Spotify, TikTok, Discord and Instagram. The model could run in a browser extension, or in a phone app, that
highlights the risky sentences of a ToS before the user agrees, so they can read the few clauses that matter instead
of the whole document. It is meant to help people notice these clauses, not to replace legal advice.

## Dataset: our own labelled clauses

To test the model on the wording of today's apps, each of us labelled about 50 sentences from the current Terms of
Service of an app students use, taking the Canadian version where there was one (retrieved December 2026). Together
they form our own balanced test set of **198 sentences**. It is never used for training or tuning, only to test the
baseline and the final model. Each member aimed for 5 sentences per unfair type and 10 fair ones; when an app's ToS
had too few clauses of a type, we took them from a second app and recorded it in the `app` column. Clauses were found
by reading the ToS ourselves, never by running the model, so the test does not leave out the clauses the model
misses. One row is one sentence, copied exactly as written, as in LexGLUE.

| Member | Apps | Sentences |
|---|---|---|
| Daksh | Discord (45), Twitch, Steam, Reddit | 50 |
| Jasper | TikTok (35), X (8) | 43 |
| Lavanya | Spotify (42), Apple Media Services (7), YouTube (6) | 55 |
| Zainab | Instagram (50) | 50 |

| | LTD | TER | CH | CR | USE | LAW | J | A | Fair | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| Sentences | 26 | 18 | 22 | 18 | 22 | 17 | 19 | 23 | 67 | 198 |

Most labels reach the target of about 20; termination, content removal, choice of law and jurisdiction fall slightly
short, mainly because Instagram's ToS has no arbitration clause and few dispute clauses.

Examples from my Spotify, YouTube and Apple clauses:

| Sentence | Labels |
|---|---|
| "Your continued use of the Services will be deemed acceptance thereof." (Apple) | CH; USE |
| "Spotify may take these actions without prior notification to you." (about removing user content) | CR |
| "You and YouTube consent to personal jurisdiction in those courts." | J |
| "We are not responsible for the products and services provided by such third parties." (Spotify) | LTD |
| "Any such changes will not apply to any dispute between you and us arising prior to the date on which we posted the revised Terms..." (Spotify) | fair |

The labels follow our [labelling guide](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/docs/LABELLING_GUIDE.md),
which uses the CLAUDETTE categories that LexGLUE is based on (Lippi et al., 2019), so that our labels mean the same as
the training labels. A sentence gets a label only when it gives the provider a one-sided power or protection, and we
label only what the sentence itself says. Every file was checked automatically for missing values, unknown labels,
duplicates and the quota.

**Overlap with LexGLUE.** The check also compares each clause with LexGLUE using character n-gram similarity, because
LexGLUE spaces out punctuation and exact matching found nothing. 22 of our clauses are the same clause as a LexGLUE
training sentence (similarity 0.8 or more): 20 of the Spotify ones, because Spotify's older ToS is part of LexGLUE and
much of its wording has not changed, and 2 of Instagram's. The model has seen these sentences, so the results on our
clauses may be slightly better than on fully new text.

**Agreement between labellers.** Each of us labelled 10 clauses of the next member again without looking at the
original labels (Daksh → Jasper → Lavanya → Zainab → Daksh), so 40 clauses have two labels. 33 of them (82%) got
exactly the same labels. Cohen's kappa is high for limitation of liability (0.94), contract by using (0.89),
unilateral change (0.88), content removal and arbitration (1.00), moderate for jurisdiction (0.66), and low only for
unilateral termination (0.29). Four of the seven disagreements involved termination: the hard question was whether a
sentence about stopping a service, or about a rule users must follow, gives the provider the power to end a user's
account. We decided it counts as termination only when the sentence says the provider can end or suspend a user's
access. My other disagreements came from labelling what a clause was about (content, courts, changes) instead of
whether it gives the provider a one-sided power. Each disagreement was discussed, the decision was written in the
`notes` column, and the reviewer's labels were kept as the evidence for the score. With 40 clauses, one disagreement
moves a kappa a lot, so these numbers are rough.

## Final model and test results

The final model combines the settings that beat the baseline in tuning: learning rate 3e-5 and the extra training
data (Daksh), and class weighting 0.25 (Zainab). Batch size (Jasper) and `max_length` (mine) stay at the baseline's 16
and 128: batch sizes 8 and 32 were only 0.015 above the baseline, close to the run-to-run noise of 0.012, and
no `max_length` beat the noise once a second seed was checked. On validation the final model scores 0.743
macro-F1 against the baseline's 0.733, which is within the noise.

The test sets were used only once, for the baseline and the final model:

| Test set | Baseline macro-F1 | Final macro-F1 |
|---|---|---|
| LexGLUE test (1,607 sentences) | 0.800 | 0.800 |
| Balanced LexGLUE test | 0.883 | 0.897 |
| Unseen ToS (701 sentences from 3 ToS in no training data) | 0.762 | 0.770 |
| Our own clauses (198) | 0.671 | 0.705 |
| Edge cases (55) | 0.665 | 0.660 |

The final model is slightly better on every test set except the edge cases (on LexGLUE test its micro-F1 rises from
0.766 to 0.799). Each gain is small, close to the run-to-run noise, but they all point the same way.

**Our clauses are harder than LexGLUE** (0.705 against 0.800). The model is very precise on them (macro precision
0.95) but misses many labels (macro recall 0.59; about 1 in 3 unfair clauses gets no flag). The misses show where
current wording differs from the older ToS in LexGLUE:
- *Arbitration* (F1 0.41): the model finds sentences saying a dispute goes to binding arbitration, but misses the
  follow-up sentences about how it works, such as "The seat of the arbitration shall be Singapore" (probability 0.01).
- *Limitation of liability* (F1 0.63): long formal clauses ("to the fullest extent permitted by law... we won't be
  liable for lost profits") are found, but short plain disclaimers are missed, such as "We are not responsible for the
  products and services provided by such third parties" (0.02).
- *Contract by using* (F1 0.67): "By using the service you agree" is found, but "You can accept the Terms by accessing
  or using our Services" is not (0.02).

Our set has only 17 to 26 sentences per label, so per-label differences under about 0.05 are one or two sentences.

## Critical testing: baseline vs final

Following our instructor's feedback, both models were tested on 55 edge cases we wrote, mostly as minimal pairs that
differ only in the detail that decides the label, and on slices of the LexGLUE test set that stand for known
weaknesses.

| Edge-case category | Baseline | Final |
|---|---|---|
| Who holds the power (user vs provider) | 5/6 | 6/6 |
| Negation | 3/6 | 4/6 |
| Multi-label sentences | 1/5 | 2/5 |
| Paraphrases without the usual words | 0/8 | 1/8 |
| Conditions (notice, reason or appeal) | 5/6 | 4/6 |
| Informal wording | 2/4 | 1/4 |
| Keyword traps | 5/6 | 5/6 |
| Long sentences (clause after token 128) | 2/3 | 2/3 |
| Local law, out of scope, cross-references | 11/11 | 11/11 |
| **All** | **34/55** (7/13 pairs) | **36/55** (8/13 pairs) |

The final model improves on who holds the power, negation, multi-label sentences and paraphrases. On the LexGLUE
test slices, multi-label sentences fully right rise from 21% to 29%, paraphrased clauses from 46% to 54%, and false
alarms on fair sentences with unfair-sounding words fall from 7.5% to 6.8%. Conditions and informal wording got
slightly worse.

The failed cases show that the main weakness has not changed: **the model reacts to keywords more than to meaning.**
"We are liable for any loss or damage caused by our gross negligence" is flagged as limitation of liability (0.81)
although it keeps liability. "We will not terminate your account unless you break these Terms, and we will first tell
you which rule you broke" is flagged as termination (0.88), and so are a suspension that needs a written warning
(0.96) and a photo removal with an appeal (0.89). On LexGLUE test, termination and unilateral change are still mixed
up (6 sentences each way), because the two often appear in the same sentence. A clause after token 128 is still
missed, because the final model also uses `max_length` 128.

For a user of the browser extension, this means a flag is usually right, but no flag does not mean a ToS is safe, and
some fair clauses that only sound unfair will be flagged. The extension should present flags as "worth reading", not
as a legal judgement.
