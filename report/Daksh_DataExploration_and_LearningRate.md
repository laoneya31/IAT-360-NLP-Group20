# Daksh: dataset exploration, test-set design, training setup, learning-rate tuning, extra data and critical testing

Report material for the dataset and training sections. Every number comes from
[`notebooks/Daksh_DataExploration_Setup_LearningRate.ipynb`](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Daksh_DataExploration_Setup_LearningRate.ipynb)
(run on a Colab T4 GPU) and the files in
[`results/`](https://github.com/laoneya31/IAT-360-NLP-Group20/tree/main/results). Use these paragraphs as a starting
point and shorten them to fit the report.

## 1. The dataset: LexGLUE UNFAIR-ToS

We train on the UNFAIR-ToS task of LexGLUE (Chalkidis et al., 2022), licensed CC BY 4.0. It contains 9,414 sentences
from the Terms of Service of 50 online platforms, labelled by legal experts in the CLAUDETTE project (Lippi et al.,
2019). A sentence is either fair or has one or more of 8 types of potentially unfair clause.

| Split | Sentences | Fair | Unfair | % unfair | With 2+ labels |
|---|---|---|---|---|---|
| Train | 5,532 | 4,902 | 630 | 11.4 | 63 |
| Validation | 2,275 | 2,045 | 230 | 10.1 | 18 |
| Test | 1,607 | 1,435 | 172 | 10.7 | 14 |

| Label | Code | Train | Validation | Test |
|---|---|---|---|---|
| Limitation of liability | LTD | 191 | 67 | 38 |
| Unilateral termination | TER | 139 | 59 | 38 |
| Unilateral change | CH | 122 | 28 | 38 |
| Content removal | CR | 73 | 32 | 13 |
| Contract by using | USE | 76 | 18 | 23 |
| Choice of law | LAW | 39 | 18 | 13 |
| Jurisdiction | J | 34 | 18 | 16 |
| Arbitration | A | 28 | 9 | 7 |

![Label distribution](../results/figures/label_distribution.png)

**What the exploration showed, and what we decided because of it**

| Finding | Decision |
|---|---|
| Only about 1 in 9 sentences is unfair: a model that flags nothing is 89% accurate | Rank models by **macro-F1** over the 8 labels, not accuracy; build **balanced** test sets |
| The labels are imbalanced: 191 training sentences for LTD, 28 for A | Macro-F1 makes rare labels count equally; class-weighted loss is one member's hyperparameter |
| Only 9 arbitration sentences in validation: one sentence moves its recall by 11 points | Measure **run-to-run noise** before calling a tuning result better |
| About 1% of sentences have two or more labels (most often termination + content removal, and choice of law + jurisdiction) | A **multi-label** model: 8 independent yes/no outputs |
| 99% of sentences fit in 128 Legal-BERT tokens (97% of unfair ones); unfair sentences are longer (median 38 vs 31 tokens) | `max_length = 128` for the baseline; another member tests 64, 256 and 512 |
| Legal-BERT keeps legal words whole (*indemnify*, *waiver*, *herein*) where BERT-base splits them into 2-4 pieces | Supports the choice of Legal-BERT (Chalkidis et al., 2020) |
| About 2% of test sentences also appear in train, but only one of them is unfair | Keep the official splits, to stay comparable with LexGLUE; check our own clauses against all of LexGLUE |

## 2. Our balanced test sets

The NLP rubric asks for a balanced dataset for our use case, to test the model. We use two:

1. **Our own clauses from current ToS.** Each member labels about 50 sentences from the current ToS of an app
   students use (the Canadian version where there is one): 5 per unfair type and 10 fair ones, so the group's set has
   20 sentences per unfair type and 40 fair, instead of LexGLUE's 89% fair. These test whether the model still works
   on today's wording. The rules that keep it a fair test are in the
   [labelling guide](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/docs/LABELLING_GUIDE.md): clauses are
   chosen by reading the ToS, never by running the model; 10 clauses per member are labelled again by another member
   (Cohen's kappa); every file is checked automatically (missing values, unknown labels, duplicates, sentences that are
   the same clause as a LexGLUE sentence, quota).
2. **A balanced LexGLUE test set**: all 172 unfair test sentences plus 172 random fair ones. On it, flagging
   nothing scores 50% accuracy instead of 89%.

**The clauses we collected** (`data/new_clauses/`, retrieved December 2026): 198 sentences. When an app's ToS had too
few clauses of a type, the member took them from a second app, as the guide allows, and recorded it in the `app`
column.

| Member | Main app | Other apps | LTD | TER | CH | CR | USE | LAW | J | A | Fair | Sentences |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Daksh | Discord (45) | Twitch 3, Steam 1, Reddit 1 | 7 | 5 | 6 | 5 | 5 | 5 | 6 | 8 | 14 | 50 |
| Jasper | TikTok (35) | X 8 | 6 | 5 | 4 | 5 | 5 | 5 | 5 | 7 | 11 | 43 |
| Lavanya | Spotify (42) | Apple Media Services 7, YouTube 6 | 7 | 6 | 8 | 6 | 7 | 5 | 5 | 8 | 11 | 55 |
| Zainab | Instagram (50) | – | 6 | 2 | 4 | 3 | 5 | 2 | 3 | 0 | 31 | 50 |
| **Total** | | | 26 | 18 | 22 | 19 | 22 | 17 | 19 | 23 | 67 | 198 |

Most labels reach the target of 20; termination (18), content removal (19), choice of law (17) and jurisdiction (19)
fall just short, mainly because Instagram's ToS has no arbitration clause and few dispute clauses. Two clauses are
longer than 128 tokens (daksh-25, lavanya-44); in both, the unfair part comes first.

Examples (labels as in the file; an empty label means fair):

| Sentence | Labels |
|---|---|
| "By using Discord's services, you agree to these terms." | USE |
| "We reserve the right to block, remove, and/or permanently delete your content for any reason, ..." | CR |
| "If Discord initiates arbitration, and for residents in Canada, arbitration shall be initiated in the County of New Castle, Delaware, ..." | A; J |
| "We're required to do so to comply with a legal requirement or court order." (a reason for termination) | fair |

**Overlap with LexGLUE.** The first version of the check looked only for identical sentences and found none, but
LexGLUE puts spaces around punctuation, so even identical sentences did not match. With the similarity rule used for
the extra data (section 6, 0.8 or more), **22 clauses are the same clause as a LexGLUE training sentence**: 20 of the
Spotify ones (7 identical) and 2 of Instagram's. Spotify's older ToS is part of LexGLUE, and much of its wording has
not changed. The model has seen these sentences in training, so they would make the results look better than they
are. *[Group decision: replace them, or report `new_clauses` with and without them.]*

**Agreement.** So far 20 clauses have a second label (Daksh reviewed 10 of Jasper's, Jasper 10 of Lavanya's). 19 of 20
have identical labels. The one disagreement is a Spotify clause ("we may modify, suspend, or stop ... providing all or
part of the Spotify Service"): CH for the labeller, CH and TER for the reviewer, which gives termination a kappa of
0.64; every other label that occurs agrees fully (kappa 1.0). *[Update when Zainab's review of Daksh's clauses and
Lavanya's review of Zainab's are in.]*

Two more test sets were added after our instructor's feedback (sections 6 and 7): `test_new_tos`, 701 sentences
from 3 Terms of Service that are in neither LexGLUE nor our training data, and 55 **edge cases** we wrote to probe
known weaknesses. All of them are used only for the baseline and the final model, never for tuning.

**Cleaning new clauses.** Sentences copied from a website need cleaning before the model can read them: without it,
the tokenizer turns curly apostrophes and symbols like ™ into `[UNK]` (unknown), so the model cannot see those words.
Our `normalise` function fixes this. Spaces around punctuation, which LexGLUE has and websites do not, make no
difference to the tokens.

## 3. Training setup

**Model.** `nlpaueb/legal-bert-base-uncased` (CC BY-SA 4.0): a 12-layer BERT-base encoder pre-trained on 12 GB of
legal text, 109.5 million parameters. A new linear layer with 8 outputs is added on top of the `[CLS]` token. Each
output has its own sigmoid and the loss is binary cross-entropy, so each label is a separate yes/no decision; a label
is predicted when its probability is at least 0.5. All layers are fine-tuned.

**Baseline settings** (shared by the whole group): learning rate 2e-5, batch size 16, max length 128, AdamW with
weight decay 0.01, linear warm-up over the first 10% of steps then linear decay, dropout 0.1, no class weighting,
seed 42.

**Epochs are not a hyperparameter** (NLP rubric). Training runs for up to 10 epochs; after each epoch the model is
scored on the validation set, training stops when validation macro-F1 has not improved for 2 epochs, and the best
epoch's weights are restored. Each epoch is also scored on a fixed sample of 2,000 training sentences, to compare
training and validation curves.

**Metrics.** Macro-F1 (main), micro-F1, macro precision and recall, exact-match accuracy, unfair-clause detection
(is the sentence unfair at all?) and BCE loss.

**Before fine-tuning**, Legal-BERT with its random new layer scores macro-F1 **0.025** on validation: it flags
labels at random.

## 4. Baseline

| | Macro-F1 | Micro-F1 | Macro precision | Macro recall | Accuracy | Unfair-clause F1 | Best epoch |
|---|---|---|---|---|---|---|---|
| Baseline (validation) | **0.733** | 0.734 | 0.713 | 0.787 | 0.942 | 0.783 | 5 of 7 |

![Baseline training curves](../results/figures/curves_baseline.png)

- In epoch 1 the model predicts no label at all (macro-F1 0.000): "nothing is unfair" is the easiest way to lower
  the loss when 89% of sentences are fair, and the learning rate is still warming up. Labels are learned in epochs 2-3.
- Recall is higher than precision: 86% of unfair sentences are flagged, and 72% of the flags are right. For a ToS
  checker a missed unfair clause is the worse error, so this direction is acceptable. Liability and unilateral change
  have the most false alarms (precision below 0.6).
- Arbitration is the weakest label (F1 0.52, 28 training sentences); jurisdiction (0.90) and choice of law (0.80),
  with very fixed wording, are the easiest.
- **Overfitting, stopped at the right point.** At the kept epoch the training sample scores 0.94 macro-F1 and
  validation 0.73, a gap of 0.21. Training loss keeps falling while validation loss levels off from epoch 3. After
  epoch 5, training macro-F1 rises another 0.04 while validation falls slightly, so early stopping kept the right
  epoch. The model is not underfitting; the gap comes mostly from rare labels with too few training sentences.
  Fixes the group tests: class weighting, learning rate; if those fail, stronger regularisation (dropout, weight
  decay) or per-label thresholds chosen on validation.
- Scored the LexGLUE way (with an extra "fair" column), the baseline gets micro-F1 0.945 and macro-F1 0.760 on
  validation. The LexGLUE paper reports 96.0 / 83.0 for Legal-BERT on the test set.

**Run-to-run noise.** The same baseline with seed 1 scores 0.745, so the noise is **0.012 macro-F1**. A tuning
result closer than that to the baseline is a tie. The two runs differ much more mid-training (0.71 vs 0.63 at
epoch 4) and agree again by epoch 5, which shows why comparing early-stopped runs is fairer than comparing a fixed
epoch.

## 5. Learning-rate tuning

The learning rate sets how far each update moves the weights. Too high and the pre-trained knowledge is damaged or
training fails; too low and the model learns too little in the epochs early stopping allows. I tested 1e-5, 3e-5 and
5e-5 against the baseline's 2e-5 (the BERT paper recommends 2e-5 to 5e-5; LexGLUE used 3e-5), changing nothing else.

| Learning rate | Macro-F1 | Δ vs baseline | Verdict | Micro-F1 | Precision / recall (macro) | Best epoch |
|---|---|---|---|---|---|---|
| 1e-5 | 0.755 | +0.021 | probably better | 0.762 | 0.815 / 0.727 | 5 of 7 |
| **2e-5 (baseline)** | 0.733 | – | – | 0.734 | 0.713 / 0.787 | 5 of 7 |
| 3e-5 | 0.751 | +0.018 | probably better | 0.753 | 0.710 / 0.807 | 5 of 7 |
| 5e-5 | 0.093 | −0.640 | worse: training failed | 0.098 | 0.096 / 0.090 | 4 of 6 |
| 5e-5, seed 1 (stability check) | 0.734 | +0.001 | tie | 0.720 | – | 3 of 5 |

![Learning rate vs validation scores](../results/figures/tuning_learning_rate.png)
![Training curves of the learning-rate runs](../results/figures/curves_learning_rate.png)

- **Higher rates learn faster.** After epoch 2, validation macro-F1 is 0.00 at 1e-5, 0.29 at 2e-5 and 0.62 at 3e-5.
- **5e-5 is unstable.** With seed 42, training loss stalls at about 0.07 from epoch 2, roughly the loss of predicting
  each label's base rate while ignoring the text. The model learns only choice of law (F1 0.74), whose wording is the
  most fixed. Run again with seed 1, it trains normally (0.734) but overfits soonest: macro-F1 drops from 0.734 to
  0.698 within two epochs after its best epoch. So 5e-5 failed in 1 of 2 runs and gave no gain when it worked, which
  matches the instability of BERT fine-tuning described by Mosbach et al. (2021).
- **1e-5 and 3e-5 both beat the baseline** by slightly more than the noise. They tie with each other (0.004 apart)
  but behave differently: 1e-5 is cautious (precision 0.815, recall 0.727), and 3e-5 flags more (precision 0.710,
  recall 0.807, lowest validation loss).
- Per label, 1e-5 gains most on liability (+0.08) and unilateral change (+0.09) and loses on content removal (−0.11);
  3e-5 gains most on choice of law (+0.11).
- The learning rate changes how fast the model overfits, not how much: every working run has a training/validation
  gap of about 0.20 at the kept epoch.

**Recommendation for the final model: 3e-5**, trained with two seeds, keeping the better run on validation. It ties
with 1e-5 on macro-F1, and its higher recall matters more for our use case, because missing an unfair clause is
worse than a false alarm. If class weighting already raises recall a lot, 1e-5 may combine better, so the final
notebook should compare both.

## 6. More training data (instructor's feedback)

Our instructor noted that LexGLUE alone might not be enough training data. The rare labels agree: arbitration has 28
training sentences, jurisdiction 34, choice of law 39, and these have the lowest validation F1.

**Source.** The CLAUDETTE group later annotated 25 Terms of Service again, with the same categories, in English,
German, Italian and Polish (Drawzeski et al., 2021; on Hugging Face as `joelniklaus/online_terms_of_service`, CC BY-NC
2.5, non-commercial use). We use the 6,831 English sentences.

**Making it match LexGLUE** (`tn.load_extra`):
- *Same 8 labels, still multi-label.* A sentence gets a label only if it is tagged potentially or clearly unfair, as in
  LexGLUE. A clearly fair clause on an unfair topic (e.g. a consumer may still sue at home) stays fair: a useful hard
  negative. The corpus's ninth topic (privacy included) is not one of our labels and is dropped.
- *No leakage.* Both corpora come from the same CLAUDETTE collection, so many sentences are in both, often punctuated
  differently. Every sentence whose character 3- to 5-gram TF-IDF similarity to any LexGLUE sentence is 0.8 or more
  is removed (2,556 sentences), so LexGLUE validation and test sentences cannot enter training.
- *A new test set.* Weebly, Yelp and Zynga are not in LexGLUE at all. Their 701 sentences become `test_new_tos`, and
  training sentences that repeat them, our new clauses or our edge cases are removed.

| | LTD | TER | CH | CR | USE | LAW | J | A | Fair | Sentences |
|---|---|---|---|---|---|---|---|---|---|---|
| LexGLUE train | 191 | 139 | 122 | 73 | 76 | 39 | 34 | 28 | 4,902 | 5,532 |
| Extra train | 89 | 49 | 33 | 19 | 15 | 19 | 18 | 14 | 2,672 | 2,908 |
| Gain | +47% | +35% | +27% | +26% | +20% | +49% | +53% | +50% | +55% | +53% |
| `test_new_tos` | 25 | 15 | 8 | 10 | 6 | 3 | 7 | 4 | 632 | 701 |

The runs below used 2,908 extra sentences. Once all our clauses were in, 3 more extra sentences turned out to be the
same clause as one of them and are now removed too, so the final model trains on 2,905.

**Do the labels mean the same thing?** 1,888 sentences (5+ words) appear word for word in both corpora. They have
identical labels in **97.5%** of cases, with Cohen's kappa 0.85-0.95 per label (arbitration 0.75, on 10 sentences).
The newer annotation marks limitation of liability slightly more often (17 sentences vs 2 the other way).

**Result.** Same baseline settings, only the training data changes, trained with both seeds:

| Training data | Seed 42 | Seed 1 | Mean macro-F1 | Mean precision / recall | Best epoch |
|---|---|---|---|---|---|
| LexGLUE (baseline) | 0.733 | 0.745 | 0.739 | 0.728 / 0.774 | 5 |
| LexGLUE + extra | 0.753 | 0.757 | **0.755** | 0.740 / 0.801 | 7 |

![LexGLUE only vs LexGLUE + extra data](../results/figures/curves_extra_data.png)

- The mean gain (+0.016) is above the run-to-run noise, both extra-data runs beat both baseline runs, and the two
  seeds are closer together (0.004 vs 0.012 apart). Most of the gain is recall (+0.026).
- The rarest label gains most: arbitration +0.14 F1 (on 9 validation sentences). Termination +0.03; the other labels
  move within ±0.03, which is noise at 18-32 validation sentences.
- It does not fix overfitting: the train/validation gap stays at about 0.23 and validation loss is no lower. The
  extra sentences are more of the same kind of wording, not new kinds of clauses.

**Recommendation: train the final model with the extra data** (`extra_data=True`). Tuning comparisons stay against
the LexGLUE-only baseline, so nobody's tuning has to be redone.

## 7. Critical testing: where and why the model fails

A single macro-F1 hides how a model fails, so the baseline was tested three more ways. The final model gets the same
tests in the final evaluation.

**Edge cases** (`data/edge_cases.csv`): 55 sentences we wrote, in 11 categories, mostly as **minimal pairs** that
differ only in the detail deciding the label. A pair passes only if both sentences are right.

| Category | Tests | Right | Pairs passed |
|---|---|---|---|
| keyword_trap | Fair sentences with words of unfair types ("You can delete your account...") | 5/6 | – |
| negation | "We will **not** change these Terms without your explicit agreement" | 3/6 | 0/3 |
| who_acts | The same power given to the user instead of the provider | 5/6 | 2/3 |
| conditions | Notice, a reason or an appeal make suspension or removal fair | 5/6 | 2/3 |
| paraphrase | Unfair clauses without the usual keywords ("Swiss law applies to this agreement") | 0/8 | – |
| multi_label | Two or three unfair types in one sentence | 1/5 | – |
| long_sentence | The same termination clause at the start or after token 128 | 2/3 | 0/1 |
| local_law | The user's own province's law or courts (fair) vs a foreign one | 4/4 | 2/2 |
| out_of_scope | AI training, auto-renewal, ad sharing: not among the 8 types | 4/4 | – |
| informal | Chat-style English ("we can shut down ur account whenever we want") | 2/4 | – |
| cross_reference | "Section 14 explains how disputes are resolved" vs the clause itself | 3/3 | 1/1 |
| **All** | | **34/55** | **7/13** |

**Unseen documents** (`test_new_tos`): macro-F1 **0.762** (validation 0.733), so no drop on new companies from the
same period and annotation. The rare labels have only 3-7 sentences there, so per-label differences are noise.

**Validation slices** (`tn.slice_report`, `tn.label_confusion`):

| Slice | Sentences | Exact match | Flagged | Labels found |
|---|---|---|---|---|
| Fair, with words of an unfair type | 761 | 0.915 | 8.5% (false alarms) | – |
| Fair, without such words | 1,284 | 0.991 | 0.9% (false alarms) | – |
| Unfair, 1 label | 212 | 0.783 | 85% | 84% |
| Unfair, 2+ labels | 18 | 0.389 | 89% | 62% |
| Unfair, without the usual words of its label | 31 | 0.323 | 48% | 38% |
| Longer than 128 tokens | 39 | 1.000 | 23% | 100% |

**What this shows**
1. **The model relies on keywords.** It misses every paraphrase without the usual words (most with probability under
   0.05), and fair sentences containing those words are flagged 9 times as often as other fair sentences. Limitation
   of liability causes 37 of the 77 false labels on fair sentences.
2. **Negation and conditions are mostly ignored.** All three negation pairs fail; "we will not change these Terms
   without your explicit agreement" is flagged as unilateral change (0.61). A suspension clause made fair by a warning
   and an appeal is still flagged (0.86).
3. **Who holds the power is understood only partly.** "*You* may remove any content you post" is flagged as content
   removal (0.90), almost as confidently as the provider's version (0.94).
4. **Multi-label sentences lose labels.** 4 of 5 multi-label edge cases get only their most typical label (e.g.
   jurisdiction but not choice of law). Half of the content-removal sentences in validation are also labelled
   termination: the two usually share a sentence, and the model has not learned to separate them.
5. **Truncation creates a blind spot.** The same termination clause is found at the start of a long sentence (0.85)
   and invisible after token 128 (0.002). This rarely happens in LexGLUE, but long list-like ToS sentences exist.
6. **What works:** local law, cross-references and out-of-scope clauses are all handled correctly. Not flagging an
   AI-training clause is right under our labels, but a user might expect a warning: a limit of the label set.

The extra data helps these weaknesses only slightly (keyword false alarms 8.5% → 7.1%, paraphrases 32% → 35% exact
match, multi-label unchanged). More examples of the same wording do not teach meaning. What would help: training
examples that contrast negated and conditional versions of clauses, more multi-label examples, a longer `max_length`,
and per-label thresholds tuned on validation.

## 8. Challenges

- **A silent failure.** The 5e-5 run finished without any error message, but the model had learned only one label.
  It was caught by the per-label table and the automatic fit report ("underfitting"), and a second seed showed it was
  training instability rather than a bug in our code.
- **Small validation counts.** With 9 arbitration sentences, one sentence moves a label's F1 by about 0.1. We
  measured the run-to-run noise and judge every result against it, instead of trusting small differences.
- **Website text versus LexGLUE text.** Characters like curly quotes and ™ silently became `[UNK]`. A check in the
  notebook found this, and the cleaning step fixes it for everyone's clauses.
- **Overlap between datasets.** The extra corpus shares 2,556 of its 6,182 English sentences with LexGLUE, often
  with different punctuation or small edits, so exact matching was not enough. Character n-gram similarity found
  them, which kept LexGLUE validation and test sentences out of training.
- **Our own clauses were not as new as they looked.** The check against LexGLUE first compared exact text and found
  nothing, because LexGLUE spaces out its punctuation. Using the same similarity rule as for the extra data found 22
  clauses that LexGLUE already contains (mostly Spotify, whose older ToS is in LexGLUE).
- **Library changes.** Transformers 5 removed the `warmup_ratio` setting that older tutorials use, so the shared code
  was written and tested against the exact versions in `requirements.txt`.

## References

- Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., & Androutsopoulos, I. (2020). LEGAL-BERT: The Muppets
  straight out of Law School. *Findings of EMNLP 2020*. https://aclanthology.org/2020.findings-emnlp.261/
- Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M., & Aletras, N. (2022).
  LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. *ACL 2022*. https://arxiv.org/abs/2110.00976
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding. *NAACL 2019*. https://arxiv.org/abs/1810.04805
- Drawzeski, K., Galassi, A., Jablonowska, A., Lagioia, F., Lippi, M., Micklitz, H.-W., Sartor, G., Tagiuri, G., &
  Torroni, P. (2021). A Corpus for Multilingual Analysis of Online Terms of Service. *Proceedings of the Natural Legal
  Language Processing Workshop 2021*, 1-8. https://aclanthology.org/2021.nllp-1.1/
- Lippi, M., et al. (2019). CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service.
  *Artificial Intelligence and Law*, 27, 117-139. https://arxiv.org/abs/1805.01217
- Mosbach, M., Andriushchenko, M., & Klakow, D. (2021). On the Stability of Fine-tuning BERT: Misconceptions,
  Explanation, and Strong Baselines. *ICLR 2021*. https://arxiv.org/abs/2006.04884
