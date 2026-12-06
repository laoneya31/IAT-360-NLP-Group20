# Daksh: dataset exploration, test-set design, training setup and learning-rate tuning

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

1. **Our own clauses from current ToS.** Each member labels about 50 sentences from the current (Canadian) ToS of
   an app students use: 5 per unfair type and 10 fair ones, so the group's set has 20 sentences per unfair type and
   40 fair, instead of LexGLUE's 89% fair. These test whether the model still works on today's wording. The rules
   that keep it a fair test are in the
   [labelling guide](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/docs/LABELLING_GUIDE.md): clauses are
   chosen by reading the ToS, never by running the model; 10 clauses per member are labelled again by another member
   (Cohen's kappa); every file is checked automatically (missing values, unknown labels, duplicates, sentences copied
   from LexGLUE, quota).
2. **A balanced LexGLUE test set**: all 172 unfair test sentences plus 172 random fair ones. On it, flagging
   nothing scores 50% accuracy instead of 89%.

Both are used only for the baseline and the final model, never for tuning.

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

## 6. Challenges

- **A silent failure.** The 5e-5 run finished without any error message, but the model had learned only one label.
  It was caught by the per-label table and the automatic fit report ("underfitting"), and a second seed showed it was
  training instability rather than a bug in our code.
- **Small validation counts.** With 9 arbitration sentences, one sentence moves a label's F1 by about 0.1. We
  measured the run-to-run noise and judge every result against it, instead of trusting small differences.
- **Website text versus LexGLUE text.** Characters like curly quotes and ™ silently became `[UNK]`. A check in the
  notebook found this, and the cleaning step fixes it for everyone's clauses.
- **Library changes.** Transformers 5 removed the `warmup_ratio` setting that older tutorials use, so the shared code
  was written and tested against the exact versions in `requirements.txt`.

## References

- Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., & Androutsopoulos, I. (2020). LEGAL-BERT: The Muppets
  straight out of Law School. *Findings of EMNLP 2020*. https://aclanthology.org/2020.findings-emnlp.261/
- Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M., & Aletras, N. (2022).
  LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. *ACL 2022*. https://arxiv.org/abs/2110.00976
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding. *NAACL 2019*. https://arxiv.org/abs/1810.04805
- Lippi, M., et al. (2019). CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service.
  *Artificial Intelligence and Law*, 27, 117-139. https://arxiv.org/abs/1805.01217
- Mosbach, M., Andriushchenko, M., & Klakow, D. (2021). On the Stability of Fine-tuning BERT: Misconceptions,
  Explanation, and Strong Baselines. *ICLR 2021*. https://arxiv.org/abs/2006.04884
