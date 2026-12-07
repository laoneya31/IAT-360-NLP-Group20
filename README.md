# Detecting Unfair Clauses in Terms of Service with Legal-BERT

IAT 360 NLP Project, Group 20: Daksh Kashyap (301467170), Jasper Yang (301617558), Lavanya Sharma (301638551),
Zainab Shakeel (301464171). Option 1: fine-tuning an NLP model.

Almost nobody reads the Terms of Service (ToS) before clicking *I agree*. We fine-tune
[Legal-BERT](https://huggingface.co/nlpaueb/legal-bert-base-uncased) to read a ToS sentence by sentence and flag
clauses that may be unfair to users. This is **supervised, multi-label text classification** with all eight labels of
the dataset (one sentence can have several):

| Code | Label | Code | Label |
|---|---|---|---|
| LTD | Limitation of liability | USE | Contract by using |
| TER | Unilateral termination | LAW | Choice of law |
| CH | Unilateral change | J | Jurisdiction |
| CR | Content removal | A | Arbitration |

A sentence with no label is fair. The model could run in a browser extension that highlights risky clauses before
someone agrees.

**Training data:** [LexGLUE UNFAIR-ToS](https://huggingface.co/datasets/coastalcph/lex_glue) (5,532 sentences), plus
2,908 sentences from a second expert-annotated corpus with the same labels
([Drawzeski et al., 2021](https://huggingface.co/datasets/joelniklaus/online_terms_of_service)), with every sentence
that is also in LexGLUE removed.

**Test sets** (baseline and final model only): the LexGLUE test set and a balanced version of it; `test_new_tos`, 701
sentences from 3 ToS that are in no training data; **our own balanced test set** of about 200 sentences from current
ToS of apps students use; and 55 **edge cases** we wrote to find where the model fails (negation, paraphrases,
multi-label sentences, long sentences, and more).

## Notebooks

All work runs in Colab. Each member owns one notebook, so nobody edits the same file.

| Owner | Notebook | Covers | Open |
|---|---|---|---|
| Daksh | [Data exploration, setup, learning rate](notebooks/Daksh_DataExploration_Setup_LearningRate.ipynb) | Environment, dataset and label exploration, test-set design and checks, baseline, run-to-run noise, `learning_rate` tuning, extra training data, critical testing (edge cases, unseen ToS, failure slices) | [Colab](https://colab.research.google.com/github/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Daksh_DataExploration_Setup_LearningRate.ipynb) |
| Jasper | [Baseline analysis, batch size](notebooks/Jasper_Baseline_BatchSize.ipynb) | Baseline analysis, correct and incorrect examples, `batch_size` tuning | [Colab](https://colab.research.google.com/github/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Jasper_Baseline_BatchSize.ipynb) |
| Lavanya | [Labels, max length, final evaluation](notebooks/Lavanya_Labels_MaxLength_FinalEvaluation.ipynb) | Labelling guide and agreement, `max_length` tuning, final test evaluation | [Colab](https://colab.research.google.com/github/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Lavanya_Labels_MaxLength_FinalEvaluation.ipynb) |
| Zainab | [ToS collection, class weights, final model](notebooks/Zainab_ToSCollection_ClassWeights_FinalModel.ipynb) | Collecting current ToS, `pos_weight_power` tuning, final model | [Colab](https://colab.research.google.com/github/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Zainab_ToSCollection_ClassWeights_FinalModel.ipynb) |

Jasper's, Lavanya's and Zainab's notebooks are templates: their code cells are ready to run, and each *TODO* cell is
for that member's own analysis. Who does what follows our proposal; swap sections between notebooks if you agree to.

## Order of work

1. **Everyone:** label about 50 clauses from your app's current ToS, following the
   [labelling guide](docs/LABELLING_GUIDE.md), and save `data/new_clauses/<member>_<app>.csv`.
2. **Daksh:** baseline and run-to-run noise. Done: results are in `results/`, the model is on the group Drive.
3. **Everyone:** tune your hyperparameter. All runs compare against that one baseline on the validation set.
4. **Group:** choose the best combination; Zainab trains `final`.
5. **Lavanya:** final evaluation of `baseline` and `final` on all test sets, including the edge cases.
6. **Everyone:** report and presentation ([outline](report/REPORT_OUTLINE.md)).

## Running a notebook

1. **One-time:** in Google Drive, right-click the group folder in *Shared with me* and choose
   **Organize > Add shortcut** into My Drive. The code finds it by its Drive id, whatever it is called.
2. Open your notebook from the table above and choose **Runtime > Change runtime type > T4 GPU**.
3. Run the cells from the top. They clone this repo and download the dataset and Legal-BERT.
4. Save with **File > Save a copy in GitHub**, so markers see your outputs. Commit only your own notebook.
5. The last cell downloads `results_for_github.zip`. Unzip it at the top of the repo, so files land in `results/`,
   and commit.

A finished run is never trained twice: `tn.train_run` loads its saved results instead. To check your cells without
using GPU time, run `tn.set_quick_check(True)` first (tiny runs saved to a scratch folder).

## Rules that keep results comparable

- Train only through `tn.train_run(name, owner, overrides={...})`, and change only your own hyperparameter.
- Do not edit `BASELINE` in `src/tos_nlp.py` without telling the group: it would invalidate every comparison.
- **Epochs are not a hyperparameter** (rubric). Every run trains for up to 10 epochs with early stopping
  (patience 2 on validation macro-F1), and keeps its best epoch.
- **Tune on validation only.** The test sets (`tn.TEST_SPLITS`) are for `baseline` and `final` only;
  `tn.evaluate_run` refuses other runs.
- A tuning result only beats the baseline if the gap is larger than the run-to-run noise, `tn.seed_noise()`.

| Member | Hyperparameter | Baseline | Values |
|---|---|---|---|
| Daksh | `learning_rate` | 2e-5 | 1e-5, 3e-5, 5e-5 |
| Jasper | `batch_size` | 16 | 8, 32, 64 |
| Lavanya | `max_length` | 128 | 64, 256, 512 |
| Zainab | `pos_weight_power` (class weighting) | 0 | 0.25, 0.5, 1.0 |

These are in `TUNING_PLAN` in `src/tos_nlp.py`. Other supported settings: `weight_decay`, `warmup_ratio`, `dropout`.

## Results so far (validation set)

Validation macro-F1 is the main metric. Run-to-run noise (same settings, different seed) is **0.012**, so smaller
differences from the baseline count as ties. Numbers come from `results/metrics/`; update this table as runs finish.

| Run | Member | Change | Macro-F1 | Micro-F1 | Unfair-clause F1 | Best epoch | Verdict |
|---|---|---|---|---|---|---|---|
| Untrained Legal-BERT | Daksh | no fine-tuning | 0.025 | 0.026 | 0.184 | – | floor |
| `baseline` | (shared) | – | 0.733 | 0.734 | 0.783 | 5 of 7 | – |
| `baseline_seed1` | Daksh | seed 1 | 0.745 | 0.747 | 0.814 | 5 of 7 | noise check |
| `learning_rate_1e-05` | Daksh | lr 1e-5 | 0.755 | 0.762 | 0.822 | 5 of 7 | better |
| `learning_rate_3e-05` | Daksh | lr 3e-5 | 0.751 | 0.753 | 0.805 | 5 of 7 | better |
| `learning_rate_5e-05` | Daksh | lr 5e-5 | 0.093 | 0.098 | 0.130 | 4 of 6 | worse (training failed) |
| `learning_rate_5e-05_seed1` | Daksh | lr 5e-5, seed 1 | 0.734 | 0.720 | 0.795 | 3 of 5 | tie (stability check) |
| `extra_data` | Daksh | + 2,908 extra training sentences | 0.753 | 0.742 | 0.789 | 7 of 9 | better |
| `extra_data_seed1` | Daksh | + extra data, seed 1 | 0.757 | 0.751 | 0.805 | 7 of 9 | better (mean of 2 seeds +0.016) |
| `batch_size_8` | Jasper | batch 8 | 0.749 | 0.755 | 0.814 | 5 of 7 | better (small) |
| `batch_size_32` | Jasper | batch 32 | 0.748 | 0.753 | 0.808 | 5 of 7 | better (small) |
| `batch_size_64` | Jasper | batch 64 | 0.000 | 0.000 | 0.000 | 1 of 3 | worse (underfit) |
| `max_length_64` | Lavanya | max length 64 | 0.723 | 0.722 | 0.780 | 5 of 7 | tie |
| `max_length_256` | Lavanya | max length 256 | 0.761 | 0.766 | 0.828 | 5 of 7 | better |
| `max_length_256_seed1` | Lavanya | max length 256, seed 1 | 0.737 | 0.745 | 0.806 | 6 of 8 | tie (mean of 2 seeds +0.010) |
| `max_length_512` | Lavanya | max length 512 | 0.741 | 0.736 | 0.801 | 4 of 6 | tie |
| Class weighting 0.25 / 0.5 / 1.0 | Zainab | | | | | | |
| `final` | Group | best combination | | | | | |

Learning-rate finding: 1e-5 and 3e-5 are probably better than 2e-5 (a tie with each other), and 5e-5 is unstable.
Recommendation for the final model: 3e-5, trained with two seeds. The extra training data is also better (both seeds
beat both baseline seeds), so the final model should use `extra_data=True`
([details](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/report/Daksh_DataExploration_and_LearningRate.md)).

Max-length finding: no value beats 128 by more than the noise. 256 looked better in one run (+0.027), but the same
settings with seed 1 scored 0.737, so the two-seed mean (0.749) ties the baseline's (0.739). 64 and 512 are ties.
Recommendation for the final model: keep `max_length=128`
([details](notebooks/Lavanya_Labels_MaxLength_FinalEvaluation.ipynb)).

Critical testing of the baseline: it scores 0.762 macro-F1 on unseen ToS, but only 34 of 55 edge cases are right. It
relies on keywords: it misses unfair clauses worded without them (0 of 8), ignores negation (0 of 3 pairs), and often
gives a multi-label sentence only one of its labels.

## Repository layout

```
src/tos_nlp.py            Shared code: data, training with early stopping, metrics, saving, comparison plots
notebooks/                One Colab notebook per member
data/new_clauses/         Our labelled clauses from current ToS (one CSV per member) + template and example
data/edge_cases.csv       Our edge cases: invented sentences testing one weakness each, mostly minimal pairs
docs/LABELLING_GUIDE.md   How to collect and label clauses, label definitions
docs/DATA_SOURCES.md      Dataset, model and tool links, licences and citations
results/metrics/          One JSON per run and split: settings, epochs, all metrics
results/logs/             Per-epoch training log of each run
results/predictions/      Validation (and baseline/final test) probabilities of each run
results/figures/          Figures for the report
report/                   Report outline and section drafts
```

Models (about 420 MB each) are in the group Drive folder `weights/`, not on GitHub. Data and model licences are in
[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
