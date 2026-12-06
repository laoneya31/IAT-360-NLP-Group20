# Detecting Unfair Clauses in Terms of Service with Legal-BERT

IAT 360 NLP Project, Group 20: Daksh Kashyap (301467170), Jasper Yang (301617558), Lavanya Sharma (301638551),
Zainab Shakeel (301464171). Option 1: fine-tuning an NLP model.

Almost nobody reads the Terms of Service (ToS) before clicking *I agree*. We fine-tune
[Legal-BERT](https://huggingface.co/nlpaueb/legal-bert-base-uncased) to read a ToS sentence by sentence and flag
clauses that may be unfair to users. This is **supervised, multi-label text classification** with eight labels:
limitation of liability, unilateral termination, unilateral change, content removal, contract by using, choice of law,
jurisdiction and arbitration. A sentence with no label is fair. The model could run in a browser extension that
highlights risky clauses before someone agrees.

We train on [LexGLUE UNFAIR-ToS](https://huggingface.co/datasets/coastalcph/lex_glue) and test on it, on a balanced
version of its test set, and on **our own balanced test set** of about 200 sentences from current ToS of apps students
use.

## Notebooks

All work runs in Colab. Each member owns one notebook, so nobody edits the same file.

| Owner | Notebook | Covers | Open |
|---|---|---|---|
| Daksh | [Data exploration, setup, learning rate](notebooks/Daksh_DataExploration_Setup_LearningRate.ipynb) | Environment, dataset and label exploration, test-set design and checks, baseline, run-to-run noise, `learning_rate` tuning | [Colab](https://colab.research.google.com/github/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Daksh_DataExploration_Setup_LearningRate.ipynb) |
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
5. **Lavanya:** final evaluation of `baseline` and `final` on the three test sets.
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
- **Tune on validation only.** The three test sets are for `baseline` and `final` only; `tn.evaluate_run` refuses
  other runs.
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
| Batch size 8 / 32 / 64 | Jasper | | | | | | |
| Max length 64 / 256 / 512 | Lavanya | | | | | | |
| Class weighting 0.25 / 0.5 / 1.0 | Zainab | | | | | | |
| `final` | Group | best combination | | | | | |

Learning-rate finding: 1e-5 and 3e-5 are probably better than 2e-5 (a tie with each other), and 5e-5 is unstable.
Recommendation for the final model: 3e-5, trained with two seeds
([details](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/report/Daksh_DataExploration_and_LearningRate.md)).

## Repository layout

```
src/tos_nlp.py            Shared code: data, training with early stopping, metrics, saving, comparison plots
notebooks/                One Colab notebook per member
data/new_clauses/         Our labelled clauses from current ToS (one CSV per member) + template and example
docs/LABELLING_GUIDE.md   How to collect and label clauses, label definitions
docs/DATA_SOURCES.md      Dataset, model and tool links, licences and citations
results/metrics/          One JSON per run and split: settings, epochs, all metrics
results/logs/             Per-epoch training log of each run
results/predictions/      Validation probabilities of each run (for analysis without the model)
results/figures/          Figures for the report
report/                   Report outline and section drafts
```

Models (about 420 MB each) are in the group Drive folder `weights/`, not on GitHub. Data and model licences are in
[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
