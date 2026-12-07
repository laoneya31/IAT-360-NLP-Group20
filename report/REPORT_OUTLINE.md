# Report outline

The NLP project (Option 1) is graded with the CV project rubric, with two NLP changes: **epochs do not count as a
hyperparameter** (stop them for the balance between over- and underfitting), and we must **create or use a balanced
dataset for our use case to test the model**. The report is a PDF on Canvas, and every link in it must work.

| Section | Marks | Owner (suggested) | Must include | Material |
|---|---|---|---|---|
| Overall structure and citations | 0.5 | All | Project name, group name, names and student numbers, GitHub link, citations for data, model, code, tools | [DATA_SOURCES.md](../docs/DATA_SOURCES.md) |
| Introduction | 0.5 | Lavanya | One paragraph: the problem, supervised multi-label text classification, use case, target users, devices (browser extension, phone app) | README |
| Dataset report | 2.5 | Daksh, Lavanya | The 8 labels (multi-label, no binary shortcut). LexGLUE: source, licence, labels, statistics and imbalance. Extra training data (instructor's feedback): source, licence, label mapping, overlap removal, label agreement. Our clauses: how collected and labelled, quota, examples with labels, agreement. Bias and privacy | [Daksh: exploration and test-set design](Daksh_DataExploration_and_LearningRate.md), [labelling guide](../docs/LABELLING_GUIDE.md), Lavanya's agreement section |
| Bias, privacy, ethics | part of dataset | Zainab | EU-law labels vs Canadian law; older ToS of big platforms; no AI-training clauses; users treating flags as legal advice; missed clauses (false negatives) | Proposal, Zainab's notebook |
| Training report: baseline | 2.5 | Daksh, Jasper | Training screenshots (epoch tables), metrics, under- or overfitting with concrete fixes, early stopping | [Daksh report](Daksh_DataExploration_and_LearningRate.md), Jasper's notebook |
| Training report: examples | part of training | Jasper | Correct and incorrect examples and why the model failed | Jasper's notebook |
| Tuning comparison | part of training | All | Each member's three values against the baseline, judged against run-to-run noise | Each notebook; `results/figures/` |
| Critical testing | part of training | Daksh, Lavanya | Instructor's feedback: edge cases by category and minimal pair, unseen ToS, failure slices (keyword traps, paraphrases, multi-label, long sentences), which labels get mixed up; baseline vs final | [Daksh report, section 7](Daksh_DataExploration_and_LearningRate.md), Lavanya's notebook |
| Best and final model | part of training | Zainab, Lavanya | Which combination won and why (with extra data); final test results on all test sets | Zainab's and Lavanya's notebooks |
| Challenges | part of training | All | What went wrong and how it was solved | Each member's notes |

## Submission checklist

- [x] Shared code, baseline settings and early stopping (`src/tos_nlp.py`)
- [x] Dataset exploration and label analysis (Daksh's notebook, sections 2-3)
- [x] Test-set design, label checks, balanced LexGLUE test set (Daksh's notebook, section 4)
- [x] Baseline trained and evaluated on validation; run-to-run noise measured (Daksh's notebook, section 6)
- [x] Learning-rate tuning (Daksh's notebook, section 7); recommendation for the final model: 3e-5, two seeds
- [x] Daksh's notebook saved with outputs; his runs' results committed to `results/`
- [x] Extra training data added and tested (Daksh's notebook, section 8): +0.016 macro-F1, use it for the final model
- [x] Edge cases written (`data/edge_cases.csv`) and the baseline critically tested (Daksh's notebook, section 9)
- [ ] Group review of the edge-case labels
- [ ] About 50 labelled clauses per member in `data/new_clauses/`, validated, quota met
- [ ] 10 clauses per member double-labelled; agreement reported
- [ ] Batch size, max length and class-weight tuning
- [ ] Final model trained (with `extra_data=True`); baseline and final evaluated on `test`, `test_balanced`,
      `test_new_tos`, `new_clauses`, `edge_cases`; edge-case report compared
- [ ] Correct and incorrect examples shown
- [ ] Every notebook saved to GitHub with its outputs; `results/` committed
- [ ] Final model weights: the Drive `weights/` folder shared as "Anyone with the link can view", link in the report
- [ ] Use of AI tools disclosed in the report, if the course asks for it
- [ ] Links in the PDF checked in a private browser window
