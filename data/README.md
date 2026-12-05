# Data

**Training, validation and LexGLUE test data** are downloaded from Hugging Face in each notebook
(`tn.load_lexglue()`), so they are not stored here. See [docs/DATA_SOURCES.md](../docs/DATA_SOURCES.md).

**Our own test set** is in `new_clauses/`: one CSV per member, `<member>_<app>.csv`, about 50 labelled sentences from
current Terms of Service. How to collect and label them: [docs/LABELLING_GUIDE.md](../docs/LABELLING_GUIDE.md).

| File | Content |
|---|---|
| `new_clauses/_template.csv` | Empty file with the right columns: copy it to start |
| `new_clauses/_example.csv` | Five rows written by us to show the format. Not data: files starting with `_` are skipped |
| `new_clauses/<member>_<app>.csv` | Each member's labelled clauses |

Full copies of each ToS, as PDF with the date, are kept in the group Drive folder `tos_raw/`.
