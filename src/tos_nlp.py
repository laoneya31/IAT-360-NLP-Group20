"""Shared code for IAT 360 Group 20: detecting unfair clauses in Terms of Service with Legal-BERT.

Every notebook imports this module, so all four members load the data, train, score and save results in exactly
the same way. A tuning run differs from the baseline only in the one hyperparameter its owner changes.

    import tos_nlp as tn
    tn.train_run("learning_rate_3e-05", "Daksh", overrides={"learning_rate": 3e-5})

Where things are saved:
    GitHub repo  results/   metrics (JSON), per-epoch logs and validation probabilities (CSV), figures (PNG)
    Team Drive   weights/   saved models (about 420 MB each, too big for GitHub)
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import time
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------------------------------
# Project constants
# ---------------------------------------------------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
NEW_CLAUSES = REPO / "data" / "new_clauses"
DRIVE_FOLDER_ID = "1tg_FgsqtWY2XL1AYXk46Vg75mA5M8r6N"  # the group's shared Google Drive folder

CHECKPOINT = "nlpaueb/legal-bert-base-uncased"
DATASET = ("coastalcph/lex_glue", "unfair_tos")

# Label order is the order of the ClassLabel in LexGLUE unfair_tos. Codes are the CLAUDETTE abbreviations.
LABELS = ["Limitation of liability", "Unilateral termination", "Unilateral change", "Content removal",
          "Contract by using", "Choice of law", "Jurisdiction", "Arbitration"]
CODES = ["LTD", "TER", "CH", "CR", "USE", "LAW", "J", "A"]
NUM_LABELS = len(LABELS)
FAIR = "Fair"
MEMBERS = ["Daksh", "Jasper", "Lavanya", "Zainab"]

# Our own test set: about 50 clauses per member, balanced across the 8 unfair types, plus fair clauses.
QUOTA_PER_LABEL = 5   # clauses per unfair type, per member (a clause with two labels counts for both)
QUOTA_FAIR = 10       # fair clauses per member
NEW_CLAUSE_COLUMNS = ["clause_id", "member", "app", "region", "source_url", "retrieved", "section", "text", "labels",
                      "reviewer", "review_labels", "notes"]
REQUIRED_COLUMNS = ["clause_id", "member", "app", "source_url", "retrieved", "text", "labels"]

# The baseline every tuning run is compared against. Do not change it without telling the group: it would make
# everyone's comparison invalid. Reasons for each value are in the Daksh notebook, section 5.
BASELINE = dict(
    learning_rate=2e-5,      # BERT paper fine-tuning range is 2e-5 to 5e-5; LexGLUE used 3e-5
    batch_size=16,           # course notebook value; fits a T4 easily at 128 tokens
    max_length=128,          # truncates 1.3% of training sentences (99th percentile is 140 tokens)
    weight_decay=0.01,       # standard AdamW value for BERT fine-tuning
    warmup_ratio=0.1,        # 10% linear warm-up, then linear decay
    dropout=0.1,             # Legal-BERT's own pre-training dropout
    pos_weight_power=0.0,    # 0 = plain BCE loss; >0 up-weights rare labels by (negatives/positives) ** power
    max_epochs=10,           # upper limit only: early stopping decides the real number of epochs
    patience=2,              # stop after 2 epochs without a better validation macro-F1
    threshold=0.5,           # a label is predicted when its sigmoid probability is >= 0.5
    seed=42,
    extra_data=False,        # True adds the extra CLAUDETTE sentences to the LexGLUE training set (load_extra)
)
TUNABLE = ("learning_rate", "batch_size", "max_length", "weight_decay", "warmup_ratio", "dropout", "pos_weight_power",
           "extra_data")
SELECTION_METRIC = "macro_f1"  # validation macro-F1 over the 8 unfair labels: picks the epoch and compares runs

# One hyperparameter per member, three values each, none shared (assignment rule). Agreed values go here so that
# run_status() can track them. Epochs are not allowed as a hyperparameter (rubric): early stopping sets them.
TUNING_PLAN = {
    "Daksh": ("learning_rate", [1e-5, 3e-5, 5e-5]),
    "Jasper": ("batch_size", [8, 32, 64]),
    "Lavanya": ("max_length", [64, 256, 512]),
    "Zainab": ("pos_weight_power", [0.25, 0.5, 1.0]),
}
KEEP_WEIGHTS = ("baseline", "final")  # only these models are saved to Drive; tuning runs keep metrics only

# Extra training data (professor's feedback: LexGLUE alone may not be enough). The English part of the newer,
# multilingual CLAUDETTE corpus: 25 Terms of Service re-annotated with the same 8 categories (Drawzeski et al., 2021).
EXTRA_DATASET = "joelniklaus/online_terms_of_service"
EXTRA_UNFAIR_LEVELS = ("potentially_unfair", "clearly_unfair")  # LexGLUE also labels potentially or clearly unfair
NEAR_DUPLICATE = 0.8  # character n-gram cosine similarity from which two sentences count as the same clause

# Edge cases: short invented sentences, each testing one known weakness (data/edge_cases.csv)
EDGE_CASES = REPO / "data" / "edge_cases.csv"

# Test sets are only for the baseline and the final model. Tuning compares runs on the validation set.
#   test, test_balanced   LexGLUE test set, and its balanced version
#   test_new_tos          3 Terms of Service that are not in LexGLUE at all (Weebly, Yelp, Zynga), from the extra corpus
#   new_clauses           our own labelled clauses from current ToS
#   edge_cases            our invented edge cases
TEST_SPLITS = ("test", "test_balanced", "test_new_tos", "new_clauses", "edge_cases")

_QUICK_CHECK = False


def set_quick_check(on: bool = True):
    """Quick-check mode: every run trains for 1 epoch on 256 sentences and saves to a scratch folder.

    Use it to check that a notebook's cells work before spending GPU time. Nothing it produces is a result.
    """
    global _QUICK_CHECK
    _QUICK_CHECK = bool(on)
    print(f"Quick check ON: tiny runs saved to {_scratch()}, not results." if on else "Quick check OFF.")


def run_name(param: str, value) -> str:
    """Standard run name for a tuning run, e.g. run_name('learning_rate', 3e-5) -> 'learning_rate_3e-05'."""
    return f"{param}_{value:g}" if isinstance(value, float) else f"{param}_{value}"


# ---------------------------------------------------------------------------------------------------------------------
# Environment and storage
# ---------------------------------------------------------------------------------------------------------------------

def environment() -> dict:
    """Library versions and GPU, printed at the top of every notebook so results can be reproduced."""
    import sklearn
    import torch
    import transformers
    import datasets
    info = {
        "torch": torch.__version__, "transformers": transformers.__version__, "datasets": datasets.__version__,
        "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)",
    }
    for k, v in info.items():
        print(f"{k:<13} {v}")
    return info


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU. In Colab choose Runtime > Change runtime type > T4 GPU, then run again.")


def _drive_id(path) -> str | None:
    try:
        return os.getxattr(str(path), "user.drive.id").decode()
    except Exception:
        return None


_DRIVE_CACHE: list[Path] = []


def find_team_drive() -> Path | None:
    """The group's shared Drive folder, if Drive is mounted. Override with the TEAM_DRIVE environment variable."""
    if _DRIVE_CACHE and _DRIVE_CACHE[0].is_dir():
        return _DRIVE_CACHE[0]
    found = _search_team_drive()
    if found:
        _DRIVE_CACHE[:] = [found]
    return found


def _search_team_drive() -> Path | None:
    if os.environ.get("TEAM_DRIVE") and Path(os.environ["TEAM_DRIVE"]).is_dir():
        return Path(os.environ["TEAM_DRIVE"])
    # A folder shared with you and added to My Drive as a shortcut
    for p in glob.glob(f"/content/drive/.shortcut-targets-by-id/{DRIVE_FOLDER_ID}/*"):
        if os.path.isdir(p):
            return Path(p)
    # A folder you own: search two levels of My Drive for the folder's Drive id
    root = Path("/content/drive/MyDrive")
    if root.is_dir():
        level1 = [p for p in root.iterdir() if p.is_dir()]
        for p in level1:
            if _drive_id(p) == DRIVE_FOLDER_ID:
                return p
        for parent in level1:
            try:
                for p in parent.iterdir():
                    if p.is_dir() and _drive_id(p) == DRIVE_FOLDER_ID:
                        return p
            except OSError:
                continue
    return None


def _scratch() -> Path:
    return Path("/content/quick_check") if Path("/content").exists() else REPO / ".quick_check"


def results_root() -> Path:
    return _scratch() / "results" if _QUICK_CHECK else RESULTS


def weights_root() -> Path:
    if _QUICK_CHECK:
        return _scratch() / "weights"
    drive = find_team_drive()
    return drive / "weights" if drive else Path("/content/weights")


def _drive_results() -> Path | None:
    drive = None if _QUICK_CHECK else find_team_drive()
    return drive / "results" if drive else None


def _paths(name: str, root: Path | None = None) -> dict:
    root = root or results_root()
    return {"metrics": root / "metrics", "logs": root / "logs", "predictions": root / "predictions",
            "figures": root / "figures"}


def _write(rel: str, writer):
    """Write a result file to the repo results folder and, when Drive is mounted, to Drive/results as a backup."""
    roots = [results_root()] + ([_drive_results()] if _drive_results() else [])
    for root in roots:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        writer(path)
    return roots[0] / rel


def _find(rel: str) -> Path | None:
    """Look for a result file in the repo first, then in the Drive backup (a teammate may not have committed yet).

    In quick-check mode the scratch folder comes first, then the real results, which are read but never written:
    a template can then be checked end to end against the real baseline without touching any result.
    """
    roots = [results_root()]
    if _QUICK_CHECK:
        drive = find_team_drive()
        roots += [RESULTS, drive / "results" if drive else None]
    else:
        roots.append(_drive_results())
    for root in roots:
        if root and (root / rel).exists():
            return root / rel
    return None


def save_figure(fig, filename: str) -> Path:
    path = _write(f"figures/{filename}", lambda p: fig.savefig(p, dpi=150, bbox_inches="tight"))
    print("saved", path.relative_to(REPO) if path.is_relative_to(REPO) else path)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------

def to_multi_hot(label_ids) -> list[float]:
    y = [0.0] * NUM_LABELS
    for i in label_ids:
        y[int(i)] = 1.0
    return y


def load_lexglue():
    """LexGLUE unfair_tos with a multi-hot `labels` column (8 floats) and the original ids kept in `label_ids`."""
    from datasets import load_dataset
    ds = load_dataset(*DATASET)
    ds = ds.rename_column("labels", "label_ids")
    ds = ds.map(lambda b: {"labels": [to_multi_hot(ids) for ids in b["label_ids"]],
                           "text": [t.strip() for t in b["text"]]}, batched=True)
    return ds


def balanced_test(test_split, seed: int = 42):
    """Balanced version of the LexGLUE test set: every unfair sentence plus the same number of random fair ones.

    The full test set is 89% fair, so a model that never flags anything already scores 89% accuracy on it.
    """
    unfair = [i for i, ids in enumerate(test_split["label_ids"]) if len(ids) > 0]
    fair = [i for i, ids in enumerate(test_split["label_ids"]) if len(ids) == 0]
    rng = np.random.default_rng(seed)
    keep = sorted(unfair + rng.choice(fair, size=len(unfair), replace=False).tolist())
    return test_split.select(keep)


_PUNCT = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        " ": " "})


def normalise(text: str) -> str:
    """Clean a clause the way LexGLUE's text looks: plain quotes, single spaces, lower case.

    Spacing around punctuation is not changed: Legal-BERT's tokenizer splits punctuation itself, so "terms, at" and
    "terms , at" give the same tokens (checked in the Daksh notebook, section 4).
    """
    text = unicodedata.normalize("NFKC", str(text)).translate(_PUNCT)
    return re.sub(r"\s+", " ", text).strip().lower()


# A full stop after these is not the end of a sentence ("e.g. Apple", "Spotify AB, Inc. and")
_ABBREV = "".join(rf"(?<!\b{re.escape(a)})" for word in ["e.g.", "i.e.", "etc.", "inc.", "ltd.", "co.", "u.s.",
                                                          "no.", "vs.", "sec.", "corp.", "st."]
                  for a in {word, word.capitalize(), word.upper()})


def split_sentences(text: str) -> list[str]:
    """Split a pasted Terms of Service into sentence-level candidate clauses (LexGLUE is labelled per sentence).

    Each line is split into sentences (text copied from a web page has one paragraph, list item or heading per
    line). Headings are dropped: fragments under 4 words, or under 8 words without a full stop at the end.
    Semicolons do not end a sentence, as in LexGLUE.
    """
    out = []
    for line in str(text).splitlines():
        line = re.sub(r"\s+", " ", line).strip(" -*•\t")
        for sent in re.split(_ABBREV + r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", line):
            sent = sent.strip()
            words = len(sent.split())
            if words >= 8 or (words >= 4 and sent[-1:] in ".!?:"):
                out.append(sent)
    return out


def parse_labels(cell) -> list[int]:
    """'LTD; CH' or 'Limitation of liability, Unilateral change' -> [0, 2]. Empty, 'fair' or 'none' -> []."""
    if cell is None or (isinstance(cell, float) and math.isnan(cell)):
        return []
    text = str(cell).strip()
    if text.startswith("{") or text.startswith("["):  # Label Studio CSV export: {"choices": ["LTD", "CH"]}
        value = json.loads(text)
        cell = ";".join(value.get("choices", []) if isinstance(value, dict) else value)
    lookup = {c.lower(): i for i, c in enumerate(CODES)} | {n.lower(): i for i, n in enumerate(LABELS)}
    ids = []
    for part in re.split(r"[;,|]", str(cell)):
        part = part.strip().lower()
        if part in ("", "fair", "none", "-"):
            continue
        if part not in lookup:
            raise ValueError(f"unknown label {part!r}; use one of {CODES} (or leave empty for a fair clause)")
        ids.append(lookup[part])
    return sorted(set(ids))


def new_clause_files() -> list[Path]:
    """Members' labelled CSVs: data/new_clauses/*.csv in the repo, plus any on the team Drive not yet committed.

    Files starting with '_' (the example and template) are skipped.
    """
    files = {p.name: p for p in sorted(NEW_CLAUSES.glob("*.csv")) if not p.name.startswith("_")}
    drive = find_team_drive()
    if drive and (drive / "new_clauses").is_dir():
        for p in sorted((drive / "new_clauses").glob("*.csv")):
            if not p.name.startswith("_") and p.name not in files:
                files[p.name] = p
    return list(files.values())


def read_clause_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    df["file"] = Path(path).name
    df["row"] = range(2, len(df) + 2)  # row number as seen in a spreadsheet (row 1 is the header)
    return df


def load_new_clauses(files=None) -> pd.DataFrame:
    """All members' labelled clauses in one table, with parsed `label_ids`, multi-hot `y` and normalised `text`."""
    files = new_clause_files() if files is None else [Path(f) for f in files]
    if not files:
        return pd.DataFrame(columns=NEW_CLAUSE_COLUMNS + ["file", "label_ids", "y", "raw_text"])
    df = pd.concat([read_clause_csv(f) for f in files], ignore_index=True)
    for col in NEW_CLAUSE_COLUMNS:
        if col not in df:
            df[col] = ""
    df["raw_text"] = df["text"]
    df["text"] = df["text"].map(normalise)
    df["label_ids"] = df["labels"].map(_safe_parse)
    df["y"] = df["label_ids"].map(lambda ids: to_multi_hot(ids) if isinstance(ids, list) else None)
    return df


def _safe_parse(cell):
    try:
        return parse_labels(cell)
    except ValueError as e:
        return str(e)


def validate_new_clauses(df: pd.DataFrame, lexglue=None, tokenizer=None, max_length: int | None = None) -> dict:
    """Check the labelled clauses before anyone evaluates on them.

    Errors make the set unusable: missing columns or values, unknown labels, duplicates, member names.
    Warnings need a look: clauses that are the same clause as a LexGLUE sentence (similarity >= NEAR_DUPLICATE, the
    rule used for the extra data; an exact match misses them, because LexGLUE puts spaces around punctuation), as they
    would leak training data into our test set; clauses longer than max_length tokens (the end is cut off); and
    members below their quota.
    """
    errors, warnings = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"missing columns: {missing}")
        return {"errors": errors, "warnings": warnings}
    for col in REQUIRED_COLUMNS:
        if col == "labels":
            continue  # empty labels means a fair clause
        for i in df.index[df[col].astype(str).str.strip() == ""]:
            errors.append(f"{df.at[i, 'file']} row {df.at[i, 'row']}: empty {col}")
    for i, ids in df["label_ids"].items():
        if isinstance(ids, str):
            errors.append(f"{df.at[i, 'file']} row {df.at[i, 'row']}: {ids}")
    if "review_labels" in df:
        for i, cell in df["review_labels"].items():
            if str(cell).strip() and isinstance(_safe_parse(cell), str):
                errors.append(f"{df.at[i, 'file']} row {df.at[i, 'row']}: review_labels: {_safe_parse(cell)}")
    bad_members = sorted(set(df["member"]) - set(MEMBERS))
    if bad_members:
        errors.append(f"member must be one of {MEMBERS}, found {bad_members}")
    for cid in df["clause_id"][df["clause_id"].duplicated() & (df["clause_id"] != "")].unique():
        errors.append(f"clause_id {cid!r} is used more than once")
    dup = df[df["text"].duplicated(keep=False) & (df["text"] != "")]
    for text, group in dup.groupby("text"):
        errors.append(f"same clause entered {len(group)} times ({', '.join(group['clause_id'])}): {text[:70]}...")
    if lexglue is not None and len(df):
        ref_text = [t for split in lexglue for t in lexglue[split]["text"]]
        ref_split = [split for split in lexglue for _ in lexglue[split]["text"]]
        sim, nearest = max_similarity(df["text"].astype(str).tolist(), ref_text, return_index=True)
        for k, i in enumerate(df.index):
            if sim[k] >= NEAR_DUPLICATE:
                warnings.append(f"{df.at[i, 'clause_id']}: same clause as a LexGLUE {ref_split[nearest[k]]} sentence "
                                f"(similarity {sim[k]:.2f}), so it is not new data")
    if tokenizer is not None and max_length:
        lengths = [len(tokenizer(t)["input_ids"]) for t in df["text"]]
        for cid, n in zip(df["clause_id"], lengths):
            if n > max_length:
                warnings.append(f"{cid}: {n} tokens, the model only reads the first {max_length}")
    # astype(bool): on an empty table map() returns an object Series, and df[...] would then select columns
    ok = df[df["label_ids"].map(lambda x: isinstance(x, list)).astype(bool)]
    for member in MEMBERS:
        sub = ok[ok["member"] == member]
        if len(sub) == 0:
            warnings.append(f"{member}: no clauses yet")
            continue
        counts = balance_counts(sub)
        short = {k: f"{v}/{QUOTA_PER_LABEL}" for k, v in counts.items() if k != FAIR and v < QUOTA_PER_LABEL}
        if counts[FAIR] < QUOTA_FAIR:
            short[FAIR] = f"{counts[FAIR]}/{QUOTA_FAIR}"
        if short:
            warnings.append(f"{member}: below quota for {short}")
    print(f"{len(df)} clauses from {df['file'].nunique() if len(df) else 0} files: "
          f"{len(errors)} errors, {len(warnings)} warnings")
    for e in errors:
        print("  ERROR  ", e)
    for w in warnings:
        print("  warning", w)
    return {"errors": errors, "warnings": warnings}


def assert_valid(report: dict):
    if report["errors"]:
        raise ValueError(f"{len(report['errors'])} problems in the labelled clauses; fix them first (listed above).")


def balance_counts(df: pd.DataFrame) -> dict:
    """Clauses per label code, plus fair clauses (a clause with two labels counts for both)."""
    counts = {c: 0 for c in CODES} | {FAIR: 0}
    for ids in df["label_ids"]:
        if not isinstance(ids, list):
            continue
        if not ids:
            counts[FAIR] += 1
        for i in ids:
            counts[CODES[i]] += 1
    return counts


def balance_table(df: pd.DataFrame) -> pd.DataFrame:
    """Clauses per label for each member and in total, against the quota that keeps the test set balanced."""
    rows = {m: balance_counts(df[df["member"] == m]) for m in MEMBERS}
    table = pd.DataFrame(rows).T
    table.loc["Total"] = table.sum()
    table.loc["Target (team)"] = [QUOTA_PER_LABEL * len(MEMBERS)] * NUM_LABELS + [QUOTA_FAIR * len(MEMBERS)]
    target = (QUOTA_PER_LABEL * NUM_LABELS + QUOTA_FAIR) * len(MEMBERS)  # upper bound: multi-label clauses count twice
    table["clauses"] = [int((df["member"] == m).sum()) for m in MEMBERS] + [len(df), target]
    return table


def new_clause_dataset(df: pd.DataFrame):
    from datasets import Dataset
    ok = df[df["y"].notna()]
    return Dataset.from_dict({"text": ok["text"].tolist(), "labels": ok["y"].tolist(),
                              "label_ids": ok["label_ids"].tolist(), "clause_id": ok["clause_id"].tolist()})


def agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Cohen's kappa per label between the labeller and a second member, on clauses with a `reviewer`.

    An empty `review_labels` on a reviewed clause means the reviewer judged it fair, so it counts too.
    """
    from sklearn.metrics import cohen_kappa_score
    if "reviewer" in df:
        sub = df[df["reviewer"].astype(str).str.strip() != ""]
    elif "review_labels" in df:
        sub = df[df["review_labels"].astype(str).str.strip() != ""]
    else:
        sub = df.iloc[:0]
    if sub.empty:
        print("No double-labelled clauses yet (fill in `reviewer` and `review_labels`).")
        return pd.DataFrame()
    a = np.array([to_multi_hot(ids) for ids in sub["label_ids"]])
    b = np.array([to_multi_hot(parse_labels(c)) for c in sub["review_labels"]])
    rows = []
    for j, code in enumerate(CODES):
        same = (a[:, j] == b[:, j]).mean()
        kappa = cohen_kappa_score(a[:, j], b[:, j]) if len(set(a[:, j]) | set(b[:, j])) > 1 else float("nan")
        rows.append({"label": code, "clauses": len(sub), "agree": same, "kappa": kappa})
    exact = (a == b).all(1).mean()
    rows.append({"label": "all labels identical", "clauses": len(sub), "agree": exact, "kappa": float("nan")})
    return pd.DataFrame(rows).set_index("label")


# ---------------------------------------------------------------------------------------------------------------------
# Extra training data (CLAUDETTE, newer annotation) and edge cases
# ---------------------------------------------------------------------------------------------------------------------

def _dedup_key(text: str) -> str:
    """Letters and digits only, so 'terms, at' and 'terms , at' (LexGLUE's spacing) give the same key."""
    return re.sub(r"[^a-z0-9]+", " ", normalise(text)).strip()


def max_similarity(texts, reference, return_index: bool = False):
    """For each text, its highest similarity to any reference text (cosine of character 3- to 5-gram TF-IDF).

    1.0 is the same sentence. From about 0.8 it is the same clause with small edits (another version of the same
    ToS, other punctuation or a changed company name); different clauses on the same topic score about 0.4 to 0.7.
    With return_index=True, also returns the position of the most similar reference text.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel
    a, b = [_dedup_key(t) for t in texts], [_dedup_key(t) for t in reference]
    if not a or not b:
        zeros = np.zeros(len(a))
        return (zeros, np.zeros(len(a), dtype=int)) if return_index else zeros
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit(a + b)
    ref = vec.transform(b)
    blocks = [linear_kernel(vec.transform(a[i:i + 1000]), ref) for i in range(0, len(a), 1000)]
    best = np.concatenate([m.max(axis=1) for m in blocks])
    if return_index:
        return best, np.concatenate([m.argmax(axis=1) for m in blocks])
    return best


def _our_texts() -> list[str]:
    """Our own test sentences (new clauses and edge cases), which must never end up in training data."""
    texts = load_edge_cases()["text"].tolist() if EDGE_CASES.exists() else []
    try:
        texts += load_new_clauses()["text"].tolist()
    except Exception as e:  # a broken member CSV must not stop training; validation reports it elsewhere
        print("warning: could not read data/new_clauses for the overlap check:", e)
    return [t for t in texts if t]


def load_extra(verbose: bool = True):
    """Extra labelled sentences: the English part of the newer CLAUDETTE corpus (Drawzeski et al., 2021).

    Returns a DatasetDict with the same columns as LexGLUE (`text`, multi-hot `labels`, `label_ids`) plus `company`:
      train          sentences of 22 Terms of Service, added to the LexGLUE training set when extra_data=True
      test_new_tos   sentences of 3 Terms of Service that are not in LexGLUE at all (Weebly, Yelp, Zynga): a test set
    Labels: the same 8 categories. A sentence gets a category only when it is tagged potentially or clearly unfair,
    as in LexGLUE (this corpus also tags clearly *fair* clauses with their topic, e.g. a fair choice of law, which
    makes them useful hard negatives). Its 9th category, privacy included (pinc), is not one of our labels.
    Removed: empty lines and bare web addresses, repeated sentences, and every sentence that is the same clause as
    one in LexGLUE (similarity >= NEAR_DUPLICATE, any split), so LexGLUE validation and test sentences cannot leak
    into training. Training sentences that repeat a test_new_tos sentence, a new clause or an edge case are removed.
    """
    if "extra" not in _DATA_CACHE:
        from datasets import Dataset, DatasetDict, load_dataset
        raw = load_dataset(EXTRA_DATASET)
        df = pd.concat([raw[s].to_pandas().assign(source_split=s) for s in raw], ignore_index=True)
        df = df[df["language"] == "en"].copy()
        steps = [("English sentences (25 Terms of Service)", len(df))]
        df["text"] = df["sentence"].map(normalise)
        df["key"] = df["text"].map(_dedup_key)
        df = df[(df["key"] != "") & ~df["text"].str.fullmatch(r"(https?://|www\.)\S*")]
        steps.append(("without empty lines and bare web addresses", len(df)))
        df = df.drop_duplicates("key")
        steps.append(("without repeated sentences", len(df)))
        lex = _data()
        df["sim_lexglue"] = max_similarity(df["text"].tolist(), [t for s in lex for t in lex[s]["text"]])
        df = df[df["sim_lexglue"] < NEAR_DUPLICATE]
        steps.append((f"without clauses that are also in LexGLUE (similarity >= {NEAR_DUPLICATE})", len(df)))
        test = df[df["source_split"] == "test"]
        train = df[df["source_split"] != "test"]
        steps.append(("  of which test_new_tos (Weebly, Yelp, Zynga)", len(test)))
        held_out = test["text"].tolist() + _our_texts()
        train = train[max_similarity(train["text"].tolist(), held_out) < NEAR_DUPLICATE]
        steps.append(("  of which training, without clauses also in test_new_tos or our own test sets", len(train)))

        def to_dataset(part):
            unfair = part["unfairness_level"].isin(EXTRA_UNFAIR_LEVELS).to_numpy()
            topics = part[[c.lower() for c in CODES]].to_numpy(bool) & unfair[:, None]
            ids = [np.flatnonzero(row).tolist() for row in topics]
            return Dataset.from_dict({"text": part["text"].tolist(), "labels": [to_multi_hot(i) for i in ids],
                                      "label_ids": ids, "company": part["company"].tolist(),
                                      "unfairness_level": part["unfairness_level"].tolist()})

        _DATA_CACHE["extra"] = DatasetDict({"train": to_dataset(train), "test_new_tos": to_dataset(test)})
        _DATA_CACHE["extra_steps"] = steps
    if verbose:
        for step, n in _DATA_CACHE["extra_steps"]:
            print(f"{n:>6,}  {step}")
    return _DATA_CACHE["extra"]


def extra_label_agreement(min_words: int = 5) -> pd.DataFrame:
    """Do the two corpora label the same sentence the same way? A check that the extra labels mean what ours mean.

    Uses the sentences (at least `min_words` words) that appear word for word in both the extra corpus and LexGLUE.
    These are left out of the extra training data, so they cost nothing to check. Per label: sentences where both
    say yes, only LexGLUE says yes, only the extra corpus says yes, and Cohen's kappa.
    """
    from datasets import load_dataset
    from sklearn.metrics import cohen_kappa_score
    lex = _data()
    gold = {}
    for s in lex:
        for t, ids in zip(lex[s]["text"], lex[s]["label_ids"]):
            gold.setdefault(_dedup_key(t), set()).add(tuple(sorted(ids)))
    raw = load_dataset(EXTRA_DATASET)
    a, b = [], []
    for split in raw:
        for r in raw[split]:
            key = _dedup_key(r["sentence"])
            if r["language"] != "en" or len(key.split()) < min_words or len(gold.get(key, ())) != 1:
                continue
            unfair = r["unfairness_level"] in EXTRA_UNFAIR_LEVELS
            a.append(to_multi_hot(next(iter(gold[key]))))
            b.append(to_multi_hot([i for i, c in enumerate(CODES) if unfair and r[c.lower()]]))
    a, b = np.array(a, int), np.array(b, int)
    rows = [{"label": c, "both": int((a[:, j] & b[:, j]).sum()), "only LexGLUE": int((a[:, j] > b[:, j]).sum()),
             "only extra": int((a[:, j] < b[:, j]).sum()), "kappa": cohen_kappa_score(a[:, j], b[:, j])}
            for j, c in enumerate(CODES)]
    rows.append({"label": "all 8 labels identical", "both": int((a == b).all(1).sum()), "only LexGLUE": None,
                 "only extra": None, "kappa": None})
    table = pd.DataFrame(rows).set_index("label")
    print(f"{len(a):,} sentences of {min_words}+ words appear in both corpora; identical labels on "
          f"{(a == b).all(1).mean():.1%} of them")
    return table


def label_counts(dataset) -> dict:
    """Sentences per label code, plus fair sentences and the total (a sentence with two labels counts for both)."""
    y = np.asarray(dataset["labels"]).astype(int)
    return {**dict(zip(CODES, y.sum(0).tolist())), FAIR: int((y.sum(1) == 0).sum()), "sentences": len(y)}


def load_edge_cases(path=EDGE_CASES) -> pd.DataFrame:
    """Our edge cases: invented sentences, each testing one weakness (category), often as a minimal pair.

    Two sentences with the same `pair` differ in only the detail being tested (who has the power, a negation, a
    condition), and usually in their label. `why` says what the expected label is based on.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["raw_text"] = df["text"]
    df["text"] = df["text"].map(normalise)
    df["label_ids"] = df["labels"].map(parse_labels)  # an unknown code raises here, naming it
    df["y"] = df["label_ids"].map(to_multi_hot)
    dup = df["case_id"][df["case_id"].duplicated()].tolist()
    if dup:
        raise ValueError(f"edge case ids used twice: {dup}")
    return df


def edge_case_dataset(df: pd.DataFrame):
    from datasets import Dataset
    return Dataset.from_dict({"text": df["text"].tolist(), "labels": df["y"].tolist(),
                              "label_ids": df["label_ids"].tolist(), "case_id": df["case_id"].tolist()})


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def scores(probs, y_true, threshold: float = 0.5) -> dict:
    """All the numbers we report, from predicted probabilities (n x 8) and true multi-hot labels (n x 8).

    macro_f1        mean F1 of the 8 unfair labels (labels with no true example are left out); our main metric,
                    because every type of unfair clause matters, including the rare ones like arbitration
    micro_f1        F1 over all label decisions pooled; dominated by the common labels
    accuracy        exact match: every one of the 8 yes/no decisions for the sentence is right
    unfair_*        the browser-extension question "should this sentence be flagged at all?" (any label vs none)
    lexglue_*       F1 with an extra 'fair' column, the convention of the LexGLUE paper, for comparison with it
    bce             binary cross-entropy (unweighted), comparable across all runs including class-weighted ones
    """
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    probs, y = np.asarray(probs, dtype=np.float64), np.asarray(y_true).astype(int)
    pred = (probs >= threshold).astype(int)
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=range(NUM_LABELS), average=None,
                                                       zero_division=0)
    present = support > 0
    mic = precision_recall_fscore_support(y, pred, average="micro", zero_division=0)
    y_any, p_any = y.any(1).astype(int), pred.any(1).astype(int)
    up, ur, uf, _ = precision_recall_fscore_support(y_any, p_any, average="binary", zero_division=0)
    y_lex = np.c_[y, 1 - y_any]
    p_lex = np.c_[pred, 1 - p_any]
    lex_mic = precision_recall_fscore_support(y_lex, p_lex, average="micro", zero_division=0)[2]
    lex_mac = precision_recall_fscore_support(y_lex, p_lex, average="macro", zero_division=0)[2]
    eps = 1e-7
    clipped = np.clip(probs, eps, 1 - eps)
    bce = float(-(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)).mean())
    out = {
        "macro_f1": float(f[present].mean()) if present.any() else 0.0,
        "macro_precision": float(p[present].mean()) if present.any() else 0.0,
        "macro_recall": float(r[present].mean()) if present.any() else 0.0,
        "micro_f1": float(mic[2]), "micro_precision": float(mic[0]), "micro_recall": float(mic[1]),
        "accuracy": float((pred == y).all(1).mean()),
        "unfair_accuracy": float(accuracy_score(y_any, p_any)), "unfair_precision": float(up),
        "unfair_recall": float(ur), "unfair_f1": float(uf),
        "lexglue_micro_f1": float(lex_mic), "lexglue_macro_f1": float(lex_mac),
        "bce": bce, "n": int(len(y)),
    }
    for j, code in enumerate(CODES):
        out[f"f1_{code}"], out[f"precision_{code}"] = float(f[j]), float(p[j])
        out[f"recall_{code}"], out[f"support_{code}"] = float(r[j]), int(support[j])
    return out


SUMMARY_COLUMNS = ["macro_f1", "micro_f1", "macro_precision", "macro_recall", "accuracy", "unfair_f1",
                   "unfair_recall", "unfair_precision", "bce"]


def per_label(metrics: dict) -> pd.DataFrame:
    """Per-label precision, recall, F1 and support from a metrics dict, as a table."""
    rows = {code: {k: metrics[f"{k}_{code}"] for k in ("precision", "recall", "f1", "support")} for code in CODES}
    table = pd.DataFrame(rows).T
    table.insert(0, "label", LABELS)
    table["support"] = table["support"].astype(int)
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------------

def settings_for(overrides: dict | None = None) -> dict:
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(BASELINE)
    if unknown:
        raise ValueError(f"unknown setting(s) {sorted(unknown)}; choose from {sorted(BASELINE)}")
    if "max_epochs" in overrides:
        raise ValueError("Epochs are not a hyperparameter here (rubric): early stopping decides them.")
    return BASELINE | overrides


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(CHECKPOINT)


def tokenize(dataset, tok, max_length: int):
    keep = {"input_ids", "attention_mask", "token_type_ids", "labels"}
    drop = [c for c in dataset.column_names if c not in keep]
    return dataset.map(lambda b: tok(b["text"], truncation=True, max_length=max_length), batched=True,
                       remove_columns=drop)


def build_model(settings: dict):
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT, problem_type="multi_label_classification",  # 8 outputs, one sigmoid each (BCE loss)
        id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)},
        hidden_dropout_prob=settings["dropout"], attention_probs_dropout_prob=settings["dropout"])


def pos_weights(train_labels, power: float):
    """Per-label weight for positive examples: (negatives / positives) ** power. power=0 gives all ones."""
    y = np.asarray(train_labels)
    pos = y.sum(0)
    return ((len(y) - pos) / np.maximum(pos, 1)) ** power


def _trainer_class():
    import torch
    from transformers import Trainer

    class TosTrainer(Trainer):
        """Hugging Face Trainer with an optional per-label positive weight in the BCE loss (class imbalance)."""

        def __init__(self, *args, pos_weight=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.pos_weight = None if pos_weight is None else torch.tensor(pos_weight, dtype=torch.float32)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if self.pos_weight is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits.float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels.float(), pos_weight=self.pos_weight.to(logits.device))
            return (loss, outputs) if return_outputs else loss

    return TosTrainer


def _early_stopping(patience: int):
    """Early stopping on validation macro-F1.

    Each epoch is scored on two sets (validation and the training probe), and the stock callback is called once per
    set; it would warn on the probe because the probe has no validation metric. This version ignores the probe.
    """
    from transformers import EarlyStoppingCallback

    class ValEarlyStopping(EarlyStoppingCallback):
        def on_evaluate(self, args, state, control, metrics, **kwargs):
            if f"eval_val_{SELECTION_METRIC}" in metrics:
                super().on_evaluate(args, state, control, metrics, **kwargs)

    return ValEarlyStopping(early_stopping_patience=patience)


EPOCH_COLUMNS = ["macro_f1", "micro_f1", "accuracy", "unfair_f1", "bce"]  # shown in the training table each epoch

_DATA_CACHE = {}


def _data():
    if "lexglue" not in _DATA_CACHE:
        _DATA_CACHE["lexglue"] = load_lexglue()
    return _DATA_CACHE["lexglue"]


def _train_probe(ds, n: int = 2000, seed: int = 0):
    """Fixed random 2,000 training sentences, scored every epoch to compare training and validation curves."""
    idx = np.random.default_rng(seed).choice(len(ds["train"]), size=min(n, len(ds["train"])), replace=False)
    return ds["train"].select(sorted(idx.tolist()))


def metrics_file(name: str, split: str = "val") -> str:
    return f"metrics/{name}__{split}.json"


def load_metrics(name: str, split: str = "val") -> dict | None:
    path = _find(metrics_file(name, split))
    return json.loads(path.read_text()) if path else None


def is_trained(name: str) -> bool:
    return load_metrics(name, "val") is not None


def train_run(name: str, owner: str, overrides: dict | None = None, keep_weights: bool | None = None,
              retrain: bool = False, save_results: bool = True) -> dict:
    """Fine-tune Legal-BERT with the baseline settings plus `overrides`, with early stopping on validation macro-F1.

    Saves, under results/:  metrics/<name>__val.json   logs/<name>.csv   predictions/<name>__val.csv
    and the model to Drive weights/<name>/ for the baseline and final model.
    A finished run is not trained again: its saved metrics are returned (pass retrain=True to force it).
    save_results=False only rebuilds the weights and leaves the recorded results untouched.
    """
    import torch
    from transformers import DataCollatorWithPadding, TrainingArguments, set_seed

    settings = settings_for(overrides)
    if keep_weights is None:
        keep_weights = name in KEEP_WEIGHTS
    if not retrain and is_trained(name):
        saved = load_metrics(name)
        if BASELINE | saved["settings"] != settings:  # runs saved before a setting existed used its default
            raise ValueError(f"{name} was already trained with different settings {saved['changed']}. "
                             "Use a new run name, or retrain=True if the group agreed to replace it.")
        print(f"{name}: already trained by {saved['owner']} on {saved['finished'][:10]}, loading saved results.")
        return saved
    if not _QUICK_CHECK:
        require_gpu()

    ds = _data()
    tok = tokenizer()
    train, val, probe = ds["train"], ds["validation"], _train_probe(ds)
    if settings["extra_data"]:
        # The probe stays a LexGLUE sample, so training curves are comparable with the other runs
        from datasets import concatenate_datasets
        base = train.select_columns(["text", "labels"])
        extra = load_extra(verbose=False)["train"].select_columns(["text", "labels"]).cast(base.features)
        train = concatenate_datasets([base, extra])
        print(f"Training on {len(base):,} LexGLUE + {len(extra):,} extra sentences")
    max_epochs = settings["max_epochs"]
    if _QUICK_CHECK:
        train, val, probe = train.shuffle(seed=0).select(range(256)), val.select(range(128)), probe.select(range(64))
        max_epochs = 1
    enc = {k: tokenize(v, tok, settings["max_length"]) for k, v in {"train": train, "val": val, "probe": probe}.items()}

    set_seed(settings["seed"])
    model = build_model(settings)
    weight = pos_weights(train["labels"], settings["pos_weight_power"]) if settings["pos_weight_power"] else None
    out_dir = Path("/content/checkpoints" if Path("/content").exists() else REPO / ".checkpoints") / name
    shutil.rmtree(out_dir, ignore_errors=True)
    args = TrainingArguments(
        output_dir=str(out_dir), seed=settings["seed"], data_seed=settings["seed"],
        learning_rate=settings["learning_rate"], weight_decay=settings["weight_decay"],
        warmup_steps=float(settings["warmup_ratio"]),  # transformers 5: a float below 1 is a share of all steps
        lr_scheduler_type="linear",
        per_device_train_batch_size=settings["batch_size"], per_device_eval_batch_size=64,
        num_train_epochs=max_epochs, eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model=f"val_{SELECTION_METRIC}", greater_is_better=True,
        save_total_limit=1, save_only_model=True, fp16=torch.cuda.is_available(), report_to="none",
        dataloader_num_workers=2, disable_tqdm=False,
    )
    threshold = settings["threshold"]

    def compute_metrics(eval_pred):
        logits, labels = eval_pred.predictions, eval_pred.label_ids
        s = scores(sigmoid(logits), labels, threshold)
        return {k: s[k] for k in EPOCH_COLUMNS}

    trainer = _trainer_class()(
        model=model, args=args, train_dataset=enc["train"], eval_dataset={"val": enc["val"], "train": enc["probe"]},
        processing_class=tok, data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
        callbacks=[_early_stopping(settings["patience"])], pos_weight=weight,
    )
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60

    log = epoch_log(trainer.state.log_history)
    best_epoch = int(log.loc[log["val_macro_f1"].idxmax(), "epoch"])
    val_probs = sigmoid(trainer.predict(enc["val"]).predictions)
    result = {
        "run": name, "owner": owner, "split": "val", "settings": settings,
        "changed": {k: v for k, v in settings.items() if BASELINE[k] != v},
        "best_epoch": best_epoch, "epochs_run": int(log["epoch"].max()), "minutes": round(minutes, 1),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quick_check": _QUICK_CHECK, "checkpoint": CHECKPOINT,
        **scores(val_probs, np.asarray(val["labels"]), threshold),
    }
    if save_results:
        _write(f"logs/{name}.csv", lambda p: log.to_csv(p, index=False))
        _write(f"predictions/{name}__val.csv",
               lambda p: _prob_frame(val_probs).to_csv(p, index=False, float_format="%.5f"))
        _write(metrics_file(name, "val"), lambda p: p.write_text(json.dumps(result, indent=2)))
    if keep_weights:
        dest = weights_root() / name
        shutil.rmtree(dest, ignore_errors=True)
        trainer.save_model(str(dest))
        (dest / "training_summary.json").write_text(json.dumps(
            {k: result[k] for k in ("run", "owner", "settings", "best_epoch", "epochs_run", "finished", "macro_f1")},
            indent=2))
        print("model saved to", dest)
    shutil.rmtree(out_dir, ignore_errors=True)
    _MODEL_CACHE.pop(name, None)
    print(f"{name}: best epoch {best_epoch} of {result['epochs_run']}, val macro-F1 {result['macro_f1']:.3f}, "
          f"micro-F1 {result['micro_f1']:.3f}, {minutes:.1f} min")
    return result


def epoch_log(log_history: list[dict]) -> pd.DataFrame:
    """One row per epoch: training loss, and loss/F1 on the training probe and validation set."""
    rows = {}
    for entry in log_history:
        if "epoch" not in entry:
            continue
        e = int(round(entry["epoch"]))
        row = rows.setdefault(e, {"epoch": e})
        if "loss" in entry:
            row["train_loss"] = entry["loss"]
            row["learning_rate"] = entry.get("learning_rate")
        for k, v in entry.items():
            # eval_*_loss is skipped: it would overwrite the training loss, and `bce` is the comparable loss
            if (k.startswith("eval_val_") or k.startswith("eval_train_")) and not k.endswith("_loss"):
                row[k.replace("eval_", "", 1)] = v
    cols = ["epoch", "train_loss", "train_bce", "val_bce", "train_macro_f1", "val_macro_f1", "train_micro_f1",
            "val_micro_f1", "learning_rate"]
    df = pd.DataFrame(sorted(rows.values(), key=lambda r: r["epoch"]))
    df = df[df.get("val_macro_f1").notna()] if "val_macro_f1" in df else df
    return df[[c for c in cols if c in df]].reset_index(drop=True)


def _prob_frame(probs) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(probs), columns=[f"p_{c}" for c in CODES])


def load_log(name: str) -> pd.DataFrame:
    path = _find(f"logs/{name}.csv")
    if path is None:
        raise FileNotFoundError(f"no training log for {name!r}; train it first")
    return pd.read_csv(path)


def load_val_probs(name: str) -> np.ndarray:
    path = _find(f"predictions/{name}__val.csv")
    if path is None:
        raise FileNotFoundError(f"no validation predictions for {name!r}")
    return pd.read_csv(path).to_numpy()


# ---------------------------------------------------------------------------------------------------------------------
# Saved models, prediction and test-set evaluation
# ---------------------------------------------------------------------------------------------------------------------

_MODEL_CACHE = {}


def weights_exist(name: str) -> bool:
    return (weights_root() / name / "config.json").exists()


def load_model(name: str, owner: str = "", overrides: dict | None = None):
    """The saved model for `name`.

    If its results exist but its weights are not on Drive, it is trained again with its saved settings (results are
    kept). If it was never trained, this raises instead of training a model with default settings.
    """
    import torch
    from transformers import AutoModelForSequenceClassification
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    if not weights_exist(name):
        saved = load_metrics(name)
        if saved is None:
            # Never train a run here from defaults: evaluating 'final' before it exists would otherwise create a
            # 'final' with baseline settings and save its results under that name.
            raise ValueError(f"'{name}' has not been trained yet (no results and no weights). "
                             f"Train it first with tn.train_run('{name}', ...), then evaluate it.")
        overrides = {k: v for k, v in (BASELINE | saved["settings"]).items()
                     if k in TUNABLE + ("seed",) and BASELINE[k] != v}
        owner = owner or saved["owner"]
        print(f"No saved weights for {name} in {weights_root()}; training it again with the same settings and seed. "
              "The recorded results are kept; GPU arithmetic can make the rebuilt model differ very slightly.")
        train_run(name, owner or "unknown", overrides, keep_weights=True, retrain=True, save_results=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(weights_root() / name))
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    _MODEL_CACHE[name] = model
    return model


def predict_probs(model, texts, max_length: int = 128, batch_size: int = 64) -> np.ndarray:
    import torch
    tok = tokenizer()
    texts = [normalise(t) for t in texts]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i:i + batch_size], truncation=True, max_length=max_length, padding=True,
                        return_tensors="pt").to(model.device)
            out.append(torch.sigmoid(model(**batch).logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NUM_LABELS))


def run_settings(name: str) -> dict:
    saved = load_metrics(name)
    return BASELINE | saved["settings"] if saved else BASELINE


def evaluate_run(name: str, split: str, owner: str = "", allow_test: bool = False) -> dict:
    """Score a saved model on 'val' or one of the TEST_SPLITS (see their description at the top of this file).

    Test sets are reserved for the baseline and the final model: tuning on them would make the final
    numbers look better than the model really is. Pass allow_test=True only if the group agreed.
    """
    if split in TEST_SPLITS and name not in KEEP_WEIGHTS and not allow_test:
        raise ValueError(f"{split} is a test set: only 'baseline' and 'final' are scored on it. Compare runs on 'val'.")
    settings = run_settings(name)
    if split == "new_clauses":
        df = load_new_clauses()
        assert_valid(validate_new_clauses(df))
        data = new_clause_dataset(df)
        if len(data) == 0:
            raise ValueError("No labelled clauses yet: add CSVs to data/new_clauses/ (see docs/LABELLING_GUIDE.md).")
    elif split == "test_balanced":
        data = balanced_test(_data()["test"])
    elif split == "test_new_tos":
        data = load_extra(verbose=False)["test_new_tos"]
    elif split == "edge_cases":
        data = edge_case_dataset(load_edge_cases())
    elif split in ("val", "test"):
        data = _data()["validation" if split == "val" else split]
    else:
        raise ValueError(f"unknown split {split!r}; use 'val' or one of {TEST_SPLITS}")
    model = load_model(name, owner)
    probs = predict_probs(model, data["text"], settings["max_length"])
    saved_owner = (load_metrics(name) or {}).get("owner", owner)
    result = {"run": name, "owner": saved_owner, "evaluated_by": owner, "split": split, "settings": settings,
              "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "quick_check": _QUICK_CHECK,
              **scores(probs, np.asarray(data["labels"]), settings["threshold"])}
    if split == "val":
        return result  # validation results were saved by train_run; writing here would overwrite its record
    frame = _prob_frame(probs)
    frame.insert(0, "text", data["text"])
    frame.insert(1, "true", [";".join(CODES[i] for i in sorted(ids)) for ids in data["label_ids"]])
    for col in ("case_id", "clause_id", "company"):
        if col in data.column_names:
            frame.insert(0, col, data[col])
    _write(f"predictions/{name}__{split}.csv", lambda p: frame.to_csv(p, index=False, float_format="%.5f"))
    _write(metrics_file(name, split), lambda p: p.write_text(json.dumps(result, indent=2)))
    return result


def flag_clauses(text: str, name: str = "final", threshold: float | None = None) -> pd.DataFrame:
    """The use case: paste a whole Terms of Service, get back the sentences the model flags and why."""
    sentences = split_sentences(text)
    settings = run_settings(name)
    threshold = settings["threshold"] if threshold is None else threshold
    probs = predict_probs(load_model(name), sentences, settings["max_length"])
    rows = []
    for sent, p in zip(sentences, probs):
        hits = [(LABELS[j], float(p[j])) for j in np.argsort(-p) if p[j] >= threshold]
        if hits:
            rows.append({"clause": sent, "flags": ", ".join(f"{n} ({s:.0%})" for n, s in hits)})
    print(f"{len(rows)} of {len(sentences)} sentences flagged")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Comparing runs
# ---------------------------------------------------------------------------------------------------------------------

def compare(names, split: str = "val", baseline: str = "baseline", columns=None) -> pd.DataFrame:
    """Side-by-side metrics of several runs, with the change in macro-F1 against the baseline."""
    columns = columns or ["macro_f1", "micro_f1", "macro_precision", "macro_recall", "accuracy", "unfair_f1",
                          "bce"]
    base = load_metrics(baseline, split)
    rows = []
    for name in names:
        m = load_metrics(name, split)
        if m is None:
            print(f"(not trained yet: {name})")
            continue
        row = {"run": name, **{c: m[c] for c in columns}}
        if base:
            row["delta_macro_f1"] = m["macro_f1"] - base["macro_f1"]
        if "best_epoch" in m:
            row["best_epoch"], row["epochs_run"], row["minutes"] = m["best_epoch"], m["epochs_run"], m["minutes"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("run")


def seed_noise(metric: str = "macro_f1") -> float | None:
    """Run-to-run noise: |baseline - baseline_seed1| on validation. Same settings, only the random seed differs.

    A tuning result whose gap to the baseline is smaller than this is a tie, not a win.
    """
    a, b = load_metrics("baseline"), load_metrics("baseline_seed1")
    if not (a and b):
        print("Need both 'baseline' and 'baseline_seed1' trained to estimate the noise.")
        return None
    return abs(a[metric] - b[metric])


def verdict(delta: float, noise: float | None) -> str:
    if noise is None:
        return "unknown"
    if abs(delta) <= noise:
        return "tie (within noise)"
    return "better" if delta > 0 else "worse"


def run_status() -> pd.DataFrame:
    """Which of the group's planned runs are finished (searches the repo results and the Drive backup)."""
    planned = [("baseline", "Jasper/Lavanya", "-"), ("baseline_seed1", "Daksh", "seed=1")]
    for member, (param, values) in TUNING_PLAN.items():
        planned += [(run_name(param, v), member, f"{param}={v}") for v in values]
    planned += [("extra_data", "Daksh", "extra_data=True"), ("extra_data_seed1", "Daksh", "extra_data=True, seed=1")]
    planned.append(("final", "Group", "best combination"))
    rows = []
    for name, member, change in planned:
        m = load_metrics(name)
        rows.append({"run": name, "member": member, "change": change, "trained": m is not None,
                     "val_macro_f1": round(m["macro_f1"], 3) if m else None,
                     "weights_on_drive": weights_exist(name)})
    return pd.DataFrame(rows).set_index("run")


def plot_curves(names, title: str | None = None):
    """Loss and macro-F1 per epoch for each run, training probe vs validation, with the chosen epoch marked."""
    import matplotlib.pyplot as plt
    names = [names] if isinstance(names, str) else list(names)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for name, colour in zip(names, colours):
        log = load_log(name)
        best = int(log.loc[log["val_macro_f1"].idxmax(), "epoch"])
        axes[0].plot(log["epoch"], log["train_bce"], "--", color=colour, alpha=0.7, label=f"{name} train")
        axes[0].plot(log["epoch"], log["val_bce"], "-o", color=colour, ms=4, label=f"{name} val")
        axes[1].plot(log["epoch"], log["train_macro_f1"], "--", color=colour, alpha=0.7, label=f"{name} train")
        axes[1].plot(log["epoch"], log["val_macro_f1"], "-o", color=colour, ms=4, label=f"{name} val")
        for ax in axes:
            ax.axvline(best, color=colour, ls=":", lw=1)
    axes[0].set(title="BCE loss (dashed: 2,000 training sentences)", xlabel="epoch", ylabel="loss")
    axes[1].set(title="Macro-F1 (dotted line: epoch kept by early stopping)", xlabel="epoch", ylabel="macro-F1")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.xaxis.get_major_locator().set_params(integer=True)
    axes[1].legend(fontsize=8, loc="lower right")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def fit_report(name: str) -> dict:
    """Under- or overfitting, read from the per-epoch log.

    Underfitting: training scores are still low. Overfitting: training keeps improving while validation stops
    improving or gets worse. The train-validation gap at the kept epoch shows how much the model memorises.
    """
    log = load_log(name)
    best = log.loc[log["val_macro_f1"].idxmax()]
    last = log.iloc[-1]
    loss_min = log.loc[log["val_bce"].idxmin()]
    gap = best["train_macro_f1"] - best["val_macro_f1"]
    after = log[log["epoch"] > best["epoch"]]
    notes = []
    if best["train_macro_f1"] < 0.7:
        notes.append("underfitting: training sentences are not learned well yet")
    if gap > 0.15:
        notes.append(f"large generalisation gap ({gap:.2f} macro-F1): training sentences are learned much better "
                     "than new ones, mostly because the rare labels have few training examples")
    if len(after):
        d_train = after["train_macro_f1"].iloc[-1] - best["train_macro_f1"]
        d_val = after["val_macro_f1"].iloc[-1] - best["val_macro_f1"]
        notes.append(f"after the kept epoch, training macro-F1 changed by {d_train:+.3f} and validation by "
                     f"{d_val:+.3f}: " + ("overfitting from here on, so stopping was right" if d_train > 0 >= d_val
                                         else "no further gain on validation"))
    if int(loss_min["epoch"]) < int(best["epoch"]):
        notes.append(f"validation loss was lowest at epoch {int(loss_min['epoch'])}, before the kept epoch")
    out = {"run": name, "best_epoch": int(best["epoch"]), "epochs_run": int(last["epoch"]),
           "val_loss_lowest_at_epoch": int(loss_min["epoch"]),
           "train_macro_f1_at_best": round(float(best["train_macro_f1"]), 3),
           "val_macro_f1_at_best": round(float(best["val_macro_f1"]), 3), "gap_macro_f1": round(float(gap), 3),
           "train_bce_at_best": round(float(best["train_bce"]), 4), "val_bce_at_best": round(float(best["val_bce"]), 4),
           "reading": "; ".join(notes) or "good fit: training and validation scores are close"}
    return out


def threshold_sweep(name: str, thresholds=np.round(np.arange(0.1, 0.91, 0.05), 2)) -> pd.DataFrame:
    """Validation macro-F1 and unfair-clause recall at other decision thresholds, from the saved probabilities."""
    probs = load_val_probs(name)
    y = np.asarray(_data()["validation"]["labels"])
    rows = [{"threshold": t, **{k: scores(probs, y, t)[k] for k in ("macro_f1", "micro_f1", "unfair_recall",
                                                                     "unfair_precision")}} for t in thresholds]
    return pd.DataFrame(rows).set_index("threshold")


# ---------------------------------------------------------------------------------------------------------------------
# Critical testing: where and why the model fails
# ---------------------------------------------------------------------------------------------------------------------

# Words that usually come with each unfair type. Used only to find "keyword traps" (fair sentences with these words)
# and "paraphrases" (unfair sentences without the words of their own label), never to label anything.
KEYWORDS = {
    "LTD": r"liab|responsib|damage|warrant|indemn|at your own risk",
    "TER": r"terminat|suspend|disabl|cancel|deactivat|close (your|any) account",
    "CH": r"chang|modif|amend|updat|revis",
    "CR": r"remov|delet|take down|takedown",
    "USE": r"by (using|accessing|visiting|downloading|registering)|continu\w* (to )?(use|access)",
    "LAW": r"govern|laws? of",
    "J": r"court|jurisdiction|venue",
    "A": r"arbitra",
}


def has_keyword(text: str, codes=CODES) -> bool:
    return any(re.search(KEYWORDS[c], str(text).lower()) for c in codes)


def load_predictions(name: str, split: str) -> pd.DataFrame:
    """Saved predictions of a run on 'val' (from training) or a test set (from evaluate_run), with the predicted
    codes and whether all 8 decisions are right."""
    if split == "val":
        val = _data()["validation"]
        df = _prob_frame(load_val_probs(name))
        df.insert(0, "text", val["text"])
        df.insert(1, "true", [";".join(CODES[i] for i in sorted(ids)) for ids in val["label_ids"]])
    else:
        path = _find(f"predictions/{name}__{split}.csv")
        if path is None:
            raise FileNotFoundError(f"no {split} predictions for {name!r}; run tn.evaluate_run({name!r}, {split!r})")
        df = pd.read_csv(path, keep_default_na=False)
    probs = df[[f"p_{c}" for c in CODES]].to_numpy(float)
    pred = probs >= run_settings(name)["threshold"]
    df["true"] = df["true"].map(lambda s: ";".join(c for c in CODES if c in str(s).split(";")))  # LexGLUE order
    df["predicted"] = [";".join(CODES[j] for j in np.flatnonzero(row)) for row in pred]
    df["correct"] = df["true"] == df["predicted"]
    df["top_probability"] = probs.max(1).round(3)
    return df


def slice_report(name: str, split: str, max_length: int | None = None) -> pd.DataFrame:
    """Scores on slices of a test set that stand for known weaknesses, from the saved predictions.

    exact_match       share of sentences where all 8 decisions are right
    flagged           share flagged as unfair (any label); on fair slices this is the false-alarm rate
    label_recall      share of the true labels that were predicted (unfair slices only)
    """
    df = load_predictions(name, split)
    max_length = max_length or run_settings(name)["max_length"]
    tok = tokenizer()
    df["tokens"] = [len(tok(t)["input_ids"]) for t in df["text"]]
    n_true = df["true"].map(lambda s: len(s.split(";")) if s else 0)
    own_kw = [has_keyword(t, s.split(";")) if s else False for t, s in zip(df["text"], df["true"])]
    slices = {
        "all sentences": np.ones(len(df), bool),
        "fair": n_true == 0,
        "fair, with words of an unfair type (keyword trap)": (n_true == 0) & df["text"].map(has_keyword),
        "fair, no such words": (n_true == 0) & ~df["text"].map(has_keyword),
        "unfair, 1 label": n_true == 1,
        "unfair, 2 or more labels (multi-label)": n_true >= 2,
        "unfair, without the usual words of its label (paraphrase)": (n_true > 0) & ~np.array(own_kw),
        f"longer than {max_length} tokens (end cut off)": df["tokens"] > max_length,
        "short, under 10 words": df["text"].str.split().str.len() < 10,
    }
    rows = []
    for title, mask in slices.items():
        sub, k = df[np.asarray(mask)], n_true[np.asarray(mask)]
        if sub.empty:
            rows.append({"slice": title, "sentences": 0})
            continue
        hits = [len(set(t.split(";")) & set(p.split(";"))) for t, p in zip(sub["true"], sub["predicted"])]
        rows.append({"slice": title, "sentences": len(sub), "exact_match": sub["correct"].mean(),
                     "flagged": (sub["predicted"] != "").mean(),
                     "label_recall": sum(h for h, n in zip(hits, k) if n) / k.sum() if k.sum() else np.nan})
    return pd.DataFrame(rows).set_index("slice")


def label_confusion(name: str, split: str) -> pd.DataFrame:
    """Rows: true label (or fair). Columns: what the model predicted for those sentences (or nothing).

    Multi-label, so a sentence adds one count for each of its predicted labels: off-diagonal counts show which
    labels the model mixes up (for example jurisdiction and choice of law, which often share a sentence).
    """
    df = load_predictions(name, split)
    rows, cols = CODES + [FAIR], CODES + ["nothing"]
    table = pd.DataFrame(0, index=rows, columns=cols)
    for true, pred in zip(df["true"], df["predicted"]):
        for t in (true.split(";") if true else [FAIR]):
            for p in (pred.split(";") if pred else ["nothing"]):
                table.loc[t, p] += 1
    return table


def edge_case_report(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Edge-case results per category, and every edge case with its prediction (after evaluate_run on 'edge_cases').

    A minimal pair counts as passed only when both of its sentences are right: getting one right by luck, or by
    flagging both, does not show that the model understood the difference.
    """
    cases = load_edge_cases()
    pred = load_predictions(name, "edge_cases").set_index("case_id")
    cases = cases.join(pred[["predicted", "top_probability"]], on="case_id")
    cases["expected"] = cases["label_ids"].map(lambda ids: ";".join(CODES[i] for i in ids))
    cases["correct"] = cases["expected"] == cases["predicted"]
    rows = []
    for category, sub in cases.groupby("category", sort=False):
        pairs = sub[sub["pair"] != ""].groupby("pair")["correct"].all()
        rows.append({"category": category, "cases": len(sub), "correct": int(sub["correct"].sum()),
                     "accuracy": sub["correct"].mean(),
                     "false_alarms": int(((sub["expected"] == "") & (sub["predicted"] != "")).sum()),
                     "missed": int(((sub["expected"] != "") & (sub["predicted"] == "")).sum()),
                     "pairs_passed": f"{int(pairs.sum())}/{len(pairs)}" if len(pairs) else "-"})
    total = cases["correct"]
    all_pairs = cases[cases["pair"] != ""].groupby("pair")["correct"].all()
    rows.append({"category": "all", "cases": len(cases), "correct": int(total.sum()), "accuracy": total.mean(),
                 "false_alarms": int(((cases["expected"] == "") & (cases["predicted"] != "")).sum()),
                 "missed": int(((cases["expected"] != "") & (cases["predicted"] == "")).sum()),
                 "pairs_passed": f"{int(all_pairs.sum())}/{len(all_pairs)}"})
    detail = cases[["case_id", "category", "pair", "raw_text", "expected", "predicted", "top_probability", "correct"]]
    return pd.DataFrame(rows).set_index("category"), detail.rename(columns={"raw_text": "text"})


# ---------------------------------------------------------------------------------------------------------------------
# Sharing results
# ---------------------------------------------------------------------------------------------------------------------

def export_results(download: bool = True) -> Path:
    """Zip results/ (metrics, logs, predictions, figures; no weights) to commit to GitHub.

    The zip is saved to Drive results_for_github.zip (or /content) and downloaded by the browser.
    Unzip it at the top of the repo, so files land in results/, then commit.
    """
    root = results_root()
    drive = find_team_drive()
    dest = (drive if drive and not _QUICK_CHECK else Path("/content")) / "results_for_github.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(root.rglob("*")):
            if path.is_file() and not path.name.startswith("."):
                z.write(path, Path("results") / path.relative_to(root))
    print("wrote", dest)
    if download:
        try:
            from google.colab import files
            files.download(str(dest))
        except Exception as e:  # not in Colab
            print("download skipped:", e)
    return dest
