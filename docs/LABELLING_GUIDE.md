# Labelling guide: new clauses from current Terms of Service

Each member labels about **50 sentences** from the current Terms of Service (ToS) of an app students use. Together
they form our own **balanced test set**. It is never used for training or tuning, only to test the baseline and the
final model. The labels must mean exactly what they mean in LexGLUE, or the test would measure our labelling
differences instead of the model.

## 1. Pick your app and save the source

| Member | App (suggested, change if you prefer) | Why |
|---|---|---|
| Daksh | Discord | Not in LexGLUE, so every sentence is new |
| Jasper | TikTok | Named in our proposal; its predecessor Musical.ly is in LexGLUE, so this tests newer wording |
| Lavanya | Spotify | Named in our proposal; an older version is in LexGLUE |
| Zainab | An AI app (e.g. ChatGPT or Character.AI) | Tests clauses LexGLUE does not have, such as using your content to train AI |

Two members should not use the same ToS. If your app's ToS has no clause of some type (for example no arbitration in
the Canadian version), take those clauses from a second app and record it in the `app` column.

1. Use the **Canadian** version of the ToS if there is one (record the region in `region`).
2. Save the whole page as PDF to the group Drive folder `tos_raw/` as `<app>_<yyyy-mm-dd>.pdf`, so the source can be
   checked later even if the company changes it.
3. Copy the text into `tn.split_sentences(...)` (see Zainab's notebook), or copy sentences by hand. **One row is one
   sentence**, as in LexGLUE. Do not merge sentences, and do not shorten or reword them.

## 2. Choose which sentences go in (the quota)

| Per member | Clauses |
|---|---|
| Each of the 8 unfair types | 5 |
| Fair | 10 |

A sentence with two labels counts towards both. `tn.balance_table()` shows where everyone stands.

- **Read the ToS yourself to find clauses. Never run our model to find them.** If we kept the sentences the model
  flags, we would leave out exactly the clauses it misses, and the test would look better than the model is.
- **Fair clauses should be real clauses** from the same ToS, about payments, privacy, user obligations or support.
  Not headings, addresses or one-word lines. Prefer fair clauses that look legal, because those are the hard cases.
- Skip a sentence if it is the same clause as one in LexGLUE, even with small edits (the model was trained on it):
  the validation check warns about it (similarity 0.8 or more).

## 3. The labels

Label what **this sentence itself** says. A sentence that only points to another section ("see Section 12") is fair.
Leave `labels` empty for a fair clause. Separate two or more codes with `;`, for example `LAW;J`.

| Code | Label | Label it when the sentence says the provider... | Usually fair (do not label) |
|---|---|---|---|
| `LTD` | Limitation of liability | is not responsible, or only up to a small amount, for losses or harm: data loss, outages, damage from the service, other users or third parties | Liability it keeps ("we are liable for our gross negligence"), or limits the law requires it to state without excluding anything |
| `TER` | Unilateral termination | can suspend, disable or delete your account or access at any time, for any or no reason, or without notice | Termination only for a clear, stated breach, with notice; *you* closing your own account |
| `CH` | Unilateral change | can change the terms or the service whenever it wants, including when notice is only posting the new version | A change only with your explicit agreement |
| `CR` | Content removal | can remove, delete or edit your content at its discretion, or without notice or reason | Removal only of content that breaks a stated rule, with a way to appeal |
| `USE` | Contract by using | binds you to the terms just because you access or use the service ("by using the service you agree...") | Agreement by an explicit action such as ticking a box |
| `LAW` | Choice of law | applies a specific law that is not the law of where you live (e.g. "the laws of California govern") | "The law of your country or province applies" |
| `J` | Jurisdiction | requires disputes to go to courts in a specific place far from you (e.g. "the courts of San Francisco") | You may sue in the courts where you live |
| `A` | Arbitration | requires disputes to go to arbitration instead of a court, including class-action waivers tied to arbitration | Optional mediation that keeps your right to go to court |

These follow the categories of the CLAUDETTE project (Lippi et al., 2019), on which LexGLUE's labels are based.
LexGLUE marks a sentence when it is *potentially or clearly* unfair, so when in doubt between fair and unfair,
compare with the LexGLUE examples in Daksh's notebook, section 3.7.

## 4. The CSV file

Copy [`data/new_clauses/_template.csv`](../data/new_clauses/_template.csv) to `data/new_clauses/<member>_<app>.csv`
(lower case, e.g. `daksh_discord.csv`). Edit it in Google Sheets or Excel and download it as CSV (UTF-8).
[`_example.csv`](../data/new_clauses/_example.csv) shows filled-in rows.

| Column | Required | Content |
|---|---|---|
| `clause_id` | yes | Unique id, `<member>-<number>`, e.g. `daksh-01` |
| `member` | yes | `Daksh`, `Jasper`, `Lavanya` or `Zainab` (exact spelling) |
| `app` | yes | App the ToS belongs to |
| `region` | | Version of the ToS, e.g. `Canada` |
| `source_url` | yes | Page the sentence was copied from |
| `retrieved` | yes | Date copied, `yyyy-mm-dd` |
| `section` | | Heading of the ToS section |
| `text` | yes | The sentence, exactly as written |
| `labels` | | Codes separated by `;`, empty if fair |
| `reviewer` | | Member who labelled it a second time |
| `review_labels` | | The reviewer's labels, made without looking at `labels`; empty if the reviewer judged it fair |
| `notes` | | Anything unclear, e.g. why you chose a label |

**Label Studio (optional).** To label in [Label Studio](https://labelstud.io/), create a *Text Classification*
project with [`label_studio_config.xml`](label_studio_config.xml) and import the CSV *without* the `labels` column.
Export as CSV: the `labels` column it writes (`{"choices": [...]}`) is read correctly by our code.

## 5. Second opinion (agreement)

Each member relabels **10 clauses of the next member** (Daksh > Jasper > Lavanya > Zainab > Daksh) without looking at
the original labels, filling in `reviewer` and `review_labels`. `tn.agreement()` reports Cohen's kappa per label. Where
you disagree, discuss and fix `labels`, and write the decision in `notes`. Keep `review_labels` as it was, because it
is the evidence for the agreement score.

## 6. Before you commit

In any notebook, run:

```python
clauses = tn.load_new_clauses()
tn.validate_new_clauses(clauses, lexglue=tn.load_lexglue())
tn.balance_table(clauses)
```

Fix every **error**. Read every **warning**. Then commit your CSV (or put it in the group Drive folder
`new_clauses/`, where the notebooks also find it).
