# Zainab: dataset contribution, class weighting, final model and ethics

Report material based on my [notebook](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Zainab_ToSCollection_ClassWeights_FinalModel.ipynb) and the shared [results](https://github.com/laoneya31/IAT-360-NLP-Group20/tree/main/results).

## 1. Dataset contribution

I collected and annotated 50 sentences from Instagram's Terms of Service in December 2026. I followed the group's [labelling guide](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/docs/LABELLING_GUIDE.md), using the eight unfair-clause categories and leaving the label empty when none applied. The dataset is available [here](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/data/new_clauses/zainab_instagram.csv).

The dataset did not meet every category quota: 31 sentences were labelled fair, and none were labelled arbitration. Two clauses were flagged as similar to existing LexGLUE training sentences (similarity 0.93 and 0.83). These were not replaced, so the custom test results may overestimate performance on completely unseen text. The exact regional version and raw-source archive location still need confirmation.

I also reviewed 10 of Daksh's Discord clauses. This review was partially AI assisted and should not be interpreted as fully independent human annotation. The group agreement statistics should be interpreted with this limitation in mind.

## 2. Bias, privacy and ethics

The CLAUDETTE categories underlying LexGLUE were developed in a European consumer-law context (Lippi et al., 2019). These labels may not fully reflect Canadian legal standards. The training data also contains older Terms of Service from established platforms, so it may not represent newer services or emerging policy concerns such as AI training on user content. Such clauses can remain unflagged simply because they fall outside the eight supported categories.

Class imbalance is another concern. The original training split contains 191 limitation-of-liability examples but only 28 arbitration examples. I tested class weighting to give less common positive labels more influence during training. Although mild weighting improved arbitration performance on validation, the final model still struggles with this category on current Terms of Service.

Privacy risks are relatively limited in the collected dataset because it consists of public policy text rather than private user records. However, public availability does not remove copyright or licensing obligations. LexGLUE is licensed CC BY 4.0, and the additional CLAUDETTE corpus is licensed CC BY-NC 2.5, which restricts commercial use. Sources should be credited and licensing reviewed before deployment.

The main ethical risk is users treating predictions as legal advice. On our custom dataset, the final model has macro precision of approximately 0.95 but macro recall of 0.59. A missing flag does not mean that a clause is safe or legally fair. A future interface should present flags as clauses worth reading, explain the supported categories, and clearly communicate uncertainty and limitations rather than making legal judgments.

## 3. Class weighting experiment

The `pos_weight_power` hyperparameter controls the strength of positive class weighting in the multi-label loss. Rare positive labels receive greater importance during training. I tested 0.25, 0.5 and 1.0 against the unweighted baseline, keeping the other baseline settings unchanged. Mild weighting was expected to improve recognition of rare labels, while stronger weighting could increase false positives and reduce precision. This hypothesis is described retrospectively.

| Class weight | Validation macro-F1 | Micro-F1 | Macro precision | Macro recall | Change vs baseline | Best epoch |
|---|---:|---:|---:|---:|---:|---|
| 0 (baseline) | 0.733 | 0.734 | 0.713 | 0.787 | — | 5 of 7 |
| **0.25** | **0.756** | 0.749 | 0.722 | 0.805 | +0.022 | 10 of 10 |
| 0.5 | 0.734 | 0.738 | 0.677 | 0.821 | +0.000 | 10 of 10 |
| 1.0 | 0.713 | 0.713 | 0.650 | 0.809 | -0.021 | 8 of 10 |

Changes are rounded from the underlying scores. The 0.25 setting performed best, exceeding the group's observed run-to-run variation of 0.012. The 0.5 setting was effectively tied with the baseline, while full weighting reduced macro-F1. Stronger weighting increased recall relative to baseline but reduced precision. I recommended 0.25 for the final model. The improvement is promising but is not a formal significance test or a multi-seed confirmation of this weighting setting.

## 4. Per-label performance and overfitting

| Label | Baseline F1 | Weight 0.25 | Weight 0.5 | Weight 1.0 |
|---|---:|---:|---:|---:|
| LTD | 0.688 | 0.719 | 0.717 | 0.698 |
| TER | 0.791 | 0.760 | 0.778 | 0.748 |
| CH | 0.676 | 0.754 | 0.686 | 0.688 |
| CR | 0.714 | 0.698 | 0.697 | 0.638 |
| USE | 0.780 | 0.739 | 0.750 | 0.654 |
| LAW | 0.800 | 0.848 | 0.848 | 0.882 |
| J | 0.895 | 0.895 | 0.872 | 0.872 |
| A | 0.522 | 0.632 | 0.522 | 0.522 |

At 0.25, the largest improvements were arbitration (+0.110), unilateral change (+0.078) and choice of law (+0.048). Contract by using, termination and content removal decreased. The small number of validation examples for rare labels means individual label changes should be interpreted cautiously.

| Class weight | Training macro-F1 at best epoch | Validation macro-F1 | Gap |
|---|---:|---:|---:|
| Baseline | 0.941 | 0.733 | 0.208 |
| 0.25 | 0.995 | 0.756 | 0.239 |
| 0.5 | 0.989 | 0.734 | 0.255 |
| 1.0 | 0.986 | 0.713 | 0.273 |

![Class weighting training curves](../results/figures/curves_pos_weight_power.png)

All runs showed overfitting, with training performance substantially higher than validation performance. Stronger weighting increased this gap. The 0.25 and 0.5 runs reached their best validation score at the ten-epoch limit, so early stopping did not establish that they had reached a plateau. Nevertheless, 0.25 was the best observed configuration. Class weighting improved some rare labels but did not solve overfitting.

## 5. Final model

I trained the combined final model using the following configuration:

| Setting | Value |
|---|---|
| Learning rate | 3e-5 |
| Batch size | 16 |
| Maximum sequence length | 128 |
| Positive class weight power | 0.25 |
| Extra training data | Enabled |

Learning rate and extra data were selected based on Daksh's experiments. Batch size and maximum sequence length remained at baseline values, consistent with the group's tuning recommendations. The final training set contained 5,532 original sentences and 2,905 additional sentences, for a total of 8,437.

| Validation metric | Baseline | Final |
|---|---:|---:|
| Macro-F1 | 0.733 | 0.743 |
| Micro-F1 | 0.734 | 0.730 |
| Macro precision | 0.713 | 0.725 |
| Macro recall | 0.787 | 0.795 |
| Accuracy | 0.942 | 0.944 |
| Unfair-clause F1 | 0.783 | 0.785 |
| BCE loss | 0.02555 | 0.02577 |
| Best epoch | 5 of 7 | 4 of 6 |

The final validation macro-F1 improvement of approximately 0.010 was within the observed run-to-run variation of 0.012. Training macro-F1 was 0.962 at the retained epoch, leaving a gap of 0.219. Early stopping retained epoch four, but overfitting remained. Combining individually promising settings did not guarantee a larger improvement. The final weights were saved to the shared Drive and the validation results committed to GitHub. The report team should insert and verify the shared weights link.

Lavanya's final evaluation found that macro-F1 was unchanged on LexGLUE test (0.800), improved on balanced LexGLUE (0.883 to 0.897), unseen ToS (0.762 to 0.770), and our 198 clauses (0.671 to 0.705). Edge-case macro-F1 decreased slightly (0.665 to 0.660), although exact correct predictions increased from 34/55 to 36/55. These are modest gains, not evidence that the model is reliable in every situation. See Lavanya's report for the full evaluation.

## 6. Challenges

- **Uneven label coverage:** Instagram's collected clauses did not cover all categories equally. I retained the actual distribution rather than inventing examples to meet quotas. The quota remains incomplete.
- **Training-data overlap:** Two Instagram clauses were flagged by the shared similarity check. They remain an evaluation limitation; a future evaluation should exclude overlapping clauses or report scores with and without them.
- **Excessive class weighting:** Full weighting lowered precision and macro-F1. Comparing three strengths against the same baseline helped identify a more useful setting.
- **Overfitting and small gains:** I used validation macro-F1, training curves and the group's run-to-run noise estimate rather than relying on accuracy or small numerical improvements alone.

## References

- Chalkidis, I., et al. (2022). LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. https://arxiv.org/abs/2110.00976
- Lippi, M., et al. (2019). CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service. https://arxiv.org/abs/1805.01217
- Drawzeski, K., et al. (2021). A Corpus for Multilingual Analysis of Online Terms of Service. https://aclanthology.org/2021.nllp-1.1/
- LexGLUE dataset: https://huggingface.co/datasets/coastalcph/lex_glue
- Additional ToS corpus: https://huggingface.co/datasets/joelniklaus/online_terms_of_service
