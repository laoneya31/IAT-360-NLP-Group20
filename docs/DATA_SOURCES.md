# Data, model and tool sources

| What | Source | Licence | How we use it |
|---|---|---|---|
| LexGLUE UNFAIR-ToS | [coastalcph/lex_glue](https://huggingface.co/datasets/coastalcph/lex_glue), config `unfair_tos` | CC BY 4.0 | Training (5,532 sentences), validation (2,275) and test (1,607). Downloaded in each notebook, not copied into this repo |
| Extra training data: CLAUDETTE multilingual ToS corpus, English part | [joelniklaus/online_terms_of_service](https://huggingface.co/datasets/joelniklaus/online_terms_of_service) (Drawzeski et al., 2021) | CC BY-NC 2.5 (non-commercial; our use is education and research) | 2,908 sentences added to training (`extra_data=True`) after removing every sentence that is the same clause as one in LexGLUE; 701 sentences of 3 ToS not in LexGLUE form the `test_new_tos` test set. Downloaded in each notebook, not copied into this repo |
| Legal-BERT | [nlpaueb/legal-bert-base-uncased](https://huggingface.co/nlpaueb/legal-bert-base-uncased) | CC BY-SA 4.0 | Pre-trained model we fine-tune. Our fine-tuned models are derived works, so they are shared under CC BY-SA 4.0 too |
| Our new clauses | `data/new_clauses/*.csv`, sentences from current ToS of apps (sources in each row's `source_url`) | The ToS text belongs to each company. We quote about 50 single sentences per app, with the source, for non-commercial education and research; we rely on fair dealing for these purposes (Canadian Copyright Act, s. 29) and say so in the report | Our own balanced test set |
| Our edge cases | `data/edge_cases.csv`, written by us | Ours | Test set of 55 invented sentences that probe known weaknesses |
| Hugging Face Transformers, Datasets | [transformers](https://github.com/huggingface/transformers), [datasets](https://github.com/huggingface/datasets) | Apache 2.0 | Training and data loading |
| scikit-learn | [scikit-learn](https://scikit-learn.org) | BSD 3-Clause | Metrics |
| Label Studio (optional) | [labelstud.io](https://labelstud.io/) | Apache 2.0 | Labelling tool |
| Course notebook | [NLP-Week1-Text-Classification](https://github.com/IAT-ExploringAI-2026/NLP-Week1-Text-Classification) | Course material | Structure of the fine-tuning code |

There are no privacy concerns in the data: Terms of Service are public documents, and the sentences contain no personal
information. If a copied sentence ever names a private person, leave it out.

## Citations

- Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M., & Aletras, N. (2022).
  LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. *Proceedings of ACL 2022*, 4310-4330.
  https://arxiv.org/abs/2110.00976
- Drawzeski, K., Galassi, A., Jablonowska, A., Lagioia, F., Lippi, M., Micklitz, H.-W., Sartor, G., Tagiuri, G., &
  Torroni, P. (2021). A Corpus for Multilingual Analysis of Online Terms of Service. *Proceedings of the Natural Legal
  Language Processing Workshop 2021*, 1-8. https://aclanthology.org/2021.nllp-1.1/
- Lippi, M., Pałka, P., Contissa, G., Lagioia, F., Micklitz, H.-W., Sartor, G., & Torroni, P. (2019). CLAUDETTE: an
  automated detector of potentially unfair clauses in online terms of service. *Artificial Intelligence and Law*, 27,
  117-139. https://arxiv.org/abs/1805.01217
- Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., & Androutsopoulos, I. (2020). LEGAL-BERT: The Muppets
  straight out of Law School. *Findings of EMNLP 2020*, 2898-2904. https://aclanthology.org/2020.findings-emnlp.261/
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding. *NAACL 2019*. https://arxiv.org/abs/1810.04805
- Mosbach, M., Andriushchenko, M., & Klakow, D. (2021). On the Stability of Fine-tuning BERT: Misconceptions,
  Explanation, and Strong Baselines. *ICLR 2021*. https://arxiv.org/abs/2006.04884
- Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *EMNLP 2020: System
  Demonstrations*. https://aclanthology.org/2020.emnlp-demos.6/
