# Lavanya: report sections

Report material for my sections. Numbers come from
[`notebooks/Lavanya_Labels_MaxLength_FinalEvaluation.ipynb`](https://github.com/laoneya31/IAT-360-NLP-Group20/blob/main/notebooks/Lavanya_Labels_MaxLength_FinalEvaluation.ipynb)
and the files in [`results/`](https://github.com/laoneya31/IAT-360-NLP-Group20/tree/main/results).

## Introduction

Almost every app asks its users to accept its Terms of Service (ToS) before they can use it, but these documents are
long and written in legal language, so most people click *I agree* without reading them. Hidden in them are clauses
that can work against the user, such as the company being able to delete an account for any reason, change the terms
at any time, or avoid responsibility for lost data. Our project fine-tunes Legal-BERT (Chalkidis et al., 2020), a
BERT model pre-trained on legal text, to read a ToS one sentence at a time and flag clauses that may be unfair. This
is a supervised, multi-label text classification task: the model is trained on sentences labelled by legal experts
(LexGLUE UNFAIR-ToS), and each sentence can have any of eight unfair-clause labels (limitation of liability,
unilateral termination, unilateral change, content removal, contract by using, choice of law, jurisdiction and
arbitration) or none, meaning it is fair. Our target users are students and other everyday users who sign up for apps
such as Spotify, TikTok, Discord and Instagram. The model could run in a browser extension, or in a phone app, that
highlights the risky sentences of a ToS before the user agrees, so they can read the few clauses that matter instead
of the whole document. It is meant to help people notice these clauses, not to replace legal advice.
