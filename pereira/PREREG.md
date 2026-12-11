# Pereira 2018: does one person's model ranking match the ranking from everyone else? Pre-registration

Written 11 Dec 2026, before any model was run on these data and before any brain-prediction score was computed. This file is append only;
a change of plan is a new dated section. The commit that adds it is the timestamp.

Why: in an email thread with Martin Schrimpf (30 Nov to 8 Dec 2026) he pointed out that Brain-Score reports one median over all
subjects' voxels, and that the per-voxel scores keep a subject coordinate so rankings can be checked per person. I said I would start
with the 243-sentence Pereira 2018 reading benchmark and make one plot showing each person's model ranking next to the ranking from
everyone else, with that person left out. This is that analysis.

## 1. Data (fixed)
- Brain-Score language assembly `Pereira2018.language` (`assy_Pereira2018_language.nc`, 35,604,141 bytes), language-network voxels from
  the Pereira et al. 2018 fMRI study, as published by Brain-Score. No raw data is touched.
- Primary experiment: the 243-sentence experiment (24 stories). Only 6 subjects have it: 018, 215, 288, 289, 296, 426. So each person is
  compared with 5 others. This is small and the write-up must say so next to every number.
- Secondary experiment (same code, nothing tuned on it): 384 sentences, 9 subjects (018, 199, 288, 289, 296, 343, 366, 407, 426).
- Per subject, voxels with any missing value in that experiment's rows are dropped. Nothing else is selected.

## 2. Models (fixed list, ten)
Trained: gpt2, gpt2-medium, gpt2-large, distilgpt2, roberta-base, roberta-large, bert-base-uncased.
Controls: gpt2-untrained (GPT-2 small, random initialisation, torch seed 0), static-wte (mean of GPT-2's input token embeddings, no
context), word-count (number of words, one feature).
No model is added, dropped or swapped after seeing a score. Brain-Score's other models and GPT-2 XL are out of scope here.

## 3. Representations (fixed)
Each sentence is run alone, with no preceding sentences. Causal models (GPT-2 family): hidden state at the last token, every layer
including the embedding layer. Bidirectional models (BERT, RoBERTa): mean over the sentence's tokens excluding special tokens, every
layer. static-wte and word-count have one layer.

## 4. Encoding and score (fixed)
- Features standardised on the training folds only.
- Outer folds: scikit-learn `GroupKFold(n_splits=5)` over the story label (deterministic, no shuffling).
- Ridge regression to all of a subject's voxels. The penalty is one value per fit, chosen from 10^0 ... 10^6 (7 values) by `GroupKFold(4)`
  inside the training folds, maximising mean R^2 over voxels.
- Out-of-fold predictions are pooled over the 5 folds; per voxel Pearson r between pooled prediction and data over all sentences.
  Subject score = median r over that subject's voxels. (Brain-Score averages per fold; this pools, which I think is slightly kinder to
  small folds. It is a deliberate difference and is noted in the write-up.)
- No ceiling normalisation, so scores are raw r.

## 5. The ranking comparison (fixed)
For each held-out person s, and each model m with layers L:
1. The layer used for m is the one with the highest mean score over the other persons (not s). Persons in the "other" set are never
   tuned on s's data.
2. Person ranking: rank of m by s's own score at that layer. Group ranking: rank of m by the other persons' mean score at that layer.
   Rank 1 is best. Ties: average rank.
3. Agreement for s: Kendall's tau-b between s's scores and the others' mean scores across the ten models.
Reported: the tau for every person, the median tau, the range, the fraction of persons whose top-ranked trained model equals the
group's top-ranked trained model, and for each pair of models how many persons order them the same way as the group.

## 6. Controls and what counts as a bug, not a finding (fixed)
- C1 Trained beats untrained: in the group ranking (all persons), gpt2 must score above gpt2-untrained. If not, the pipeline is
  suspect and nothing is reported as a result until it is understood.
- C2 Row-shuffle null: shuffle the sentence order of the brain data within each subject (seed 0) and repeat the whole pipeline once;
  the median voxel score of every model must be within +/-0.05 of zero. If not, there is leakage.
- C3 Label-shuffle null for tau: permute which model each score belongs to, independently per person, 1000 times (seed 0), to give the
  tau values expected by chance with ten models. The observed median tau is compared with this.
- Unit tests on synthetic data (ranking logic, leave-one-out has no leak, tau near 1 for a world with a shared ordering, near 0 when
  there is none) must pass before any real score is computed.

## 7. How to read the outcome (fixed now)
- Median tau well above the label-shuffle null and most persons above 0.5: "one person's ranking mostly matches the others' on this data".
- Median tau near the null, or persons that disagree on the top model: say so, name the persons, and show the plot as it is.
- Six persons cannot establish an effect size. The write-up gives per-person values and the chance level, and does not claim a
  significance level for the group.
- Any result on 384 sentences is secondary. It is reported next to the 243-sentence result whatever it shows.
- No threshold, model list or analysis choice above moves after a score is seen. A different analysis is a new dated section.

## 8. What is out of scope
Ceiling normalisation, per-ROI or per-voxel rankings, context-aware passage presentation, fine-tuned or larger models, and any
claim about why a person differs.

## 9. Amendment before any real score (11 Dec 2026): pooled out-of-fold r is biased negative, so the score is the mean of per-fold r

The section 6 unit tests are meant to run before any real score. `test_encode.py` found that the section 4 score (Pearson r of the out-of-fold
predictions pooled over the 5 folds) is biased below zero when the features carry no information: on synthetic data with no signal it
returned about -0.15 on five of five unrelated feature sets, because a fold's training mean moves opposite to that fold's test mean, so
pooled predictions anti-correlate with the data. A per-fold mean of the same median-over-voxels r gave -0.05 to +0.02 on the same sets and
0.92 versus 0.917 on a real-signal set. Such a bias would push weak models (word-count, untrained GPT-2) down and could change a ranking.

Changed, nothing else: the subject score is now the mean over the 5 outer folds of the median-over-voxels Pearson r computed on that fold's
test sentences alone (this is how Brain-Score does it, which also removes the one deliberate difference noted in section 4). Folds, the penalty
grid and its selection, the model list, the layer rule and the ranking rule are unchanged. No real brain score existed when this was written.
The failing results of the pooled score on synthetic data are kept in `tests/` history (this commit's parent).

## 10. Note before any real score (11 Dec 2026): a constant prediction scores r = 0

A voxel whose predicted values are constant over a fold's test sentences has an undefined Pearson r. It carries no information, so its r is
set to 0 rather than left missing. Found by the story-leakage unit test (one-hot story features on unseen stories predict a constant), which
shows that grouped folds do block leakage once this case is scored as 0. Nothing else changes.
