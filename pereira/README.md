# Per-person versus leave-one-out model ranking, Pereira 2018

One question: if you rank language models by how well they predict one person's fMRI, does that ranking match the one you get from everyone else? The plan was written before any model was run: [PREREG.md](PREREG.md) (committed locally first, published together with the results, so its timestamp is mine).

## Setup
- Data: the Pereira 2018 reading benchmark as packaged in Brain-Score (`Pereira2018.language`). The 243-sentence experiment has 6 people (018, 215, 288, 289, 296, 426), the 384-sentence experiment has 9. The 243-sentence set is the primary analysis, the 384-sentence set secondary.
- Ten models: gpt2, gpt2-medium, gpt2-large, distilgpt2, roberta-base, roberta-large, bert-base-uncased, plus three controls (gpt2-untrained, static word embeddings, word count). Features are taken per layer, one sentence at a time (causal models: last token; bidirectional: mean over tokens).
- Score for a person and model and layer: ridge regression from features to voxels, 5 outer folds grouped by story, alpha chosen by an inner grouped 4-fold, score = the mean over folds of the median over voxels of the Pearson r. Each person's score for a model is its best layer.
- Agreement for a person: Kendall's tau-b between that person's ten model scores and the mean score of all other people, with the same best-layer rule applied inside the group (leave one person out). Chance: tau from 1000 label shuffles per person, median compared with the observed median.
- Code: `features.py`, `encode.py`, `ranking.py`, `run.py`, `plot.py`, 13 unit tests (`test_encode.py`, `test_ranking.py`). Results and plots: `results/`.

## Result
| experiment | people | tau per person | median tau | chance, 95th percentile of the median | people above 0.5 |
| --- | --- | --- | --- | --- | --- |
| 243 sentences (primary) | 6 | 0.33, 0.16, 0.07, 0.29, 0.24, 0.16 | 0.20 | 0.20 | 0 of 6 |
| 384 sentences (secondary) | 9 | 0.38, 0.60, 0.42, 0.69, 0.73, 0.73, 0.56, 0.16, 0.56 | 0.56 | 0.20 | 6 of 9 |

- **243 sentences:** the median equals the 95th percentile of chance, so the agreement is at the edge of what chance produces, and the six people's top models are all different (gpt2, static word embeddings, untrained gpt2, gpt2-medium, distilgpt2, gpt2-large). With six people this is inconclusive, not a finding that rankings fail to hold.
- **384 sentences:** the median is well above chance and the top model is mostly a BERT or RoBERTa variant. The same caveat about n applies.
- Plots: [243](results/243sentences/ranking.png), [384](results/384sentences/ranking.png): per person, the ranking from everyone else on the left, the person's own on the right, plus tau per person.

## Controls, and the one that failed
- C1, trained beats untrained in the group ranking: passed in both experiments (group mean best-layer r for gpt2 0.170 against 0.105 for untrained on 243, 0.122 against 0.058 on 384).
- C2, shuffled-brain null within +-0.05: **failed**. The largest median voxel r over all models and layers was 0.120 in both experiments, and 11% (243) and 7% (384) of cells exceeded 0.05. The null mean is close to zero (0.008 and 0.002) and its standard deviation is about 0.04, so I read this as noise that my bound did not allow for (it is the maximum over 370 cells per person), not leakage. I did not move the bound. The practical consequence is that score differences smaller than about 0.05 between models are not interpretable.
- C3, label-shuffle null for tau: computed, used above.

## Deviations from PREREG.md, all made before any real score
- Section 9: a pooled out-of-fold r is biased negative under no signal (about -0.15), so the score is the per-fold mean instead.
- Section 10: a constant prediction gets r = 0 (it gave NaN), and the tie-handling test expectation was corrected.

## Not done
- Brain-Score's own per-voxel ceiling normalization was not applied; scores here are raw median voxel r.
- Subjects and voxel selection follow the packaged assembly, not a re-derivation.
- No claim about the full benchmark, other languages, or the 384 set being independent of the 243 set (five of the six people in the 243 set also appear in the 384 set).
