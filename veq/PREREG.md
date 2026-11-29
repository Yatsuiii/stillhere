# veq pre-registration

This file is append only. Each section is committed before the code or data it talks about, and the commit that adds it is the
timestamp. Later sections never edit earlier ones; a change of plan is a new dated entry that says what changed and why.

## 1. What the scorer must do (written 21 Nov 2026, before the scorer code)

veq answers two questions for each person in a story-listening fMRI dataset:

1. Does a brain-encoding model predict this person's brain response better than cheap stand-ins such as word rate and the sound
   envelope?
2. How many real volunteers is the model's forecast worth for this person? That is, how many other people's scans, averaged, would
   match this person as closely as the model does?

The scorer takes arrays only: per-person BOLD for a set of brain areas, one forecast (or one per person) for the same areas, and named
baseline regressors. It never downloads data and never runs a model, so it carries no model's licence.

Definitions, fixed before the code is written:

- Cleaning: per row, linear detrend, optional Butterworth high-pass, z-score.
- Score (z): the Fisher-z mean over areas of the correlation between a person's BOLD row and the forecast row, both residualised on
  any control regressors plus an intercept, turned into a z against the same score for every circular shift of the forecast by at
  least `min_shift` volumes. This is the gauge StillHere used for every published number (stillhere/heldout.py, `gauge`).
- Baselines are scored with exactly the same gauge and the same controls as the model.
- "Beyond baselines": the model's z with every baseline added to the controls. A model that only tracks word rate should score near
  zero here.
- Volunteer curve: for each person and each k, the z of the average of k other people's cleaned BOLD (random draws, fixed seed),
  scored with the same gauge and controls.
- Volunteer-equivalent: the model's z placed on the curve by linear interpolation; 0 below the first point; at or above the last
  point it is reported as the largest k and flagged as at the ceiling. Per person, and for the group mean with a bootstrap 95%
  interval over people. The claim uses the lower end, rounded down.
- Beats a baseline: the model's group mean z is higher and a one-sided Wilcoxon signed-rank test on per-person differences gives
  p < 0.05 after Holm correction across baselines.

## 2. Failure injections the scorer must catch (written before the scorer code)

Each one is a test in `tests/test_failure_injections.py`, on synthetic data with a known answer. The scorer is not done until all of
them pass, and none may be loosened afterwards without a new entry here.

- F1 Null forecast: noise unrelated to the brain data gives a group mean z within +/-1, a volunteer-equivalent of 0 at the lower
  bound, and beats no baseline.
- F2 Word rate in disguise: a forecast that is word rate plus a little noise, on data that also contains a story signal, must not beat
  the word-rate baseline, and its beyond-baselines z must be within +/-1.645 for most people.
- F3 Real signal: a forecast carrying the shared story signal beats both baselines and its beyond-baselines z passes 1.645 for most
  people.
- F4 Monotone: a cleaner forecast of the same signal is worth at least as many volunteers.
- F5 Misalignment: the real-signal forecast shifted by 20 volumes scores within +/-1.5 for the group (a timing bug must not pass).
- F6 Leak: a forecast that is literally one person's own BOLD puts that person at the ceiling and the flag says so.
- F7 Scale: multiplying the forecast by 10 or adding a constant changes no number.
- F8 Inputs: mismatched lengths, NaNs or fewer than 3 people raise an error instead of returning a number.
- F9 Determinism: the same inputs and seed give byte-identical JSON.

## 3. Amendment before freezing (21 Nov 2026): F2 failed, so "beats a baseline" got stricter

With the section 1 definition, F2 failed: a forecast that is word rate plus a little noise "beat" the word-rate baseline, because its
per-person z differed from word rate's by tiny amounts in a consistent direction and the signed-rank test called that significant.
That is the exact mistake the scorer exists to catch, so the definition changes, not the test.

New definition: the model beats a baseline only if (a) its group mean z is higher, (b) the Holm-corrected one-sided Wilcoxon p on the
per-person differences is below 0.05, and (c) its beyond-baselines z is above zero for the group (one-sided Wilcoxon p < 0.05). Part
(c) asks whether the forecast carries anything the baselines do not. The F1 to F9 tests are unchanged.

The failing run is kept: `results/dev_f2_failure.txt`.

## 4. Amendment before freezing (29 Nov 2026): F2 still failed, because people were counted as independent when they were not

With section 3 in place F2 still failed (`results/dev_f2_failure_s3.txt`). The cause: when one forecast is used for every person, the
per-person beyond-baselines z values all share the same forecast noise and the same story signal, so they move together. In F2 every
single person's beyond-baselines z was below 1.645 (mean 0.55), yet the one-sided Wilcoxon over 12 people gave p = 0.0007, because
the 12 values are one draw of luck counted 12 times. Over 200 F2-type forecasts (seeds 100 to 299, same synthetic world) the section 3
test fired on 16.5% of them at a nominal 5%.

Change to part (c) of "beats a baseline", which only gets stricter: in addition to the section 3 Wilcoxon, the group beyond-baselines
score must pass a group shift test. The group score is the mean over people of the beyond-baselines Fisher z; its null is the same
group mean with the forecast circularly shifted by the same amount for every person (every shift from `min_shift` to T - `min_shift`).
The group z is (real - null mean) / null sd and must exceed 1.645. This keeps people correlated with each other exactly as they are
in the data, so a shared lucky draw is not counted once per person. It is reported as `beyond_baselines.group_shift_z`.

Checked on the dev world before this entry was written (`results/dev_f2_group_shift.txt`): F2 group shift z 1.33, F1 0.11, F3 14.38;
the 200-seed sweep fired on 0 of 200 F2-type forecasts. The F1 to F9 tests are unchanged.

## 5. Frozen (29 Nov 2026)

With the section 4 scorer all nine failure injections pass (`results/failure_injections_s4.txt`); the tests are byte-identical to the
commit that first added them (cd70ba5). The scorer files are pinned in `FROZEN.sha256`. Any later change to them is a new entry here
first, and the failure tests run again.

## 6. First real-data example: Narratives, train on three stories, forecast Bronx (written 29 Nov 2026, before any Bronx scan is read)

Data: Narratives (OpenNeuro ds002345, fMRIPrep fsaverage5 surfaces on the public fcp-indi bucket). Only the stories whose audio the
dataset authors release under CC0 are used. Training: merlin, sherlock, 21styear. Test: bronx (all 47 listeners in participants.tsv,
minus any in `code/scan_exclude.json`, which lists none for bronx). Nothing from bronx BOLD is read until this entry is pushed. Only
bronx's audio and word timings (`stimuli/gentle/bronx/align.csv`) are read before then, to build the forecast and the baselines.
Timing: the audio file and the scan have the same length (checked on pieman: 300 volumes, 450.0 s of audio), so audio second 0 is
volume 0.

Areas: Schaefer 2018, 400 parcels, 7 networks, fsaverage5 (CBIG). A parcel's series is the mean of its vertices.

The model ("glove"): each second of audio gets the mean GloVe vector (glove-wiki-gigaword-100, from the gensim-data GitHub release) of
the words that start in it, plus that second's word count. Features are z-scored, then copied at delays of 2 to 8 s. Ridge maps them
to the group-mean training BOLD, interpolated to 1 Hz. Up to 20 listeners per training story, cleaned per listener (detrend, 0.01 Hz
high-pass, z-score). The ridge alpha is chosen from logspace(1, 6, 11) by leave-one-story-out correlation across the three training
stories. The forecast is read at each volume's time.

Scored areas: the 40 parcels (top 10%) with the highest leave-one-story-out correlation at the chosen alpha. They are chosen from the
training stories only and listed in the results file.

Control ("shuffled"): the same fitted ridge, fed vectors where every word type is given another type's GloVe vector (a fixed
permutation, seed 20261129). Word timing and word count are kept, so this is a real-data analogue of F2. It must not beat word rate.

Baselines (veq.regressors): word rate (words starting per second) and the audio envelope, each convolved with the SPM HRF and read
at each volume.

Scoring: veq.score with tr 1.5, high_pass 0.01, min_shift 15, ks (1, 2, 4, 8, 16, 32, 46), reps 20, seed 20261129, nboot 10000. Only
the story window is scored: volumes 8 to 364 (event_meta.json onset 8, duration 357).

What gets claimed:
- The model is reported as beating word rate only if veq's verdict says `word_rate` is beaten (the section 4 rule). If it is not,
  the result says so plainly.
- The volunteer-equivalent claim is veq's `worth_at_least` (lower bound, rounded down).
- The shuffled control is reported next to it whatever it scores. If the control beats word rate, the scorer or this pipeline has a
  hole, and that is reported before anything else.

Exploratory, one run. If anything above has to change after bronx is read, the change is a new dated entry, and the first run's
output stays in the results.

## 7. Amendment after the first bronx run (29 Nov 2026): the audio was misaligned, fixed by the dataset's own event files

Run 1 (`results/narratives_bronx_run1_misaligned.txt`) gave the GloVe model a group z of -0.46. It beat nothing. The baselines were
near zero as well (word rate 0.14, envelope -0.30), even in auditory parcels where listeners agree strongly with each other
(leave-one-out ISC up to 0.54). That pattern means a timing bug, not a result. Section 6 took audio second 0 as volume 0 for every
story because that held for pieman. It does not hold for every story. The BIDS events files on OpenNeuro say where each audio file
starts in the scan: the onset of the first event whose stim_file is that story's audio. That is 0 s for pieman and 21styear (checked
against first-word times: story event 15 s vs first word 15.1 s; 21 s vs 21.2 s), 4.5 s for merlin and sherlock (33.5 s vs 4.5 +
29.4 s and 4.5 + 29.7 s), and 12 s for bronx. So run 1 had bronx off by 12 s and merlin and sherlock off by 4.5 s.

A check of the group-mean bronx BOLD against the HRF word-rate and envelope regressors, read at a grid of offsets
(`scripts/bronx_alignment_check.py`, `results/bronx_alignment_check.txt`), peaks with the audio starting about 9 to 10.5 s into the
scan (word rate r 0.33). At 0 s it is 0.07. That check used bronx BOLD. It is reported, but it does not set the offset.

Change: audio start in the scan = the onset of the first events.tsv row for that story, read from the first listener's events file.
This is a metadata rule fixed without looking at any model score. It gives bronx 12 s, not the grid peak. Training features and
targets, the bronx forecast and both baselines all use it. The ridge is refit, the 40 areas are chosen again from training only, and
everything else in section 6 is unchanged. Run 1 stays in the results.

## 8. Result of the section 7 run (29 Nov 2026)

`results/narratives_bronx.json`, `results/narratives_bronx_run2.txt`. 47 bronx listeners, 40 areas (left and right temporal and
auditory parcels), audio starting 12 s into the scan.

The GloVe ridge does not beat word rate. Its group z is 0.77 (95% CI 0.45 to 1.10). The word-rate baseline scores 1.10 and the
envelope 1.14, so both cheap stand-ins are higher than the model. Beyond the baselines it is 0.05 (group shift z 0.17). It is worth 0
volunteers: one other listener's scan already gives z 2.50, and 46 others give 6.55.

The shuffled-vector control scores 0.65, beats nothing, and is -0.13 beyond the baselines. So the scorer did not let the real-data F2
analogue through.

What this says: this word-vector encoder, trained on three stories, carries nothing about bronx that word timing and loudness do
not already carry. That is a result about this model and not about veq. No further runs on bronx with a changed model will be
claimed as held out.
