# sEMG Gesture Classification — Ninapro DB5

A classical feature-extraction and classification pipeline for surface EMG gesture recognition, built to test whether a targeted feature addition (zero-crossing count) generalizes across subjects.

## Dataset and protocol

- **Dataset:** Ninapro DB5, Exercise 1, subjects 1–3 (`S{n}_E1_A1.mat`)  
- **Classes:** 13 — rest plus 12 gestures, taken from `restimulus` (the corrected stimulus labels, which account for the delay between cue presentation and actual movement onset)  
- **Windowing:** 200 ms windows with a 10 ms increment. At the 200 Hz sampling rate this is 40 samples per window, stepping 2 samples — approximately 95% overlap between consecutive windows.  
- **Split:** train on repetitions {1, 3, 4, 6}, test on {2, 5}, using `rerepetition`. Splitting by whole repetition rather than randomly across samples prevents leakage: because consecutive windows overlap heavily, a random split would place near-duplicate windows in both training and test sets and inflate the reported accuracy.  
- **Labeling:** each window takes the label of its center sample.

## Features and model

Two configurations were compared:

| Configuration | Features per channel | Total features |
| :---- | :---- | :---- |
| Baseline | MAV, WL | 32 |
| With ZC | MAV, WL, ZC | 48 |

All features are computed per channel across 16 channels.

- **MAV** — mean absolute value, an amplitude measure  
- **WL** — waveform length, the summed absolute difference between consecutive samples  
- **ZC** — zero-crossing count, with a magnitude threshold of 0.01 so that small noise fluctuations around zero are not counted as crossings

Classifier: Linear Discriminant Analysis (scikit-learn defaults).

## Results

Macro F1 across subjects, baseline versus with ZC:

| Subject | MAV+WL | MAV+WL+ZC | Δ |
| :---- | :---- | :---- | :---- |
| 1 | 0.69 | 0.72 | \+0.03 |
| 2 | 0.69 | 0.69 | 0.00 |
| 3 | 0.72 | 0.74 | \+0.02 |

**Overall accuracy is not a meaningful metric here.** Rest (class 0\) accounts for roughly 62% of test windows and is classified almost perfectly, so overall accuracy sits at 0.82–0.86 in every configuration and mostly measures how well the model detects the absence of a gesture. Macro averages, which weight every class equally, are the honest metric and are reported throughout.

## Findings

**Zero-crossing count helps where amplitude features fail badly, and where that happens is subject-specific.**

ZC was added after subject 1's baseline showed class 1 recall at 0.24, with the misclassified windows concentrated in class 2 (precision 0.41). MAV and WL are both amplitude-derived, so the hypothesis was that classes differing in oscillation frequency but not amplitude would be indistinguishable to them, and that a frequency-sensitive feature would separate them.

On subject 1 the effect was large: class 1 F1 rose from 0.36 to 0.57, class 2 precision from 0.41 to 0.50, and macro F1 from 0.69 to 0.72.

Repeating the same before/after comparison on subjects 2 and 3 showed the effect does not generalize. Class 1 F1 changed by −0.03 and \+0.03 respectively, and macro F1 by 0.00 and \+0.02. Class 1 was not a weak class in those subjects to begin with (baseline F1 0.61 and 0.65), so there was little for ZC to recover.

The one comparable gain elsewhere was subject 3, class 7: F1 rose from 0.29 to 0.42. Both of the large ZC gains in this experiment occurred on classes whose baseline performance was already poor, and in each case it was a different class.

**Degradation was also subject-specific.** Class 6 F1 fell from 0.53 to 0.47 in subject 1 but was unchanged in subjects 2 (0.56) and 3 (0.70). Adding 16 features is not uniformly beneficial; on subject 2 it left macro F1 flat while reducing macro precision from 0.77 to 0.73.

**Interpretation.** The weak classes differ per subject — subject 1's worst class is 6, subject 3's are 3 and 7 — which is consistent with Myo armband rotation varying between recordings, changing which muscles sit under which electrodes, rather than with a fixed anatomical property of the gestures themselves. A confusion matrix from a single subject describes that subject's electrode placement as much as it describes the classification task, which is a practical argument for per-user calibration in myoelectric control.

**One pattern does hold across all three subjects:** classes 5 and 8 show consistently high precision with markedly lower recall (class 5: precision 0.97/0.85/1.00, recall 0.75/0.58/0.59; class 8: precision 0.97/0.99/0.96, recall 0.64/0.65/0.80). When the model predicts these gestures it is almost always correct, but it misses many instances — a systematic under-prediction that is not subject-specific and would be the next thing to investigate.

## Limitations

- **Within-subject only.** Training and testing are done per subject. No cross-subject generalization was tested, which is the harder and more practically relevant problem.  
- **Three of ten subjects.** DB5 contains ten; only subjects 1–3 were used.  
- **Exercise 1 only.** DB5 contains three exercise blocks.  
- **ZC threshold untuned.** Fixed at 0.01 with no sensitivity analysis, so it is unknown whether the ZC results are robust to this choice or an artifact of it.  
- **Incomplete feature set.** MAVS and SSC from the Hudgins time-domain set are not implemented.  
- **Single classifier.** LDA only, with no comparison against SVM, random forest, or other alternatives.  
- **No variance estimate.** One fixed train/test split per subject, run once. Differences of a few points may fall within noise, and nothing here establishes that they do not.

## Running it

Requires `numpy`, `scipy`, and `scikit-learn`.

Place the extracted subject folders so that the `.mat` files are reachable, adjust the path in `load_subject()`, then:

for s in \[1, 2, 3\]:

    for use\_zc in \[False, True\]:

        y\_true, y\_pred \= evaluate\_subject(s, use\_zc=use\_zc)

        print(classification\_report(y\_true, y\_pred))

## Full results

### Per-class classification reports, all subjects and configurations Subject 1, MAV+WL

              precision    recall  f1-score   support

           0       0.89      1.00      0.94     13286

           1       0.73      0.24      0.36       803

           2       0.41      0.75      0.53       555

           3       0.86      0.75      0.80       726

           4       0.90      0.75      0.82       672

           5       0.97      0.73      0.83       678

           6       0.75      0.41      0.53       703

           7       0.70      0.67      0.68       805

           8       0.98      0.67      0.80       787

           9       0.73      0.53      0.61       573

          10       0.87      0.70      0.77       517

          11       0.65      0.52      0.58       645

          12       0.86      0.62      0.72       660

    accuracy                           0.85     21410

   macro avg       0.79      0.64      0.69     21410

weighted avg       0.85      0.85      0.84     21410

### Subject 1, MAV+WL+ZC

              precision    recall  f1-score   support

           0       0.92      0.99      0.95     13286

           1       0.63      0.52      0.57       803

           2       0.50      0.83      0.63       555

           3       0.87      0.78      0.82       726

           4       0.91      0.74      0.82       672

           5       0.97      0.75      0.85       678

           6       0.70      0.36      0.47       703

           7       0.61      0.73      0.66       805

           8       0.97      0.64      0.77       787

           9       0.72      0.50      0.59       573

          10       0.94      0.77      0.85       517

          11       0.66      0.56      0.60       645

          12       0.85      0.69      0.76       660

    accuracy                           0.86     21410

   macro avg       0.79      0.68      0.72     21410

weighted avg       0.86      0.86      0.86     21410

### Subject 2, MAV+WL

              precision    recall  f1-score   support

           0       0.87      0.98      0.92     13998

           1       0.58      0.65      0.61       907

           2       0.67      0.57      0.61       811

           3       0.66      0.75      0.70      1018

           4       0.67      0.63      0.65       948

           5       0.93      0.56      0.70       902

           6       0.65      0.50      0.56       941

           7       0.71      0.60      0.65      1045

           8       0.98      0.67      0.80       779

           9       0.80      0.61      0.69       707

          10       0.96      0.67      0.79       736

          11       0.75      0.59      0.66       644

          12       0.74      0.50      0.60       739

    accuracy                           0.82     24175

   macro avg       0.77      0.64      0.69     24175

weighted avg       0.82      0.82      0.81     24175

### Subject 2, MAV+WL+ZC

              precision    recall  f1-score   support

           0       0.92      0.96      0.94     13998

           1       0.49      0.72      0.58       907

           2       0.68      0.56      0.62       811

           3       0.60      0.80      0.69      1018

           4       0.69      0.64      0.66       948

           5       0.85      0.58      0.69       902

           6       0.65      0.49      0.56       941

           7       0.64      0.62      0.63      1045

           8       0.99      0.65      0.78       779

           9       0.79      0.61      0.69       707

          10       0.94      0.77      0.85       736

          11       0.74      0.58      0.65       644

          12       0.54      0.68      0.60       739

    accuracy                           0.83     24175

   macro avg       0.73      0.67      0.69     24175

weighted avg       0.83      0.83      0.82     24175

### Subject 3, MAV+WL

              precision    recall  f1-score   support

           0       0.89      0.96      0.92     14444

           1       0.63      0.68      0.65       670

           2       0.91      0.86      0.88       607

           3       0.53      0.41      0.47       740

           4       0.99      0.78      0.87       631

           5       1.00      0.58      0.73       787

           6       0.90      0.57      0.70       716

           7       0.27      0.30      0.29       651

           8       0.96      0.78      0.86       513

           9       0.92      0.63      0.75       618

          10       0.71      0.77      0.74       566

          11       0.68      0.71      0.69       577

          12       0.93      0.78      0.85       583

    accuracy                           0.85     22103

   macro avg       0.79      0.68      0.72     22103

weighted avg       0.85      0.85      0.85     22103

### Subject 3, MAV+WL+ZC

              precision    recall  f1-score   support

           0       0.90      0.96      0.93     14444

           1       0.66      0.71      0.68       670

           2       0.88      0.86      0.87       607

           3       0.51      0.44      0.47       740

           4       0.97      0.79      0.87       631

           5       1.00      0.59      0.74       787

           6       0.92      0.57      0.70       716

           7       0.37      0.49      0.42       651

           8       0.96      0.80      0.87       513

           9       0.92      0.63      0.75       618

          10       0.66      0.78      0.71       566

          11       0.71      0.73      0.72       577

          12       0.93      0.77      0.84       583

    accuracy                           0.86     22103

   macro avg       0.80      0.70      0.74     22103

weighted avg       0.86      0.86      0.86     22103  
