# VoiceGuard: project report

*An AI voice deepfake detector, and an honest look at how well such detectors work
outside the lab.*

Code: this repository (MIT). No audio data or model weights are included.

---

## 1. The problem

AI can now copy a person's voice from a few seconds of audio. That makes a new kind
of scam cheap: a call or voice note that sounds like a relative asking for money.
Deepfake-speech detectors exist, and many report near-perfect scores. But those
scores come from benchmarks whose test audio is recorded in the same conditions as
their training audio. Real scam audio comes from phones, messaging apps and social
media: compressed, noisy, and made with newer voice generators.

**The question:** how well does a state-of-the-art detector really work once the
audio leaves the lab, and can we make it work better?

## 2. Goals

1. Build a working detector based on a strong published model.
2. Measure it **honestly**: with test sets the model never saw, chosen and used so
   the reported numbers can't be quietly tuned to look good.
3. Try to **improve** it by training our own models.
4. Make it **usable**: a web demo anyone can record a voice into.

## 3. Words used in this report

| Word | Meaning |
|---|---|
| **Score** | The model's output for a clip, from 0 (surely real) to 1 (surely fake) |
| **Threshold** | The line that turns a score into a verdict: above = fake |
| **False alarm** | A real person called fake |
| **Miss** | A fake called real |
| **EER** (equal error rate) | The error when the threshold is placed so false alarms = misses, chosen *in hindsight*. Measures how well a model separates real from fake. Lower is better. |
| **HTER** (half total error rate) | (false alarms + misses) / 2, with the threshold frozen *before* seeing the test set. The honest, real-life number. Lower is better. |
| **Epoch** | One pass through all the training clips |
| **Run** | One complete training of a model |

## 4. Data

| Set | Clips | Role |
|---|---|---|
| ASVspoof 2019 LA train | 25,380 | Training (all runs) |
| ASVspoof 5 train | 182,357 | Extra training data (Run 3) |
| ASVspoof 2019 LA dev | 24,844 | Picks the best epoch, freezes the threshold |
| Messy dev | 24,844 | The same dev clips with noise, phone-line filtering and MP3 compression: sets the threshold for real-world audio |
| ASVspoof 2021 DF (sample of part 00) | 25,535 | **Referee**: chooses between our runs |
| In-the-Wild (Müller et al., 2022) | 31,779 (19,963 real, 11,816 fake) | **Final exam 1**: real deepfakes of public figures, from the internet |
| ML-ITW (Xue et al., 2026) | 24,529 (18,168 real, 6,361 fake) | **Final exam 2**: social-media clips (TikTok, YouTube, X, …) in 14 languages |

Every clip is converted to 16 kHz mono and cut or repeat-padded to about 4 seconds
(64,600 samples), the input the model expects.

## 5. The model

**SSL-AASIST** (Tak et al., Odyssey 2022), a strong published design:

- **XLS-R** (Meta, wav2vec 2.0, 300M parameters, pretrained on 436k hours of speech
  in 128 languages) turns raw audio into features.
- **AASIST** (Jung et al., 2022), a graph-attention network, looks at patterns
  across time and frequency and outputs real vs fake.

The authors' code only runs on an old library (fairseq). We **ported** it to Hugging
Face `transformers`, renaming the weights, and checked that the authors' released
models give the same results through our code.

Training (our runs): all 300M parameters are fine-tuned with a very small learning
rate (1e-6), a weighted loss for the 9:1 fake/real imbalance, and early stopping on
dev EER (Run 4: none). A full checkpoint is saved every epoch, so a job stopped by
the cluster resumes where it left off.

## 6. How we kept the evaluation honest

Each dataset has exactly one job, and nothing we test on is ever trained on:

1. **Dev** picks the best epoch within a run.
2. The **referee** picks the best run, by a rule written down before any results:
   *lowest referee EER wins; within about 0.5 points, the lower HTER decides.*
3. The **final exams** are used **once**, on the chosen model only.

Why: if a test set is used to make choices, the model gets quietly tuned to it, and
the reported score becomes better than the truth.

## 7. What we did, step by step

1. **Baseline.** Frozen XLS-R features + logistic regression. Near-perfect on lab
   audio (1.93% EER), 28.90% EER on In-the-Wild. This showed the lab-vs-real gap.
2. **Augmentation for the baseline.** Training on noisy, phone-quality and MP3
   copies: lab EER 1.93% → 1.10%, In-the-Wild 28.90% → 26.51%. Small gain.
3. **The published models.** The authors' LA model: 11.21% EER on In-the-Wild.
   Their DF model: 8.23%. Much better than our baseline.
4. **Fixing the measurement.** Two bugs found and fixed (section 10).
5. **The calibration finding.** With the threshold frozen on clean dev, the DF
   model's In-the-Wild HTER was 25.10%: it called about half of real speakers fake.
   Freezing the threshold on **messy dev** instead brought it to **11.71%**.
6. **Training our own models: four runs** on the university GPU cluster (section 8).
7. **Choosing the winner** on the referee by the rule above: Run 3.
8. **Final exams**, once, on Run 3.
9. **The demo** (section 11).

## 8. Our training runs

| Run | Training data | What changed | Why | Training |
|---|---|---|---|---|
| Run 1 | 2019 | Noise / phone / MP3 / echo copies (50% of clips) | Real calls are messy | Early stopping |
| Run 2 | 2019 | + RawBoost (Tak et al.) + random 4-second windows | More kinds of distortion | ~5.5 min per epoch |
| **Run 3** | **2019 + ASVspoof 5 (8× more)** | + 182,357 clips with new speakers and voice generators | More varied data | ~42 min per epoch; best epoch 12, stopped at 19 |
| Run 4 | 2019 | The authors' exact recipe, read from their code: RawBoost on every clip, no other augmentation, 100 epochs, no early stopping, batch 14 | Test whether their training method explains why their model is better | ~7–8 min per epoch, ~14 h; preempted once and resumed |

Run 4 saved two checkpoints: **4a**, the best dev EER (epoch 78), and **4b**, the
lowest dev loss (epoch 91), to test whether dev loss picks a better checkpoint than
dev EER.

### Results on the referee (ASVspoof 2021 DF)

| Model | EER | HTER, clean-dev threshold | HTER, messy-dev threshold |
|---|---|---|---|
| Run 1 | 10.91% | 9.94% | – |
| Run 2 | 9.54% | 11.65% | – |
| **Run 3 (chosen)** | **5.98%** | 8.23% | **7.55%** |
| Run 4a | 11.22% | 10.97% | 11.29% |
| Run 4b | 11.47% | 11.37% | 11.92% |
| Published DF model (comparison) | 3.07% | 9.74% | 4.06% |

Run 3 wins by about 5 points, far outside the tie zone.

## 9. Final exams (used once, on Run 3)

### In-the-Wild

| Model | EER | HTER | False alarms | Misses |
|---|---|---|---|---|
| Baseline (logistic regression) | 28.90% | 31.45% | | |
| Baseline + augmentation | 26.51% | 32.63% | | |
| Published LA model | 11.21% | 15.27% | 25.66% | 4.87% |
| Published DF model, clean-dev threshold | 8.23% | 25.10% | | |
| **Published DF model, messy-dev threshold** | **8.23%** | **11.71%** | 20.89% | 2.53% |
| Our Run 1 | 22.29% | 23.32% | 31.93% | 14.71% |
| Our Run 3, clean-dev threshold | 14.51% | 22.87% | 4.30% | 41.44% |
| **Our Run 3, messy-dev threshold** | **14.51%** | **20.87%** | 5.06% | 36.68% |

### ML-ITW (social media, 14 languages)

Run 3: **EER 37.15%**, HTER 45.78% (clean-dev threshold) / 44.95% (messy-dev
threshold; false alarms 1.34%, misses 88.56%).

| Language | EER | | Language | EER |
|---|---|---|---|---|
| English | 36.86% | | Portuguese | 36.11% |
| Chinese | 35.10% | | Russian | 40.82% |
| Japanese | 37.92% | | Spanish | 42.23% |
| Korean | 25.44% | | French | 42.59% |
| German | 47.74% | | Hindi | 46.61% |
| Turkish | 51.05% | | | |

Hebrew (16.03%), Ukrainian (22.72%) and Hungarian (33.39%) have only 13, 17 and 3
fakes: too few to mean anything.

## 10. Bugs that would have changed the conclusions

1. **EER computed with only 101 thresholds.** SSL-AASIST's scores sit extremely
   close to 0 and 1, so trying thresholds 0.00, 0.01, …, 1.00 missed the right one:
   it reported 24.51% instead of 8.23%. Fix: use every score as a candidate
   threshold.
2. **44% of a test set silently unreadable.** The standard audio library
   (libsndfile) failed on 11,157 ASVspoof 5 files. Fix: fall back to ffmpeg, and
   check that both decoders give identical samples on files both can read.

## 11. The demo

A small web app (`app.py`, Gradio), running locally:

- Record with the microphone or upload a file (WAV, MP3, M4A, WhatsApp OGG/Opus, …).
- The recording is checked **4 seconds at a time with 50% overlap**, so a fake
  sentence can't hide between two pieces.
- A **verdict card**: *Likely AI-generated* (red), *Part of this clip may be
  AI-generated* (amber, with the time range), *Uncertain* (amber), or *No strong
  signs of AI* (green).
- A **timeline** with one bar per piece, showing which seconds sound generated.
- A **model switch**: the published DF model (default, the more accurate one) or
  our Run 3. Both use our messy-dev calibration, our 4-second checks and our timeline.
- Honest limits on the page: works best on clear English speech; often misses fakes
  from social media, from the newest generators, or in other languages; a risk
  signal, not proof. Nothing is saved.

Verdict bands are set from messy dev, so that at most 1% of dev clips land in the
wrong confident band. Both models flag the demo's example clips correctly: a real
voice, an AI voice, and a real call with a cloned middle (6–16 s).

## 12. What's ours and what's theirs

| Theirs | Ours |
|---|---|
| The SSL-AASIST and AASIST designs; Meta's pretrained XLS-R | Four trained models (Runs 1–4); Run 3 is our chosen model |
| The authors' released weights | The port from fairseq to `transformers`, checked against their numbers |
| | The evaluation design: referee, a rule fixed in advance, final exams used once |
| | The messy-dev calibration finding (published model, In-the-Wild: 25.10% → 11.71% HTER) |
| | The experiments, including rerunning the authors' recipe (Run 4) |
| | Two bugs found and fixed |
| | The demo: windowed checks, timeline, data-driven verdict bands, partial-fake detection |

## 13. Findings

1. **Detectors degrade fast outside the lab.** Run 3: dev 0.08% → referee 5.98% →
   In-the-Wild 14.51% → social media 37.15% EER.
2. **More varied data helped most.** ASVspoof 5 cut the referee EER from 9.54% to
   5.98%. Augmentation alone gave much less (10.91% → 9.54%).
3. **The published recipe didn't reproduce the published number.** Run 4 followed
   the authors' code and got 11.2%, against 3.07% for their released model, and
   worse than our own recipe on the same data (Run 2, 9.54%). Early stopping wasn't
   the gap; their random seed or how they chose the released checkpoint may be.
4. **The threshold matters as much as the model.** Freezing it on messy dev more than
   halved the published model's real-world error. It helped Run 3 a little (In-the-Wild
   22.87% → 20.87%; referee 8.23% → 7.55%) and Run 4 not at all (10.97% → 11.29%),
   so it must be checked per model.
5. **A saturated dev set can't rank models.** Dev EER sat at 0.04–0.08% for every
   run; picking by dev loss instead (Run 4b) didn't help.
6. **Some fakes are confidently wrong.** The best threshold in hindsight on both final
   exams is 0.0000: many missed fakes score almost exactly 0. No threshold fixes that.
7. **The published model is better than ours on every test.** We say so plainly.

## 14. Limits

- Each training recipe was run once; a different random seed could move a result by
  a point or more.
- One GPU and a shared student queue limited how many runs were possible.
- Our model misses many real-world fakes, especially from social media.
- The published model on ML-ITW was not measured, so we can't say whether every
  detector fails there or only ours.
- Not new research: this reproduces and extends published work, with the emphasis on
  honest real-world evaluation.

## 15. What could come next

- Training data that looks like social media: re-compressed, with music, from new
  generators, in more languages (licences permitting).
- Several seeds per recipe, to separate real improvements from luck.
- A fresh, untouched real-world test set for any new model.

## 16. Credits

- SSL-AASIST: Tak et al., Odyssey 2022; code from
  [TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing) (MIT).
- RawBoost: Tak et al., ICASSP 2022. AASIST: Jung et al., ICASSP 2022.
  XLS-R: Babu et al., 2021 (Meta AI).
- Datasets: ASVspoof 2019 LA (ODC-By), ASVspoof 5 (CC BY 4.0), ASVspoof 2021 DF,
  In-the-Wild (Müller et al., 2022; CC BY-NC 4.0), ML-ITW (Xue et al., 2026;
  evaluation only).
