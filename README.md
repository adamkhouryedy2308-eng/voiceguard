# VoiceGuard: AI voice deepfake detector

VoiceGuard tells whether a speech clip is a **real person** or **AI-generated**
(text-to-speech or a voice clone), and shows *which seconds* of a recording sound
generated.

![The VoiceGuard demo flagging a cloned sentence (6–16 s) inside an otherwise real call](docs/demo.jpg)

**In short:** we fine-tuned SSL-AASIST (XLS-R + AASIST) on a GPU cluster, picked the
best of four training runs with a rule fixed in advance, and tested it once on
real-world audio. It reaches 5.98% EER on held-out lab audio, 14.51% on real
internet deepfakes and 37.15% on social-media clips. The published model is
better. The main results are an honest measurement of how fast detectors degrade
outside the lab, a threshold fix that more than halves the published model's
real-world error, and a demo that shows which part of a call sounds cloned.

**Full write-up:** [docs/REPORT.md](docs/REPORT.md): the problem, every step,
every run and result, the demo, and what's ours vs theirs.

**Contents:** [Why](#why-this-project) ·
[What we found](#what-we-found) ·
[Ours vs theirs](#whats-ours-and-whats-theirs) ·
[How models were chosen](#how-models-were-chosen-and-why-the-final-numbers-are-honest) ·
[Results](#results) · [Demo](#the-demo) · [How it works](#how-it-works) ·
[Running it](#running-it) · [Credits](#datasets-and-credits) · [Limits](#limits)

## Why this project

Voice-clone scams ("Mum, I'm in trouble, send money") are now cheap to make. Many
deepfake detectors report near-perfect scores, but those scores come from lab
benchmarks recorded in the same studios as their training data. Real scam audio
comes from phones, messaging apps and social media.

So this project has two goals:

1. **Measure honestly** how well a state-of-the-art detector works once the audio
   leaves the lab, with an evaluation that can't be quietly tuned to look good.
2. **Try to close the gap** by training our own models, and **make the result
   usable**: a web demo anyone can record a voice into.

## What we found

- **Detectors fall apart away from their training data.** Our best model, step by
  step further from the training studios:

  | Test audio | Error (EER) |
  |---|---|
  | Practice set, same studios as training | 0.08% |
  | New lab audio (ASVspoof 2021 DF) | 5.98% |
  | Real deepfakes from the internet (In-the-Wild) | 14.51% |
  | Social-media clips in 14 languages (ML-ITW) | 37.15% |

- **More varied data helped most.** Adding 182,000 clips from ASVspoof 5 cut our
  referee error from 9.54% to 5.98%. Noise, phone and MP3 augmentation and RawBoost
  together gave much less (10.91% → 9.54%).
- **The published recipe didn't reproduce the published number.** We read the
  authors' training code and reran their exact recipe (100 epochs, no early
  stopping): 11.2% on our referee, against 3.07% for their released model, and
  worse than our own recipe on the same data (9.54%).
- **Where you put the decision line matters as much as the model.** Choosing the
  threshold on deliberately degraded ("messy") copies of the dev set cut the
  authors' model's real-world error from 25.10% to 11.71% HTER on In-the-Wild, and
  from 9.74% to 4.06% on the referee.
- **The published model is still better than ours** on every test we ran. We say
  so plainly.
- **Measure carefully.** Two bugs would have changed the conclusions: an EER
  function that tried only 101 thresholds (24.51% reported instead of 8.23%), and an
  audio library that silently failed on 44% of a test set (fixed with an ffmpeg
  fallback, checked sample-for-sample).

## What's ours and what's theirs

The model design comes from published work, and so do the pretrained parts.
Almost nobody trains a speech model from scratch, so this project builds on them:

| Theirs | Ours |
|---|---|
| The SSL-AASIST design (Tak et al., 2022), AASIST (Jung et al., 2022) and the pretrained XLS-R speech model (Meta) | **Our own trained models**: Runs 1–4, trained on a GPU cluster. Run 3 is our chosen model. |
| The authors' released weights (their DF model) | **The port** of their code from fairseq to Hugging Face `transformers`, checked to reproduce their numbers |
| | **The evaluation**: a referee set, a selection rule written down in advance, final exams used once, and two bugs found that would have changed the results |
| | **The calibration finding**: the published model, with the threshold its makers would use, calls about half of real speakers fake on real-world audio (HTER 25.10%). Setting the threshold on messy dev copies brings that to 11.71%. |
| | **The experiments**, including rerunning the authors' own recipe (Run 4), which didn't reproduce their result |
| | **Everything that makes it usable**: checking long recordings in overlapping pieces, the per-second timeline, verdict bands set from data, finding a cloned sentence inside a real call, and the web demo |

The published model is better than ours on every test. The demo lets you switch
between the two, so you can see that for yourself.

## How models were chosen (and why the final numbers are honest)

Each dataset has exactly one job, and nothing we test on is ever trained on:

1. **Train** (ASVspoof 2019 train; Run 3 adds ASVspoof 5 train): the model learns.
2. **Dev** (ASVspoof 2019 dev): picks the best epoch and freezes the threshold.
   **Messy dev** (the same clips with noise, phone and MP3 effects) sets the
   threshold used for real-world audio.
3. **Referee** (ASVspoof 2021 DF, a fixed 25,535-clip sample): picks the best *run*,
   by a rule written down before any results: lowest EER wins; within about 0.5
   points, the lower HTER decides.
4. **Final exams**, used once, on the chosen model only: In-the-Wild and ML-ITW.

Using a final exam to choose between models would quietly tune to it, and the
reported score would be better than the truth.

## Results

Lower is better.

- **EER** (equal error rate): the error when the threshold is placed perfectly,
  chosen *in hindsight*. It measures how well a model separates real from fake.
- **HTER** (half total error rate): the honest, real-life number. The threshold is
  frozen *before* seeing the test set, then HTER = (false alarms + misses) / 2.
  A false alarm is a real person called fake; a miss is a fake called real.

### Our training runs, judged on the referee (ASVspoof 2021 DF)

All runs fine-tune SSL-AASIST (XLS-R + AASIST) on one GPU.

| Run | What changed | EER | HTER (dev line) | HTER (messy-dev line) |
|---|---|---|---|---|
| Run 1 | 2019 train + noise / phone / MP3 / echo | 10.91% | 9.94% | – |
| Run 2 | + RawBoost + random 4-s windows | 9.54% | 11.65% | – |
| **Run 3 (chosen)** | **+ ASVspoof 5 training data (8× more)** | **5.98%** | 8.23% | **7.55%** |
| Run 4a | Authors' recipe: 2019 only, RawBoost on every clip, 100 epochs; best dev EER | 11.22% | 10.97% | 11.29% |
| Run 4b | Same run; lowest dev loss | 11.47% | 11.37% | 11.92% |
| Authors' DF model (for comparison) | Tak et al., 2022 | 3.07% | 9.74% | 4.06% |

### Final exams (used once)

| Model | In-the-Wild EER / HTER | ML-ITW EER / HTER |
|---|---|---|
| Baseline: frozen XLS-R + logistic regression | 28.90% / 31.45% | – |
| Baseline + noise / phone / MP3 augmentation | 26.51% / 32.63% | – |
| SSL-AASIST, authors' LA model | 11.21% / 15.27% | – |
| SSL-AASIST, authors' DF model, messy-dev line | **8.23% / 11.71%** | not measured |
| Ours, Run 1 | 22.29% / 23.32% | – |
| **Ours, Run 3 (chosen), messy-dev line** | 14.51% / 20.87% | 37.15% / 44.95% |

On In-the-Wild, Run 3 raises few false alarms (5.06%) but misses 36.68% of fakes.
On ML-ITW it misses most fakes in every language, English included (EER 36.86%),
so the problem isn't mainly language: social-media clips are re-compressed, have
music and noise, and come from newer voice generators than our training data. Many
missed fakes score almost exactly 0, so no threshold can fix them; only a better
model can.

## The demo

`app.py` is a small web app (Gradio): record or upload a clip and get a verdict
plus a timeline. The clip is checked 4 seconds at a time with 50% overlap, so a
cloned sentence inside a real call shows up as a red stretch. The three verdict
bands ("likely AI", "uncertain", "no strong signs") are set from messy dev so that
at most 1% of dev clips land in the wrong confident band. Nothing is saved.

By default the demo uses the **published model** (Tak et al., 2022), the more
accurate one, with our calibration. A switch lets you compare it with **our model
(Run 3)** on the same clip. Both use our calibration, our 4-second checks
and our timeline. The published model appears only where its weights are available
locally; they aren't part of this repository.

It works best on clear English speech and often misses fakes taken from social
media, made with the newest voice generators, or in other languages. It is a risk
signal, not proof.

```bash
uv run --group demo python app.py     # then open http://localhost:7860
```

Each model comes from a calibration file, `calibration_run3.json` and
`calibration_df.json`, written by `scripts/calibrate_demo.py` from that model's
messy-dev scores. A missing file is skipped.

**Our model's weights** (Run 3, CC BY 4.0) are on Hugging Face:
[AdamKhoury3/voiceguard-run3](https://huggingface.co/AdamKhoury3/voiceguard-run3).
Point `checkpoint` in `calibration_run3.json` at
`hf://AdamKhoury3/voiceguard-run3/best.pt` and the demo downloads them on start-up.
The published model's weights have no licence to redistribute, so they aren't
hosted. `scripts/build_space.py` can also package the demo as a Hugging Face Space
(Gradio Spaces need a paid plan, so there is no live copy).

## How it works

- **Front end:** Meta's XLS-R (wav2vec 2.0, 300M parameters, pretrained on 436k
  hours of speech in 128 languages) turns raw 16 kHz audio into features.
- **Back end:** AASIST, a graph-attention network that looks at patterns across
  time and frequency, outputs *real* vs *fake*.
- **Training:** all 300M XLS-R weights are fine-tuned with a very small learning
  rate (1e-6) so pretraining isn't wrecked; weighted loss for the 9:1 fake/real
  imbalance; early stopping on dev EER (Run 4: none, 100 epochs). A full checkpoint
  is saved every epoch, so a job stopped by the cluster resumes where it left off.
- **Augmentation:** background noise, phone-line band-pass, MP3 compression and
  room echo ([augment.py](src/voiceguard/augment.py)), plus RawBoost
  ([rawboost.py](src/voiceguard/rawboost.py)): random microphone colouring, clicks
  and coloured background noise.

## Repository layout

```
src/voiceguard/   audio loading, augmentation, RawBoost, SSL-AASIST model, dataset readers,
                  metrics, whole-recording checks for the demo (detect.py)
scripts/          feature extraction, training, scoring, evaluation, demo calibration
cluster/          SLURM job and dataset download scripts for the GPU cluster
tests/            unit tests (metrics, dataset readers, RawBoost, demo checks)
notebooks/        first look at waveforms and spectrograms
docs/             the demo screenshot
app.py            the web demo
calibration_*.json  one per demo model: which checkpoint to load and its verdict bands
```

## Running it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run pytest
```

No datasets or model weights are included (Run 3's weights are on
[Hugging Face](https://huggingface.co/AdamKhoury3/voiceguard-run3)). Download the datasets yourself (see
below) into `data/`, e.g. `data/asvspoof2019/LA/...` and
`data/in_the_wild/release_in_the_wild/...`. The authors' SSL-AASIST checkpoints
come from [their repository](https://github.com/TakHemlata/SSL_Anti-spoofing)
and go in `models/ssl_aasist/`.

```bash
# Baseline: frozen XLS-R features + logistic regression (runs on a laptop)
uv run python scripts/extract_features.py train      # also dev, eval, in_the_wild
uv run python scripts/train_classifier.py
uv run python scripts/evaluate.py in_the_wild --model logreg

# Score a model, then grade it with the threshold frozen on dev (or on messy dev)
uv run python scripts/score_ssl_aasist.py dev --checkpoint models/run3/best.pt
uv run python scripts/score_ssl_aasist.py dev --augment --checkpoint models/run3/best.pt
uv run python scripts/score_ssl_aasist.py df21 --checkpoint models/run3/best.pt
uv run python scripts/evaluate.py df21 --model ssl_aasist_run3 --calibrate-on dev_aug

# Train on one GPU (SLURM): Run 3, and Run 4 (the authors' recipe)
sbatch cluster/train.sh --out models/run3 --rawboost-prob 0.5 --random-windows --extra-train asvspoof5
sbatch cluster/train.sh --out models/run4 --messy-prob 0 --rawboost-prob 1 --rawboost-recipe df --epochs 100 --patience 0 --batch-size 14
```

## Datasets and credits

| Used for | Dataset | Licence |
|---|---|---|
| Training, dev | [ASVspoof 2019 LA](https://doi.org/10.7488/ds/2555) | ODC-By |
| Training (Run 3) | [ASVspoof 5](https://zenodo.org/records/14498691) | CC BY 4.0 |
| Referee | [ASVspoof 2021 DF](https://zenodo.org/record/4835108) | see dataset page |
| Final exam | [In-the-Wild](https://deepfake-total.com/in_the_wild) (Müller et al., 2022) | CC BY-NC 4.0 |
| Final exam | ML-ITW (Xue et al., 2026, [arXiv:2603.05852](https://arxiv.org/abs/2603.05852)) | no licence stated; evaluation only |

- Model: SSL-AASIST, Tak et al., "Automatic speaker verification spoofing and
  deepfake detection using wav2vec 2.0 and data augmentation", Odyssey 2022.
  Code ported from [TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing)
  (MIT) from fairseq to Hugging Face `transformers`.
- RawBoost: Tak et al., ICASSP 2022 (MIT, same repository).
- AASIST: Jung et al., ICASSP 2022. XLS-R: Babu et al., 2021 (Meta AI).

## Limits

- A detector is a risk signal, not proof: it makes mistakes, and new voice
  generators appear faster than test sets.
- Our model misses many real-world fakes, especially from social media and in
  languages other than English (see the final exams above).
- Each training recipe was run once; a different random seed could move a result
  by a point or more.
- Not new research: this reproduces and extends published work, with an emphasis
  on honest real-world evaluation.

## Licence

Code: MIT, see [LICENSE](LICENSE) (includes the MIT notice for the ported
SSL-AASIST and RawBoost code). Datasets and model weights are not part of this
repository and keep their own licences.
