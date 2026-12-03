"""Assemble the files for the Hugging Face Space (the public demo) and the model card.

Nothing is uploaded: this only writes two folders, which you then upload yourself.

    uv run python scripts/build_space.py --hf-user YOUR_HF_USERNAME

  hf_space/   app.py, the voiceguard package, Run 3's calibration (its weights are
              downloaded from the model repo when the Space starts), requirements.txt
              and a README with the Space settings
  hf_model/   README.md: the model card for the repo that holds Run 3's weights

Only our own model (Run 3) goes online. The published model's weights have no
licence, so they are left out.
"""

import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

PACKAGES = ["torch", "transformers", "huggingface_hub", "librosa", "soundfile", "av", "numpy"]


def space_readme(user):
    return f"""---
title: VoiceGuard
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {version("gradio")}
python_version: "3.12"
app_file: app.py
license: mit
models:
  - {user}/voiceguard-run3
short_description: Is this voice a real person or AI? Shows which seconds.
---

# VoiceGuard

Record or upload a voice clip and see whether it sounds like a real person or
AI-generated speech, with a timeline of which seconds sound generated.

The model is SSL-AASIST that we fine-tuned ourselves (Run 3). It works best on clear
English speech and often misses fakes from social media, from the newest voice
generators, or in other languages. A risk signal, not proof. Nothing is saved.

Code, results and the full report: https://github.com/adamkhouryedy2308-eng/voiceguard
"""


def model_card():
    return """---
license: cc-by-4.0
tags:
  - audio
  - anti-spoofing
  - deepfake-detection
  - speech
datasets:
  - ASVspoof 2019 LA
  - ASVspoof 5
---

# VoiceGuard Run 3: SSL-AASIST fine-tuned for deepfake speech detection

Tells real speech from AI-generated speech (text-to-speech and voice cloning).
Input: 16 kHz mono audio, about 4 seconds (64,600 samples). Output: two logits,
index 0 = fake (spoof), index 1 = real (bona fide).

**Code and full report:** https://github.com/adamkhouryedy2308-eng/voiceguard
(load it with `voiceguard.ssl_aasist.load_checkpoint`).

## Training

- Architecture: SSL-AASIST (Tak et al., Odyssey 2022): Meta's XLS-R 300M + AASIST.
- Data: ASVspoof 2019 LA train (25,380 clips) + ASVspoof 5 train (182,357 clips).
- Fine-tuned end to end, learning rate 1e-6, weighted loss, early stopping on dev EER
  (best epoch 12). Augmentation: noise / phone / MP3 / echo copies, RawBoost, random
  4-second windows.
- Chosen as the best of four runs on a held-out referee set (ASVspoof 2021 DF), by a
  rule fixed before the results.

## Results (each test set used once)

| Test | EER | HTER (threshold frozen on messy dev) |
|---|---|---|
| ASVspoof 2021 DF sample (referee) | 5.98% | 7.55% |
| In-the-Wild (real internet deepfakes) | 14.51% | 20.87% |
| ML-ITW (social media, 14 languages) | 37.15% | 44.95% |

The published SSL-AASIST DF model is more accurate (In-the-Wild EER 8.23%).

## Limits

Works best on clear English speech. Often misses fakes from social media, from the
newest voice generators, or in other languages. A risk signal, not proof: never
decide something important on this alone.

## Credits and licence

Weights released under CC BY 4.0, with credit to: ASVspoof 2019 (ODC-By) and
ASVspoof 5 (CC BY 4.0) for the training data; XLS-R (Meta AI, Apache-2.0);
SSL-AASIST and RawBoost (Tak et al., MIT); AASIST (Jung et al.).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-user", required=True, help="your Hugging Face username")
    args = parser.parse_args()

    space, card = Path("hf_space"), Path("hf_model")
    shutil.rmtree(space, ignore_errors=True)
    shutil.rmtree(card, ignore_errors=True)
    (space / "voiceguard").mkdir(parents=True)
    card.mkdir()

    shutil.copy("app.py", space / "app.py")
    for module in Path("src/voiceguard").glob("*.py"):
        shutil.copy(module, space / "voiceguard" / module.name)

    calibration = json.loads(Path("calibration_run3.json").read_text())
    calibration["checkpoint"] = f"hf://{args.hf_user}/voiceguard-run3/best.pt"
    (space / "calibration_run3.json").write_text(json.dumps(calibration, indent=2) + "\n")

    # CPU-only PyTorch: the free Space has no GPU, and the CUDA build is several GB bigger
    requirements = ["--extra-index-url https://download.pytorch.org/whl/cpu"]
    requirements += [f"{name}=={version(name)}" for name in PACKAGES]
    (space / "requirements.txt").write_text("\n".join(requirements) + "\n")
    (space / "README.md").write_text(space_readme(args.hf_user))
    (card / "README.md").write_text(model_card())

    print(f"wrote {space}/ and {card}/ for {args.hf_user}")


if __name__ == "__main__":
    main()
