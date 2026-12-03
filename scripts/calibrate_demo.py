"""Set the demo's verdict bands for one model, from its messy-dev scores only.

Needs data/features/dev_aug_scores_{model}.npz (score_ssl_aasist.py dev --augment).
Writes a calibration file (e.g. calibration_run3.json), which app.py reads.

Usage:
    uv run python scripts/calibrate_demo.py ssl_aasist_df --checkpoint Best_LA_model_for_DF --label "Published model (Tak et al., 2022)" --out calibration_df.json
    uv run python scripts/calibrate_demo.py ssl_aasist_run3 --checkpoint models/run3/best.pt --label "Our model (Run 3)" --out calibration_run3.json
"""

import argparse

import numpy as np

from voiceguard.detect import Calibration
from voiceguard.metrics import compute_eer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="score name, e.g. ssl_aasist_df or ssl_aasist_run3")
    parser.add_argument("--checkpoint", required=True, help="what app.py should load")
    parser.add_argument("--label", default=None, help="model name shown on the page")
    parser.add_argument("--out", required=True, help="e.g. calibration_run3.json")
    args = parser.parse_args()

    dev = np.load(f"data/features/dev_aug_scores_{args.model}.npz")
    _, line = compute_eer(dev["scores"], dev["labels"])
    cal = Calibration.from_dev(dev["scores"], dev["labels"], line)
    cal.save(args.out, checkpoint=args.checkpoint, label=args.label or args.model,
             computed_from=f"dev_aug_scores_{args.model}.npz")
    print(f"line {cal.line:.2f}, likely real below {cal.low:.2f}, likely fake above {cal.high:.2f} "
          f"(evidence = log-odds of fake) -> {args.out}")


if __name__ == "__main__":
    main()
