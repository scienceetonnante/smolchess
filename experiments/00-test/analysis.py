"""
The test of each device: the final losses of the full run and of the run resumed from its checkpoint, which should be
the same (printed, and written to figures/test.txt), and figures/test.png, the training loss of both runs.

Run with `uv run experiments/00-test/analysis.py`, after run.py on one or more machines.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from smolchess.results import load_results

FIGURES = Path(__file__).parent / "figures"

results = {result["name"]: result for result in load_results(Path(__file__).parent / "results")}
devices = sorted({name.removesuffix("-full").removesuffix("-resumed") for name in results})

lines = []
figure, axes = plt.subplots(1, len(devices), figsize=(5 * len(devices), 4), squeeze=False)
for device, ax in zip(devices, axes[0]):
    full, resumed = results[f"{device}-full"], results[f"{device}-resumed"]
    lines.append(f"{device}: validation loss {full['validation_loss']:.4f} (full), {resumed['validation_loss']:.4f} "
                 f"(resumed), difference {resumed['validation_loss'] - full['validation_loss']:+.5f}")
    ax.plot(full["steps"]["step"], full["steps"]["train_loss"], label="full")
    ax.plot(resumed["steps"]["step"], resumed["steps"]["train_loss"], "--", label="resumed at 20,480 games")
    ax.set(title=device, xlabel="step", ylabel="training loss")
    ax.legend()

print("\n".join(lines))
FIGURES.mkdir(exist_ok=True)
(FIGURES / "test.txt").write_text("\n".join(lines) + "\n")
figure.tight_layout()
figure.savefig(FIGURES / "test.png", dpi=150)
