"""
The tables, figures and numbers of the benchmark, for every device measured (one file per device in results/):
- figures/throughput-batch.png: the throughput of the base model against the batch;
- figures/memory-batch.png: the memory of the base model against the batch;
- figures/mfu-size.png: the MFU of the models at a width of 32 × depth against their number of parameters, at 128 games;
- the table of every measurement, then the numbers that post 1 quotes, printed and written to figures/numbers.txt.

The FLOPs and the numbers of games count the real tokens of the training games (results.real_tokens_per_game), which
loads the first 1M training games: about a minute.

Run with `uv run experiments/01-benchmark/analysis.py`, after run.py on one or more machines.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from smolchess.data import LENGTH
from smolchess.results import games_for_budget, load_results, real_tokens_per_game

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)
BASE_STEPS = 4_096    # the base configuration: 262,144 games in steps of 64 games
L4_PRICE = 0.80       # dollars per hour of an L4 on Hugging Face Jobs
FINAL_BUDGET = 1e17   # the FLOPs of the final run of post 8, with a model of 352 x 11

devices = load_results(Path(__file__).parent / "results")
lines = []
for device in devices:
    lines.append(f"\n{device['device']}: peak {device['peak_flops'] / 1e12:.1f} TFLOP/s for the MFU "
                 f"(measured on a matrix multiplication: {device['measured_peak_flops'] / 1e12:.1f})")
    lines.append("size       parameters  batch   ms/step     tokens/s   memory     MFU")
    for row in device["batch_sweep"] + device["size_sweep"]:
        size = f"{row['width']} x {row['layers']}"
        if row["out_of_memory"]:
            lines.append(f"{size:9} {row['parameters']:11,} {row['batch_size']:6}   out of memory")
            continue
        memory = f"{row['memory'] / 1e9:5.2f} GB" if row["memory"] else "       -"
        lines.append(f"{size:9} {row['parameters']:11,} {row['batch_size']:6} {row['seconds_per_step'] * 1000:9.1f} "
                     f"{row['tokens_per_second']:12,.0f} {memory} {row['mfu']:7.1%}")
    for row in device["copies_sweep"]:
        lines.append(f"{row['copies']} copies of {row['width']} x {row['layers']} at {row['batch_size']} games: "
                     f"{row['tokens_per_second']:,.0f} tokens/s in total")


# The numbers of post 1. In each device, the measurements that fit in memory, by (width, layers, batch size).
measured = {device["device"]: {(row["width"], row["layers"], row["batch_size"]): row
                               for row in device["batch_sweep"] + device["size_sweep"] if not row["out_of_memory"]}
            for device in devices}
mac_step = measured["mps"][(128, 4, 64)]["seconds_per_step"]
tokens_per_game = real_tokens_per_game()
lines.append(f"\nThe numbers of post 1, with {tokens_per_game:.1f} real tokens per training game")

lines.append("\nThe base model at 64 games:")
for name, rows in measured.items():
    step = rows[(128, 4, 64)]["seconds_per_step"]
    lines.append(f"  {name}: {64 / step:,.0f} games/s, {mac_step / step:.1f} times the Mac, {BASE_STEPS * step:.0f} s "
                 f"for the {BASE_STEPS:,} steps of the base configuration, memory "
                 f"{rows[(128, 4, 64)]['memory'] / 64 / 1e6:.1f} MB per game")

lines.append("\nMFU at 128 games:")
for device in devices:
    fit = [row for row in device["size_sweep"] if not row["out_of_memory"]]
    best = max(fit, key=lambda row: row["mfu"])
    lines.append(f"  {device['device']}: {measured[device['device']][(128, 4, 128)]['mfu']:.0%} for the base model, "
                 f"up to {best['mfu']:.0%} ({best['width']} x {best['layers']}); the largest model that fits is "
                 f"{fit[-1]['width']} x {fit[-1]['layers']}, {fit[-1]['memory'] / 1e9:.1f} GB")

lines.append(f"\nPer 1M games, at 128 games per step (an L4 costs ${L4_PRICE:.2f} per hour):")
for width, layers in [(128, 4), (352, 11), (576, 18)]:
    row = next(row for row in devices[0]["size_sweep"] if (row["width"], row["layers"]) == (width, layers))
    flops = 6 * row["parameters"] * tokens_per_game * 1e6
    hardware = row["flops_per_token"] * LENGTH / (6 * row["parameters"] * tokens_per_game)
    lines.append(f"  {width} x {layers}: {row['parameters'] / 1e6:.2f}M parameters, 6ND = {flops:.2e} FLOPs, and the "
                 f"hardware computes {hardware:.2f} times 6ND")
    for name, rows in measured.items():
        if (width, layers, 128) not in rows:
            lines.append(f"    {name}: out of memory")
            continue
        hours = 1e6 / 128 * rows[(width, layers, 128)]["seconds_per_step"] / 3600
        price = f", ${hours * L4_PRICE:.2f}" if name == "NVIDIA L4" else ""
        lines.append(f"    {name}: {hours * 60:.1f} min{price}")

games = games_for_budget(FINAL_BUDGET, 352, 11)
lines.append(f"\nThe final run, {FINAL_BUDGET:.0e} FLOPs with 352 x 11: {games / 1e6:.2f}M games")
for name, rows in measured.items():
    hours = games / 128 * rows[(352, 11, 128)]["seconds_per_step"] / 3600
    price = f", ${hours * L4_PRICE:.2f}" if name == "NVIDIA L4" else ""
    lines.append(f"  {name}: {hours:.1f} h{price}")

print("\n".join(lines))
(FIGURES / "numbers.txt").write_text("\n".join(lines) + "\n")


def plot(sweep, x, y, xlabel, ylabel, name, scale=1, yscale="linear"):
    """One line per device: y against x, for the runs of a sweep that fit in memory."""
    figure, ax = plt.subplots(figsize=(6, 4))
    for device in devices:
        rows = [row for row in device[sweep] if not row["out_of_memory"] and row[y] is not None]
        ax.plot([row[x] for row in rows], [row[y] * scale for row in rows], "o-", label=device["device"])
    ax.set(xscale="log", yscale=yscale, xlabel=xlabel, ylabel=ylabel)
    ax.legend()
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=150)


plot("batch_sweep", "batch_size", "tokens_per_second", "batch (games)", "tokens per second", "throughput-batch.png",
     yscale="log")
plot("batch_sweep", "batch_size", "memory", "batch (games)", "memory (GB)", "memory-batch.png", scale=1e-9)
plot("size_sweep", "parameters", "mfu", "parameters", "MFU (%)", "mfu-size.png", scale=100)
