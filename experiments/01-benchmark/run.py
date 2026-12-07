"""
The benchmark of a training step (time, throughput, memory and MFU) on the machine where it runs. Post 1 quotes its
speeds and the cost of a run, and post 4 its throughput against the batch.

- The base model (width 128, depth 4) with batches of 1 to 1024 games.
- The models at a width of 32 × depth, from 96 × 3 (0.33M parameters) to 576 × 18 (72M), with batches of 128 games.
- One, two and four copies of the base model trained at the same time on the GPU, in separate processes, with batches
  of 128 games: does the total throughput rise?

MFU (model FLOPs utilization, defined in the PaLM paper) is the number of FLOPs a training step needs, divided by the
time it takes and by the peak FLOP/s of the GPU.

Run on the machine to measure, with nothing else running on it: `uv run experiments/01-benchmark/run.py`, about 7
minutes on a Mac. Unlike the other experiments, its results depend on the machine: they are saved in
results/<device>.json, for example results/nvidia-l4.json, which replaces the previous one of the same device. A model
that does not fit in the memory of the device is recorded as out of memory. analysis.py makes the tables and figures.
"""

import os
import time
from pathlib import Path

# On a Mac, the GPU may by default allocate more than the memory of the machine, and then swaps: the largest models
# would take minutes per step. These two ratios limit it to the memory that macOS recommends, so a model too large
# fails at once. They must be set before torch is imported.
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "1.0"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "1.0"

import torch
import torch.nn.functional as F

from smolchess.data import LENGTH, PAD, load_games
from smolchess.model import Model
from smolchess.results import save_result
from smolchess.train import DEVICE, DEVICE_NAME

RESULTS = Path(__file__).parent / "results"
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]  # in games of 256 tokens, for the base model
SIZES = [(32 * layers, layers) for layers in range(3, 19)]     # (width, depth), from 96 × 3 to 576 × 18
COPIES = [1, 2, 4]                                             # base models trained at the same time

# Peak bf16 FLOP/s from the datasheets (dense, without sparsity). Apple publishes none for its GPUs: on a Mac, and on
# any device missing here, the MFU uses the best FLOP/s we measure on a large matrix multiplication instead.
DATASHEET_PEAK = {
    "NVIDIA H100 80GB HBM3": 989e12,
    "NVIDIA A100-SXM4-80GB": 312e12,
    "NVIDIA L4": 121e12,  # the datasheet gives 242, with sparsity
}


def synchronize():
    """Wait for the GPU to finish its work: GPU operations run asynchronously, so we must wait before reading the time."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    if DEVICE == "mps":
        torch.mps.synchronize()


def free_memory():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    if DEVICE == "mps":
        torch.mps.empty_cache()


def memory():
    """
    CUDA: the largest memory used by tensors since the last reset.
    MPS: the memory held by the GPU driver, which keeps the blocks used at the peak for later reuse.
    CPU: not measured.
    """
    if DEVICE == "cuda":
        return torch.cuda.max_memory_allocated()
    if DEVICE == "mps":
        return torch.mps.driver_allocated_memory()
    return None


def measure_peak():
    """
    The best FLOP/s of a large matrix multiplication, in the precision of training (bf16 on a GPU, fp32 on a CPU).
    A product of two n x n matrices takes 2 n³ FLOPs.
    """
    dtype = torch.float32 if DEVICE == "cpu" else torch.bfloat16
    best = 0
    for n in (2048, 4096, 8192):
        a = torch.randn(n, n, device=DEVICE, dtype=dtype)
        b = torch.randn(n, n, device=DEVICE, dtype=dtype)
        a @ b  # the first product is not timed
        synchronize()
        start = time.time()
        for _ in range(10):
            a @ b
        synchronize()
        best = max(best, 10 * 2 * n ** 3 / (time.time() - start))
    return best


def flops_per_token(model):
    """
    Training FLOPs per token, as counted in the PaLM paper: 6 per parameter (2 for the forward pass, 4 for the
    backward pass), plus 12 x layers x width x length for the attention scores.
    """
    width = model.embedding.embedding_dim
    return 6 * model.num_parameters() + 12 * len(model.layers) * width * LENGTH


def training_step(model, optimizer, batch):
    """One step of smolchess.train: forward pass in mixed precision, backward pass, gradient clipping, update."""
    inputs, targets = batch[:, :-1], batch[:, 1:]
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE != "cpu"):
        logits = model(inputs)
    loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=PAD)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    optimizer.zero_grad()


def benchmark(width, layers, batch_size, games, peak):
    """Time the training steps of a model on batches of batch_size games."""
    torch.compiler.reset()  # compile again from scratch for this model and this batch size
    free_memory()
    model = Model(width, layers).to(DEVICE)
    model.compile()
    optimizer = torch.optim.AdamW(model.parameters())
    batch = games[:batch_size].to(DEVICE).long()  # every row has 257 tokens, so the time does not depend on the games
    result = {"width": width, "layers": layers, "batch_size": batch_size, "parameters": model.num_parameters(),
              "flops_per_token": flops_per_token(model)}

    try:
        for _ in range(5):  # the first steps are not timed: they include the compilation
            training_step(model, optimizer, batch)
        synchronize()

        # At least 10 steps and 2 seconds, so that the small batches are timed over many steps
        steps = 0
        start = time.time()
        while steps < 10 or time.time() - start < 2:
            training_step(model, optimizer, batch)
            steps += 1
        synchronize()
    except RuntimeError as error:  # torch.OutOfMemoryError on CUDA, a plain RuntimeError on a Mac
        if "out of memory" not in str(error):
            raise
        print(f"{width:4} x {layers:2} | batch {batch_size:5} games | out of memory")
        return result | {"out_of_memory": True}

    seconds = (time.time() - start) / steps
    tokens_per_second = batch_size * LENGTH / seconds
    result |= {
        "out_of_memory": False,
        "seconds_per_step": seconds,
        "tokens_per_second": tokens_per_second,
        "memory": memory(),
        "mfu": tokens_per_second * result["flops_per_token"] / peak,
    }
    memory_text = f"{result['memory'] / 1e9:5.2f} GB" if result["memory"] else "-"
    print(f"{width:4} x {layers:2} | batch {batch_size:5} games | {seconds * 1000:7.1f} ms per step | "
          f"{tokens_per_second:10,.0f} tokens/s | memory {memory_text} | MFU {result['mfu']:.1%}")
    return result


def train_alongside(width, layers, batch_size, seconds, barrier, queue):
    """
    One of several processes that train the same model at the same time on the GPU. After its compilation, it waits
    for the others, trains for a number of seconds, and puts its number of tokens per second in the queue.
    """
    model = Model(width, layers).to(DEVICE)
    model.compile()
    optimizer = torch.optim.AdamW(model.parameters())
    batch = load_games("validation")[:batch_size].to(DEVICE).long()
    for _ in range(5):
        training_step(model, optimizer, batch)
    synchronize()
    barrier.wait()  # all the processes start timing together
    steps = 0
    start = time.time()
    while time.time() - start < seconds:
        training_step(model, optimizer, batch)
        steps += 1
    synchronize()
    queue.put(steps * batch_size * LENGTH / (time.time() - start))


def benchmark_copies(copies, width=128, layers=4, batch_size=128, seconds=20):
    """The total throughput of several processes training the same model at the same time on the GPU."""
    context = torch.multiprocessing.get_context("spawn")
    barrier, queue = context.Barrier(copies), context.Queue()
    processes = [context.Process(target=train_alongside, args=(width, layers, batch_size, seconds, barrier, queue))
                 for _ in range(copies)]
    for process in processes:
        process.start()
    tokens_per_second = [queue.get() for _ in processes]
    for process in processes:
        process.join()
    print(f"{copies} copies of {width} x {layers} | batch {batch_size} games | "
          f"{sum(tokens_per_second):10,.0f} tokens/s in total")
    return {"copies": copies, "width": width, "layers": layers, "batch_size": batch_size,
            "tokens_per_second": sum(tokens_per_second), "tokens_per_second_per_copy": tokens_per_second}


if __name__ == "__main__":
    measured_peak = measure_peak()
    peak = DATASHEET_PEAK.get(DEVICE_NAME, measured_peak)
    games = load_games("validation")
    real_fraction = (games[:, 1:] != PAD).float().mean().item()
    print(f"{DEVICE_NAME}: peak {peak / 1e12:.1f} TFLOP/s used for the MFU, "
          f"best measured on a matrix multiplication {measured_peak / 1e12:.1f} TFLOP/s")
    print(f"{real_fraction:.1%} of the tokens are real moves, the others are padding")

    batch_sweep = [benchmark(128, 4, batch_size, games, peak) for batch_size in BATCH_SIZES]
    size_sweep = [benchmark(width, layers, 128, games, peak) for width, layers in SIZES]
    torch.compiler.reset()
    free_memory()
    copies_sweep = [benchmark_copies(copies) for copies in COPIES]

    save_result(RESULTS / f"{DEVICE_NAME.lower().replace(' ', '-')}.json", {
        "peak_flops": peak,
        "measured_peak_flops": measured_peak,
        "real_token_fraction": real_fraction,
        "batch_sweep": batch_sweep,
        "size_sweep": size_sweep,
        "copies_sweep": copies_sweep,
    })
