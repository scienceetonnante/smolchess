import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from smolchess.data import PAD, load_games
from smolchess.model import Model

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE  # for example "NVIDIA L4", or "mps" on a Mac


def schedule_factor(step, num_steps, shape = "cosine", warmup_steps = 100):
    """ Cosine or WSD schedule with warmup steps and decay to zero."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps

    if shape == "cosine":
        progress = (step + 1 - warmup_steps) / (num_steps - warmup_steps)  # reaches 1 at the last step
        return (1 + math.cos(math.pi * progress)) / 2

    if shape == "wsd":
        decay_range = 0.2
        decay_start = (1 - decay_range) * num_steps
        if step < decay_start:
            return 1.0
        else:
            progress = (step + 1 - decay_start) / (num_steps - decay_start)  # reaches 1 at the last step
            return 1 - progress

    raise ValueError(f"Unknown schedule: {shape}")


# Defaults
LEARNING_RATE = 0.0064
BATCH_SIZE = 64

BASE_WIDTH = 128
BETA1 = 0.9
BETA2 = 0.95
EPSILON = 1e-8
WEIGHT_DECAY = 0.1

def mup_optimizer(model):
    """ Keeps the best learning rate the same when the width of the model changes. (Yang et al. 2022) """
    m = model.embedding.embedding_dim / BASE_WIDTH
    hidden_and_output = [p for p in model.layers.parameters() if p.dim() == 2] + [model.unembedding.weight]
    gains = [p for p in model.parameters() if p.dim() == 1]
    optimizer = torch.optim.AdamW([
        {"params": hidden_and_output, "lr_factor": 1 / m, "weight_decay": WEIGHT_DECAY * m},
        {"params": [model.embedding.weight], "lr_factor": 1.0, "weight_decay": WEIGHT_DECAY},
        {"params": gains, "lr_factor": 1.0, "weight_decay": 0.0}],
        betas=(BETA1, BETA2), eps=EPSILON)
    return optimizer


def train(model, games, learning_rate = LEARNING_RATE, schedule_shape = "cosine", batch_size = BATCH_SIZE,
          max_grad_norm = 1.0, warmup_steps = 100, mup = False, checkpoints = {}, resume_from = None, compile = True):

    # AdamW
    matrices = [p for p in model.parameters() if p.dim() == 2]
    gains = [p for p in model.parameters() if p.dim() == 1]
    optimizer = torch.optim.AdamW([
                                {"params": matrices, "lr_factor": 1.0, "weight_decay": WEIGHT_DECAY},
                                {"params": gains, "lr_factor": 1.0, "weight_decay": 0.0}],
                            betas=(BETA1, BETA2), eps=EPSILON)
    if mup:
        optimizer = mup_optimizer(model)  # μP: the same optimizer, with modified learning rates and weight decays


    # Continue a run from a checkpoint
    start_step = 0
    if resume_from:
        checkpoint = torch.load(resume_from, map_location=DEVICE)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]


    # Compilation merges small operations into fewer GPU kernels
    if compile:
        torch.compiler.reset()  # forget the models compiled before, PyTorch stops compiling after 8 recompilations
        model.compile()



    games = games.to(DEVICE)
    num_steps = len(games) // batch_size
    length = num_steps - start_step
    checkpoint_steps = {num_games // batch_size: path for num_games, path in checkpoints.items()}
    print_every = max(1, length // 10)  # a line of progress every 10% of the run

    # The values of every step, kept on the GPU so that the steps do not wait for them
    train_losses = torch.zeros(length, device=DEVICE)
    grad_norms = torch.zeros(length, device=DEVICE)
    largest_logits = torch.zeros(length, device=DEVICE)
    update_ratios = torch.zeros(length, device=DEVICE)
    embedding_rms = torch.zeros(length, device=DEVICE)
    hidden_rms = torch.zeros(length, device=DEVICE)
    output_rms = torch.zeros(length, device=DEVICE)
    hidden = [p for p in model.layers.parameters() if p.dim() == 2]  # the five matrices of each layer
    learning_rates = []
    print(f"{model.num_parameters():,} parameters, {length:,} steps of {batch_size} games, on {DEVICE}")


    # ===========
    #  MAIN LOOP
    # ===========

    start = time.time()
    for step in range(start_step, num_steps):

        # Set learning rate
        lr = learning_rate * schedule_factor(step, num_steps, schedule_shape, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_factor"]

        # Get data
        batch = games[step * batch_size:(step + 1) * batch_size].long()  # the games are already shuffled
        inputs, targets = batch[:, :-1], batch[:, 1:]

        # Forward pass (using mixed precision: matmuls in bf16, weights in fp32. Not on the CPU, where bf16 is slow.)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE != "cpu"):
            logits = model(inputs)

        # Backward pass, then gradient clipping (grad_norm is the norm before clipping)
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=PAD)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        # Optimizer step
        before = torch.cat([p.detach().flatten() for p in matrices])
        optimizer.step()
        optimizer.zero_grad()
        after = torch.cat([p.detach().flatten() for p in matrices])

        # Bookkeeping and monitoring, in particular update_ratios
        i = step - start_step
        learning_rates.append(lr)
        train_losses[i] = loss.detach()
        grad_norms[i] = grad_norm
        largest_logits[i] = logits.detach().amax(dim=-1).masked_fill(targets == PAD, -torch.inf).max()
        update_ratios[i] = (after - before).norm() / after.norm()
        embedding_rms[i] = model.embedding.weight.detach().pow(2).mean().sqrt()
        hidden_rms[i] = torch.cat([p.detach().flatten() for p in hidden]).pow(2).mean().sqrt()
        output_rms[i] = model.unembedding.weight.detach().pow(2).mean().sqrt()

        # Checkpoints: save what is needed to continue the run from here
        if step + 1 in checkpoint_steps:
            path = Path(checkpoint_steps[step + 1])
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step + 1}, path)

        # Print
        if (i + 1) % print_every == 0:
            recent_loss = train_losses[i + 1 - print_every:i + 1].mean().item()
            print(f"step {step:6} | {(step + 1) * batch_size:10,} games | {time.time() - start:5.0f} s | "
                  f"lr {lr:.1e} | train loss {recent_loss:.3f} (mean since the last line)")

    values = {
        "learning_rate": learning_rates,
        "train_loss": train_losses.tolist(),
        "grad_norm": grad_norms.tolist(),
        "largest_logit": largest_logits.tolist(),
        "update_ratio": update_ratios.tolist(),
        "embedding_rms": embedding_rms.tolist(),
        "hidden_rms": hidden_rms.tolist(),
        "output_rms": output_rms.tolist(),
    }
    # Rounded to 4 significant digits: enough for any figure, and the saved results take half the space
    return {"step": list(range(start_step, num_steps)),
            **{name: [float(f"{x:.4g}") for x in series] for name, series in values.items()}}


def validation_loss(model, games, batch_size=500):
    """The loss on held-out games: the cross-entropy averaged over all their real tokens (the padding is ignored)."""
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(games), batch_size):
            batch = games[i:i + batch_size].to(DEVICE).long()
            inputs, targets = batch[:, :-1], batch[:, 1:]
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE != "cpu"):
                logits = model(inputs)
            total += F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=PAD,
                                     reduction="sum")
            count += (targets != PAD).sum()
    return (total / count).item()


if __name__ == "__main__":
    model = Model().to(DEVICE)
    # The base configuration: 262,144 games, so 4,096 steps of 64 games
    train(model, load_games("train", num_games=262_144))
    print(f"Loss on the 50,000 validation games: {validation_loss(model, load_games('validation')):.3f}")
    torch.save(model.state_dict(), "model.pt")
