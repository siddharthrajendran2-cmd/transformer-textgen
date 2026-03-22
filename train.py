import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import get_dataloader
from model import GPTModel

def generate_sample(model, char_to_idx, idx_to_char,
                    device, seed="ROMEO:", length=200, temperature=0.8):
    """
    Identical generation logic to the LSTM project.
    Seed the model with a few characters, then generate one at a time.
    """
    model.eval()

    chars = [ch for ch in seed if ch in char_to_idx]
    if not chars:
        chars = list("ROMEO:")

    generated = seed
    context   = [char_to_idx[ch] for ch in chars]

    with torch.no_grad():
        for _ in range(length):
            # Take last seq_length characters as context
            ctx       = context[-model.seq_length:]
            input_seq = torch.LongTensor([ctx]).to(device)

            logits    = model(input_seq)

            # Take prediction at the last position only
            last_logits = logits[0, -1, :]

            # Temperature sampling
            probs     = torch.softmax(last_logits / temperature, dim=0)
            next_idx  = torch.multinomial(probs, 1).item()

            generated += idx_to_char[next_idx]
            context.append(next_idx)

    model.train()
    return generated


def plot_loss(losses):
    plt.figure(figsize=(10, 4))
    plt.plot(losses, color="steelblue")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Transformer Training Loss")
    plt.tight_layout()
    plt.savefig("loss_curve.png")
    plt.close()
    print("Loss curve saved to loss_curve.png")


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}\n")

    batch_size  = 64
    seq_length  = 128
    num_epochs  = 30
    lr          = 3e-4   # slightly lower lr than LSTM -- transformers
                          # are sensitive to learning rate

    loader, chars, char_to_idx, idx_to_char = get_dataloader(
        batch_size=batch_size,
        seq_length=seq_length
    )

    vocab_size = len(chars)
    model      = GPTModel(
        vocab_size  = vocab_size,
        embed_dim   = 128,
        num_heads   = 4,
        num_layers  = 4,
        seq_length  = seq_length
    ).to(device)

    criterion  = nn.CrossEntropyLoss()
    optimizer  = optim.Adam(model.parameters(), lr=lr)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs
    )

    epoch_losses = []

    print("Starting training...\n")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0

        for inputs, targets in loader:
            inputs  = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            logits  = model(inputs)

            # Reshape for CrossEntropyLoss -- same as LSTM
            loss    = criterion(
                logits.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            loss.backward()

            # Gradient clipping -- important for transformers too
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        epoch_losses.append(avg_loss)
        scheduler.step()

        print(f"Epoch {epoch+1:2d}/{num_epochs} | "
              f"Loss: {avg_loss:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        # Generate sample every 5 epochs
        if (epoch + 1) % 5 == 0:
            sample = generate_sample(
                model, char_to_idx, idx_to_char,
                device, seed="ROMEO:", length=200
            )
            print(f"\n--- Generated Sample (Epoch {epoch+1}) ---")
            print(sample)
            print("---\n")

    torch.save({
        "model_state": model.state_dict(),
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
        "vocab_size":  vocab_size
    }, "transformer_textgen.pth")
    print("\nModel saved to transformer_textgen.pth")

    plot_loss(epoch_losses)


if __name__ == "__main__":
    train()