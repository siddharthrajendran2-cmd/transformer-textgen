import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from model import GPTModel


def generate(seed="ROMEO:", length=500, temperature=0.8):
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint  = torch.load("transformer_textgen.pth", map_location=device)
    vocab_size  = checkpoint["vocab_size"]
    char_to_idx = checkpoint["char_to_idx"]
    idx_to_char = checkpoint["idx_to_char"]

    model = GPTModel(
        vocab_size  = vocab_size,
        embed_dim   = 192,    # must match what was trained
        num_heads   = 6,      # must match what was trained
        num_layers  = 4,
        seq_length  = 128
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    chars     = [ch for ch in seed if ch in char_to_idx]
    context   = [char_to_idx[ch] for ch in chars]
    generated = seed

    with torch.no_grad():
        for _ in range(length):
            ctx       = context[-128:]
            input_seq = torch.LongTensor([ctx]).to(device)
            logits    = model(input_seq)
            probs     = torch.softmax(logits[0, -1] / temperature, dim=0)
            next_idx  = torch.multinomial(probs, 1).item()
            generated += idx_to_char[next_idx]
            context.append(next_idx)

    return generated


if __name__ == "__main__":
    print("=== Low Temperature (0.3) ===")
    print(generate(seed="HAMLET:", length=300, temperature=0.3))

    print("\n=== Medium Temperature (0.8) ===")
    print(generate(seed="ROMEO:", length=300, temperature=0.8))

    print("\n=== High Temperature (1.2) ===")
    print(generate(seed="JULIET:", length=300, temperature=1.2))