import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np


def load_text():
    path = "shakespeare.txt"
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    # Keep standard ASCII only
    text = ''.join(ch for ch in text if ord(ch) < 128)

    # Use 500k characters
    text = text[:500_000]
    return text


def build_vocab(text):
    chars       = sorted(set(text))
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    return chars, char_to_idx, idx_to_char


def prepare_sequences(text, char_to_idx, seq_length=128):
    """
    Same sliding window approach as LSTM.
    seq_length=128 instead of 100 -- transformers handle
    longer context windows well since attention is O(n^2)
    but not bottlenecked by hidden state size.
    """
    encoded = [char_to_idx[ch] for ch in text]

    inputs  = []
    targets = []

    for i in range(0, len(encoded) - seq_length, seq_length):
        inputs.append(encoded[i : i + seq_length])
        targets.append(encoded[i + 1 : i + seq_length + 1])

    inputs  = np.array(inputs)
    targets = np.array(targets)

    return inputs, targets


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, inputs, targets):
        self.inputs  = torch.LongTensor(inputs)
        self.targets = torch.LongTensor(targets)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


def get_dataloader(batch_size=64, seq_length=128):
    text                         = load_text()
    chars, char_to_idx, idx_to_char = build_vocab(text)
    inputs, targets              = prepare_sequences(
                                     text, char_to_idx, seq_length
                                   )
    dataset                      = TextDataset(inputs, targets)
    loader                       = torch.utils.data.DataLoader(
                                     dataset,
                                     batch_size=batch_size,
                                     shuffle=True
                                   )
    return loader, chars, char_to_idx, idx_to_char


if __name__ == "__main__":
    text                         = load_text()
    chars, char_to_idx, idx_to_char = build_vocab(text)

    print(f"Total characters:  {len(text):,}")
    print(f"Vocabulary size:   {len(chars)}")
    print(f"Vocabulary:        {''.join(chars)}")

    inputs, targets = prepare_sequences(text, char_to_idx, seq_length=128)

    print(f"\nTotal sequences:   {len(inputs):,}")
    print(f"Input shape:       {inputs.shape}")
    print(f"Target shape:      {targets.shape}")

    print(f"\nFirst input:")
    print(f"  {''.join([idx_to_char[i] for i in inputs[0]])}")
    print(f"\nFirst target:")
    print(f"  {''.join([idx_to_char[i] for i in targets[0]])}")