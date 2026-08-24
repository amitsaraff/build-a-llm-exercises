"""Chapter 2: byte-pair encoding (via tiktoken) plus token and positional
embeddings for a GPT-style model."""

import tiktoken
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from utils import load_verdict

VOCAB_SIZE = 50257
OUTPUT_DIM = 256
MAX_LENGTH = 4


class GPTDatasetV1(Dataset):
    """Slices `txt`'s token ids into overlapping (input, target) chunks for
    next-token prediction."""

    def __init__(self, txt: str, tokenizer, max_length: int, stride: int) -> None:
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []

        token_ids = tokenizer.encode(txt)
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(
    txt: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


def main() -> None:
    raw_text = load_verdict()
    dataloader = create_dataloader_v1(
        raw_text,
        batch_size=8,
        max_length=MAX_LENGTH,
        stride=MAX_LENGTH,
        shuffle=False,
    )
    inputs, _targets = next(iter(dataloader))

    token_embedding_layer = nn.Embedding(VOCAB_SIZE, OUTPUT_DIM)
    token_embeddings = token_embedding_layer(inputs)
    print(token_embeddings.shape)

    pos_embedding_layer = nn.Embedding(MAX_LENGTH, OUTPUT_DIM)
    pos_embeddings = pos_embedding_layer(torch.arange(MAX_LENGTH))
    print(pos_embeddings.shape)

    input_embeddings = token_embeddings + pos_embeddings
    print(input_embeddings.shape)


if __name__ == "__main__":
    main()
