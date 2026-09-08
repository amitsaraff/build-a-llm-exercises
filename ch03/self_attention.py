"""Chapter 3: minimal self-attention example."""

import torch


def main() -> None:
    inputs = torch.tensor(
        [
            [0.43, 0.15, 0.89],  # Your
            [0.55, 0.87, 0.66],  # journey
            [0.57, 0.85, 0.64],  # starts
            [0.22, 0.58, 0.33],  # with
            [0.77, 0.25, 0.10],  # one
            [0.05, 0.80, 0.55],
        ]  # step
    )

    attn_scores = inputs @ inputs.T
    attn_weights = torch.softmax(attn_scores, dim=1)
    context_vectors = attn_weights @ inputs

    print("attention scores:", attn_scores)
    print("attention weights:", attn_weights)
    print("sum:", attn_weights.sum(dim=-1))
    print("context vectors:", context_vectors)


if __name__ == "__main__":
    main()
