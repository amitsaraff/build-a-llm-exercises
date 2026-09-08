"""Chapter 3: a minimal self-attention example."""

import torch


def softmax_naive(x):
    """Compute softmax in a simple, explicit way for educational purposes."""
    return torch.exp(x) / torch.exp(x).sum(dim=0)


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

    # query = inputs[1]
    # attn_scores_2 = torch.empty(inputs.shape[0])
    # for i, x_i in enumerate(inputs):
    #     attn_scores_2[i] = torch.dot(x_i, query)
    # print(attn_scores_2)

    # attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
    # print("attention weights:", attn_weights_2_tmp)
    # print("sum:", attn_weights_2_tmp.sum())

    # attn_weights_2_naive = softmax_naive(attn_scores_2)
    # print("attention weights (naive):", attn_weights_2_naive)
    # print("sum:", attn_weights_2_naive.sum())

    # attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
    # print("attention weights:", attn_weights_2)
    # print("sum:", attn_weights_2.sum())

    # query = inputs[1]
    # context_vec_2 = torch.zeros(query.shape)
    # for i, x_i in enumerate(inputs):
    #     context_vec_2 += attn_weights_2[i] * x_i
    # print("context vector:", context_vec_2)

    attn_scores = inputs @ inputs.T
    print("attention scores:", attn_scores)
    attn_weights = torch.softmax(attn_scores, dim=1)
    print("attention weights:", attn_weights)
    print("sum:", attn_weights.sum(dim=-1))

    all_context_vecs = attn_weights @ inputs
    print("context vectors:", all_context_vecs)


if __name__ == "__main__":
    main()
