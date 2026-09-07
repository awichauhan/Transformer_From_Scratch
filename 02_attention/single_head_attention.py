import math
import torch
import torch.nn as nn
class SingleHeadSelfAttention(nn.Module):

    def __init__(self, embedding_dimension, head_dimension):
        super().__init__()

        self.head_dimension = head_dimension

        self.query_layer = nn.Linear(
            embedding_dimension,
            head_dimension,
            bias=False
        )

        self.key_layer = nn.Linear(
            embedding_dimension,
            head_dimension,
            bias=False
        )

        self.value_layer = nn.Linear(
            embedding_dimension,
            head_dimension,
            bias=False
        )

    def forward(self, x):
        """
        x shape:
        (batch_size, sequence_length, embedding_dimension)
        """

        # Step 1: Create query, key and value vectors
        query = self.query_layer(x)
        key = self.key_layer(x)
        value = self.value_layer(x)

        # Step 2: Compare every query with every key
        attention_scores = torch.matmul(
            query,
            key.transpose(-2, -1)
        )

        # Step 3: Scale the scores
        scaled_scores = (
            attention_scores / math.sqrt(self.head_dimension)
        )

        # Step 4: Convert scores into probabilities
        attention_weights = torch.softmax(
            scaled_scores,
            dim=-1
        )

        # Step 5: Calculate weighted combinations of values
        output = torch.matmul(
            attention_weights,
            value
        )

        return output, attention_weights


if __name__ == "__main__":
    torch.manual_seed(42)

    batch_size = 1
    sequence_length = 3
    embedding_dimension = 4
    head_dimension = 2

    # Dummy embeddings for:
    # ["The", "firewall", "blocked"]
    x = torch.tensor([
        [
            [1.0, 0.0, 1.0, 0.0],  # The
            [0.0, 2.0, 0.0, 1.0],  # firewall
            [1.0, 1.0, 0.0, 1.0]   # blocked
        ]
    ])

    attention = SingleHeadSelfAttention(
        embedding_dimension=embedding_dimension,
        head_dimension=head_dimension
    )

    output, attention_weights = attention(x)

    print("Input shape:")
    print(x.shape)

    print("\nAttention weights:")
    print(attention_weights)

    print("\nSum of each attention row:")
    print(attention_weights.sum(dim=-1))

    print("\nOutput:")
    print(output)

    print("\nOutput shape:")
    print(output.shape)

    # Shape verification
    assert attention_weights.shape == (
        batch_size,
        sequence_length,
        sequence_length
    )

    assert output.shape == (
        batch_size,
        sequence_length,
        head_dimension
    )

    # Every attention row should sum to 1
    assert torch.allclose(
        attention_weights.sum(dim=-1),
        torch.ones(batch_size, sequence_length)
    )

    print("\nAll checks passed.")