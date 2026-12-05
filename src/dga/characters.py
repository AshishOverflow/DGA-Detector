"""What character-level models share: the character encoding (Q11) and the training loop (Q18).

    indices, lengths = encode(["google", "x7f9kq2"])   # (2, 63) vocabulary indices, padded with 0; true lengths
    history = train_network(network, training, validation, learning_rate=1e-3, seed=1)

Domain labels are read lowercase over a 37-character vocabulary (a-z, 0-9, -) plus padding, up to 63 characters:
the longest label DNS allows, so no label is ever cut short. Any other character, or a longer label, is refused
with a ValueError rather than silently dropped: domain label extraction only ever produces these characters.
"""

import copy
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

VOCABULARY = "abcdefghijklmnopqrstuvwxyz0123456789-"
PADDING = 0
MAX_LENGTH = 63
_INDEX = {character: i for i, character in enumerate(VOCABULARY, start=1)}

# Q18: the same training settings for both character-level models.
BATCH_SIZE = 256
MAX_EPOCHS = 20
PATIENCE = 3
SCORE_BATCH_SIZE = 4096


def encode(domain_labels: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Vocabulary indices, shape (labels, MAX_LENGTH), padded with PADDING; and each label's length."""
    indices = torch.full((len(domain_labels), MAX_LENGTH), PADDING, dtype=torch.long)
    lengths = torch.zeros(len(domain_labels), dtype=torch.long)
    for row, label in enumerate(domain_labels):
        label = label.lower()
        if len(label) > MAX_LENGTH:
            raise ValueError(f"domain label {label!r} is {len(label)} characters; at most {MAX_LENGTH} are read")
        try:
            indices[row, : len(label)] = torch.tensor([_INDEX[c] for c in label], dtype=torch.long)
        except KeyError as error:
            raise ValueError(
                f"domain label {label!r} has character {error.args[0]!r}, outside the vocabulary {VOCABULARY!r}"
            ) from None
        lengths[row] = len(label)
    return indices, lengths


class LSTMNetwork(nn.Module):
    """32-dim character embedding -> one unidirectional LSTM layer over the packed (unpadded) characters ->
    dropout on its final hidden state -> one linear output, a logit (Q17)."""

    def __init__(self, hidden_size: int, dropout: float, embedding_size: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCABULARY) + 1, embedding_size, padding_idx=PADDING)
        self.lstm = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, indices: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # An empty label has nothing to read; it is read as one padding character (a zero embedding).
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(indices), lengths.clamp(min=1), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)
        return self.output(self.dropout(hidden[-1])).squeeze(1)


class CNNNetwork(nn.Module):
    """32-dim character embedding -> parallel 1-D convolutions, kernel widths 2, 3, 4 and 5 -> global max pooling
    over each filter's windows -> dropout on the pooled features -> one linear output, a logit (Q17).

    Each filter responds to a character n-gram (n = its kernel width); max pooling keeps its strongest match
    anywhere in the label. Only windows that start inside the label are pooled: a window running past the end
    reads padding (a zero embedding), which marks the label's end, but windows lying wholly in padding are left
    out, so the score depends on the label alone and not on how much padding follows it.
    """

    KERNEL_WIDTHS = (2, 3, 4, 5)

    def __init__(self, filters: int, dropout: float, embedding_size: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCABULARY) + 1, embedding_size, padding_idx=PADDING)
        self.convolutions = nn.ModuleList(nn.Conv1d(embedding_size, filters, width) for width in self.KERNEL_WIDTHS)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(filters * len(self.KERNEL_WIDTHS), 1)

    def forward(self, indices: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(indices).transpose(1, 2)  # (labels, embedding_size, positions)
        positions = indices.shape[1]
        # An empty label is read as one padding character, as in the LSTM.
        starts_inside = torch.arange(positions) < lengths.clamp(min=1).unsqueeze(1)  # (labels, positions)
        pooled = []
        for convolution in self.convolutions:
            # Zero-padding the right by kernel width - 1 gives one window per position, so a window starts at every
            # character, even in a 63-character label or a label shorter than the kernel.
            windows = convolution(nn.functional.pad(embedded, (0, convolution.kernel_size[0] - 1)))
            windows = windows.masked_fill(~starts_inside.unsqueeze(1), float("-inf"))
            pooled.append(windows.max(dim=2).values)
        return self.output(self.dropout(torch.cat(pooled, dim=1))).squeeze(1)


def parameter_count(network: nn.Module) -> int:
    """Number of trainable weights in the network, reported next to its file size (story 59)."""
    return sum(p.numel() for p in network.parameters())


Encoded = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # indices, lengths, classes


def encode_split(domain_labels: Sequence[str], classes: Sequence[int]) -> Encoded:
    """A split ready for `train_network`: encoded domain labels plus classes as floats (1 = DGA domain)."""
    indices, lengths = encode(domain_labels)
    return indices, lengths, torch.tensor(np.asarray(classes, dtype=np.float32))


def train_network(
    network: nn.Module, training: Encoded, validation: Encoded | None, learning_rate: float, seed: int
) -> dict:
    """Binary cross-entropy, Adam, batches of BATCH_SIZE in a seeded shuffle (Q18).

    With a validation set: after each epoch measure the validation loss; stop once it has not improved for PATIENCE
    epochs (or after MAX_EPOCHS), and put back the weights of the best epoch. Without one: train MAX_EPOCHS epochs.
    Returns the training history, including how many epochs ran.
    """
    loss_function = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.Adam(network.parameters(), lr=learning_rate)
    shuffle = torch.Generator().manual_seed(seed)
    indices, lengths, classes = training
    validation_losses: list[float] = []
    best_epoch, best_state = None, None

    for epoch in range(1, MAX_EPOCHS + 1):
        network.train()
        for batch in torch.randperm(len(classes), generator=shuffle).split(BATCH_SIZE):
            optimiser.zero_grad()
            loss_function(network(indices[batch], lengths[batch]), classes[batch]).backward()
            optimiser.step()
        if validation is None:
            continue
        validation_losses.append(_mean_loss(network, validation))
        if best_epoch is None or validation_losses[-1] < validation_losses[best_epoch - 1]:
            best_epoch, best_state = epoch, copy.deepcopy(network.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break

    if best_state is not None:
        network.load_state_dict(best_state)
    network.eval()
    epochs = len(validation_losses) if validation is not None else MAX_EPOCHS
    return {
        "epochs": epochs,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "stopped_early": epochs < MAX_EPOCHS,
        "best_epoch": best_epoch,
        "best_validation_loss": None if best_epoch is None else validation_losses[best_epoch - 1],
        "validation_losses": validation_losses,
    }


def predict_logits(network: nn.Module, indices: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """The network's logit for each encoded domain label, in evaluation mode (no dropout), in batches."""
    if len(indices) == 0:
        return torch.zeros(0)
    network.eval()
    with torch.no_grad():
        batches = zip(indices.split(SCORE_BATCH_SIZE), lengths.split(SCORE_BATCH_SIZE))
        return torch.cat([network(batch_indices, batch_lengths) for batch_indices, batch_lengths in batches])


def _mean_loss(network: nn.Module, split: Encoded) -> float:
    indices, lengths, classes = split
    logits = predict_logits(network, indices, lengths)
    return float(nn.functional.binary_cross_entropy_with_logits(logits, classes))
