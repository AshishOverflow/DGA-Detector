"""The character encoding both character-level models read: vocabulary, padding, max length (Q11)."""

import pytest

from dga.characters import MAX_LENGTH, encode


def test_a_domain_label_encodes_to_vocabulary_indices_followed_by_padding():
    # Vocabulary a-z 0-9 - is numbered from 1 in that order; 0 is padding.
    indices, lengths = encode(["ab-0z9", "b"])

    assert indices.shape == (2, MAX_LENGTH)
    assert indices[0, :7].tolist() == [1, 2, 37, 27, 26, 36, 0]
    assert indices[0, 6:].tolist() == [0] * (MAX_LENGTH - 6)
    assert indices[1, :2].tolist() == [2, 0]
    assert lengths.tolist() == [6, 1]


def test_uppercase_reads_as_lowercase():
    assert encode(["GooGle"])[0].tolist() == encode(["google"])[0].tolist()


def test_a_63_character_label_is_never_cut_short():
    label = "abcdefghij" * 6 + "xyz"

    indices, lengths = encode([label])

    assert MAX_LENGTH == 63
    assert lengths.tolist() == [63]
    assert 0 not in indices[0].tolist()
    assert indices[0, -3:].tolist() == [24, 25, 26]


@pytest.mark.parametrize("label", ["under_score", "dot.ted", "bücher", "sp ace"])
def test_a_character_outside_the_vocabulary_is_refused_by_name(label):
    with pytest.raises(ValueError, match="outside the vocabulary"):
        encode([label])


def test_a_label_longer_than_63_characters_is_refused():
    with pytest.raises(ValueError, match="63"):
        encode(["a" * 64])


def test_an_empty_label_encodes_to_padding_only():
    indices, lengths = encode([""])

    assert indices[0].tolist() == [0] * MAX_LENGTH
    assert lengths.tolist() == [0]
