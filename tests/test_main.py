# pylint: disable=missing-docstring
import numpy as np
import pytest

from matrix_webcam.__main__ import ASCII_CHARS, ascii_image, rand_string


def test_ascii_image_dimensions() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    result = ascii_image(image, width=80, height=24)
    assert len(result) == 80 * 24


def test_ascii_image_linebreak() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    result = ascii_image(image, width=10, height=4, linebreak=True)
    assert result.count("\n") == 4
    assert all(len(line) == 10 for line in result.splitlines())


def test_ascii_image_maps_brightness() -> None:
    black = np.zeros((4, 4, 3), dtype=np.uint8)
    white = np.full((4, 4, 3), 255, dtype=np.uint8)
    dark = ascii_image(black, 4, 4)
    bright = ascii_image(white, 4, 4)
    assert dark == ASCII_CHARS[0] * 16
    assert bright == ASCII_CHARS[-1] * 16
    assert bright != dark


def test_ascii_image_intermediate() -> None:
    image = np.full((4, 4, 3), 128, dtype=np.uint8)
    result = ascii_image(image, 4, 4)
    expected_index = (128 * len(ASCII_CHARS)) // 256
    assert result == ASCII_CHARS[expected_index] * 16


def test_rand_string_length_and_charset() -> None:
    result = rand_string("abc", 50)
    assert len(result) == 50
    assert set(result) <= set("abc")


def test_rand_string_empty() -> None:
    assert rand_string("abc", 0) == ""


@pytest.mark.parametrize("length", [1, 7, 100])
def test_rand_string_various_lengths(length: int) -> None:
    assert len(rand_string("xyz", length)) == length
