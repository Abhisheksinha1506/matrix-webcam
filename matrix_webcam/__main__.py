"""Shows your webcam video - Matrix style"""

from __future__ import annotations

import argparse
import curses
import random
import shutil
import signal
import sys
import time
import urllib.request
from pathlib import Path
from string import printable
from typing import Any, Protocol, cast

import cv2
import numpy as np
import numpy.typing as npt
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import ImageSegmenter, ImageSegmenterOptions
from platformdirs import user_cache_dir

ASCII_CHARS = [" ", "@", "#", "$", "%", "?", "*", "+", ";", ":", ",", "."]
_ASCII_LUT = np.array(ASCII_CHARS, dtype="U1")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter_landscape/float16/latest/"
    "selfie_segmenter_landscape.tflite"
)
MODEL_FILENAME = "selfie_segmenter_landscape.tflite"


class _Segmenter(Protocol):
    """Minimal interface of mediapipe's ImageSegmenter."""

    def segment(self, image: Image) -> Any:
        """Segments a single image and returns an ImageSegmenterResult."""
        ...

    def close(self) -> None:
        """Releases the underlying TFLite interpreter."""
        ...


def download_model(destination: Path) -> Path:
    """Downloads the selfie segmentation model into the user cache."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    try:
        with (
            urllib.request.urlopen(MODEL_URL) as response,
            open(partial, "wb") as out_file,
        ):
            shutil.copyfileobj(response, out_file)
        partial.replace(destination)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download segmentation model: {exc}") from exc
    return destination


def ensure_model(model_path: str | None) -> Path:
    """Returns a local path to the segmentation model, downloading if needed."""
    if model_path:
        return Path(model_path)
    cached = Path(user_cache_dir("matrix-webcam")) / MODEL_FILENAME
    if not cached.exists():
        print(f"Downloading segmentation model to {cached} ...")
        return download_model(cached)
    return cached


def create_segmenter(model_path: str | None) -> _Segmenter | None:
    """Creates an ImageSegmenter, returning None if segmentation is unavailable."""
    try:
        path = ensure_model(model_path)
    except (RuntimeError, OSError) as exc:
        print(f"Warning: {exc}")
        print("Continuing without person segmentation.")
        return None
    options = ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(path)),
        output_confidence_masks=True,
        output_category_mask=False,
    )
    segmenter = ImageSegmenter.create_from_options(options)
    return cast(_Segmenter, segmenter)


def render_frame(
    segmenter: _Segmenter | None, frame: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """Flips a BGR webcam frame and isolates the person via segmentation.

    Everything outside the person mask is replaced with black so only the
    person is rendered as Matrix-style ASCII art.
    """
    rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    if segmenter is not None:
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        results = segmenter.segment(mp_image)
        condition = results.confidence_masks[0].numpy_view()[..., 0] > 0.95
    else:
        condition = np.ones(rgb.shape[:2], dtype=bool)
    rgb.flags.writeable = True
    bgr = cast(npt.NDArray[np.uint8], cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return np.where(condition[..., None], bgr, np.zeros_like(bgr))


def ascii_image(
    image: npt.NDArray[np.uint8], width: int, height: int, linebreak: bool = False
) -> str:
    """Turns a numpy image into rich-CLI ascii image"""
    resized = cast(npt.NDArray[np.uint8], cv2.resize(image, (width, height)))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    indices = (gray.astype(np.uint16) * len(ASCII_CHARS)) // 256
    rows = ["".join(row) for row in _ASCII_LUT[indices]]
    if linebreak:
        return "\n".join(rows) + "\n"
    return "".join(rows)


def parse_args() -> argparse.Namespace:
    """Parses width and height in characters from CLI."""
    parser = argparse.ArgumentParser(description="matrix-webcam")
    parser.add_argument(
        "-d",
        "--device",
        type=int,
        default=0,
        help="Sets the index of the webcam if you have more than one webcam.",
    )
    parser.add_argument(
        "-l",
        "--letters",
        type=int,
        default=2,
        help="The number of letters produced per update.",
    )
    parser.add_argument(
        "-p",
        "--probability",
        type=int,
        default=5,
        help="1/p probability of a dispense point deactivating each tick.",
    )
    parser.add_argument(
        "-u",
        "--updates-per-second",
        type=int,
        default=15,
        help="The number of updates to perform per second.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=None,
        help="Path to a selfie segmenter .tflite model "
        "(default: auto-download the landscape model).",
    )
    parser.add_argument(
        "-n",
        "--no-segmentation",
        action="store_true",
        help="Disable person segmentation and render the whole frame.",
    )
    return parser.parse_args()


def main() -> None:
    """Main loop."""
    args = parse_args()

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print("No VideoCapture found!")
        cap.release()
        return

    segmenter = None if args.no_segmentation else create_segmenter(args.model)

    stdscr = init_curses()

    def handle_sigint(_signal: int, _frame: Any) -> None:
        terminate(cap, stdscr, segmenter)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        height, width = stdscr.getmaxyx()

        # background is a matrix of the actual letters (not lit up) -- the underlay.
        # foreground is a list of (row, col) positions of lit letters -- the overlay.
        # dispense holds the columns where new 'streams' of lit letters appear.
        background = rand_string(printable.strip(), width * height)
        foreground: list[tuple[int, int]] = []
        dispense: list[int] = []

        delta = 0.0
        bg_refresh_counter = random.randint(3, 7)
        perf_counter = time.perf_counter()

        while cap.isOpened():
            success, image = cap.read()

            if not success:
                print("Ignoring empty camera frame.")
                # If loading a video, use 'break' instead of 'continue'.
                continue

            frame = cast(npt.NDArray[np.uint8], image)
            output_image = render_frame(segmenter, frame)

            stdscr.clear()

            string = ascii_image(output_image, width, height)
            for idx, val in enumerate(string):
                if not val:
                    continue
                stdscr.addstr(idx // width, idx % width, val, curses.color_pair(1))

            now = time.perf_counter()
            delta += (now - perf_counter) * abs(args.updates_per_second)
            perf_counter = now
            update_matrix = delta >= 1

            still_foreground: list[tuple[int, int]] = []
            for row, col in foreground:
                if row < height - 1:
                    stdscr.addstr(
                        row,
                        col,
                        background[row * width + col],
                        curses.color_pair(1),
                    )
                    still_foreground.append(
                        (row + 1, col) if update_matrix else (row, col)
                    )
            foreground = still_foreground

            if update_matrix:
                for _ in range(abs(args.letters)):
                    dispense.append(random.randint(0, width - 1))

                still_dispense: list[int] = []
                for column in dispense:
                    foreground.append((0, column))
                    if random.randrange(args.probability) != 0:
                        still_dispense.append(column)
                dispense = still_dispense
                delta -= 1

            bg_refresh_counter -= 1
            if bg_refresh_counter <= 0:
                background = rand_string(printable.strip(), height * width)
                bg_refresh_counter = random.randint(3, 7)

            stdscr.refresh()

            stdscr.nodelay(True)  # Don't block waiting for input.
            char_input = stdscr.getch()
            if cv2.waitKey(1) & 0xFF == 27 or char_input in (3, 27, ord("q")):
                break
    finally:
        terminate(cap, stdscr, segmenter)


def terminate(cap: Any, stdscr: Any, segmenter: _Segmenter | None = None) -> None:
    """OpenCV, MediaPipe and curses shutdown"""
    if segmenter is not None:
        segmenter.close()
    cap.release()
    cv2.destroyAllWindows()

    if stdscr is not None:
        stdscr.keypad(False)
        curses.echo()
        curses.endwin()


def init_curses() -> Any:
    """Initializes curses library"""
    stdscr = curses.initscr()
    curses.curs_set(False)  # no blinking cursor
    stdscr.keypad(True)  # if not set will end program on arrow keys etc
    curses.noecho()  # do not echo keypress

    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)
    return stdscr


def rand_string(character_set: str, length: int) -> str:
    """
    Returns a random string.
    character_set -- the characters to choose from.
    length        -- the length of the string.
    """
    return "".join(random.choice(character_set) for _ in range(length))


if __name__ == "__main__":
    main()
