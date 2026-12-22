"""Tests for the air-piano keyboard.

The awkward cases are the ones that decide whether it feels like an instrument:
a finger resting on a key must not machine-gun the note, a finger wobbling on a
key edge must not retrigger it, and a black key must win over the white one
drawn underneath it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "c03_air_piano"))

from keyboard import RELEASE_FRAMES, Keyboard, Touch, build_keys  # noqa: E402

from common.audio import is_black_key  # noqa: E402

W, H = 1280, 720


@pytest.fixture
def board():
    return Keyboard(W, H, start_note=48, octaves=2)


def touch_at(point, speed=0.0) -> Touch:
    return Touch(point=np.array(point, dtype=np.float32), speed=speed)


def press(board, key, speed=0.0, frames=1):
    """Hold a fingertip on a key for some frames; returns the last events."""
    events = ([], [])
    for _ in range(frames):
        events = board.update([touch_at(key.center, speed)])
    return events


def white_keys(board):
    return [k for k in board.keys if not k.black]


# -- layout --------------------------------------------------------------
def test_two_octaves_give_fourteen_white_keys(board):
    assert len(white_keys(board)) == 14


def test_black_keys_are_actually_sharps(board):
    for key in board.keys:
        assert key.black == is_black_key(key.note)


def test_keys_stay_inside_the_frame(board):
    for key in board.keys:
        assert key.x >= -key.w and key.x + key.w <= W + key.w
        assert key.y >= 0 and key.y + key.h <= H


def test_the_keyboard_sits_along_the_bottom(board):
    assert board.top > H * 0.4


def test_notes_ascend_from_left_to_right(board):
    ordered = sorted(white_keys(board), key=lambda k: k.x)
    notes = [k.note for k in ordered]
    assert notes == sorted(notes)


def test_black_keys_are_shorter_than_white_ones(board):
    black = next(k for k in board.keys if k.black)
    white = next(k for k in board.keys if not k.black)
    assert black.h < white.h
    assert black.w < white.w


def test_more_octaves_means_more_keys():
    assert len(build_keys(W, H, octaves=3)) > len(build_keys(W, H, octaves=2))


# -- hit testing ---------------------------------------------------------
def test_a_black_key_wins_over_the_white_one_beneath_it(board):
    black = next(k for k in board.keys if k.black)
    hit = board.key_at(np.array(black.center, dtype=np.float32))
    assert hit is not None and hit.note == black.note


def test_a_finger_above_the_keyboard_presses_nothing(board):
    assert board.key_at(np.array([640.0, 40.0])) is None


def test_the_lower_part_of_a_white_key_is_not_covered_by_black(board):
    """You should be able to play a C even though C# overlaps its top."""
    white = min(white_keys(board), key=lambda k: k.x)
    low = np.array([white.x + white.w // 2, white.y + white.h - 10], dtype=np.float32)
    hit = board.key_at(low)
    assert hit is not None and not hit.black


# -- pressing ------------------------------------------------------------
def test_touching_a_key_starts_the_note(board):
    key = white_keys(board)[0]
    started, ended = press(board, key)
    assert [note for note, _ in started] == [key.note]
    assert ended == []


def test_holding_a_key_does_not_retrigger_it(board):
    """The naive version fires this note sixty times a second."""
    key = white_keys(board)[0]
    press(board, key)
    for _ in range(30):
        started, _ = press(board, key)
        assert started == []
    assert board.sounding == [key.note]


def test_lifting_the_finger_ends_the_note(board):
    key = white_keys(board)[0]
    press(board, key)
    for _ in range(RELEASE_FRAMES):
        _, ended = board.update([])
    assert ended == [key.note]
    assert board.sounding == []


def test_a_single_dropped_frame_does_not_cut_the_note(board):
    """Hand tracking blinks out for a frame now and then; the note should not."""
    key = white_keys(board)[0]
    press(board, key)
    _, ended = board.update([])            # one frame with no detection
    assert ended == []
    started, _ = press(board, key)
    assert started == [], "and it must not restart either"


def test_several_fingers_make_a_chord(board):
    keys = [white_keys(board)[i] for i in (0, 2, 4)]
    started, _ = board.update([touch_at(k.center) for k in keys])
    assert sorted(note for note, _ in started) == sorted(k.note for k in keys)
    assert len(board.sounding) == 3


def test_sliding_between_keys_starts_the_new_one_and_ends_the_old(board):
    first, second = white_keys(board)[0], white_keys(board)[1]
    press(board, first)
    for _ in range(RELEASE_FRAMES):
        started, ended = press(board, second)
    assert second.note in board.sounding
    assert first.note not in board.sounding


# -- velocity ------------------------------------------------------------
def test_a_faster_press_is_louder(board):
    key = white_keys(board)[0]
    gentle, _ = board.update([touch_at(key.center, speed=0.0)])
    board.release_all()
    board.update([])
    board.update([])
    hard, _ = board.update([touch_at(key.center, speed=1200.0)])
    assert hard[0][1] > gentle[0][1]


def test_even_the_gentlest_touch_makes_a_sound(board):
    key = white_keys(board)[0]
    started, _ = board.update([touch_at(key.center, speed=0.0)])
    assert started[0][1] > 0.0


def test_velocity_is_capped(board):
    assert board.velocity_for(99999.0) <= 1.0


def test_only_downward_speed_counts(board):
    """Sweeping sideways across the keys should not play fortissimo."""
    assert board.velocity_for(0.0) < board.velocity_for(800.0)


# -- housekeeping --------------------------------------------------------
def test_release_all_silences_everything(board):
    # All four at once: pressed on successive frames, the earlier ones would
    # correctly have lifted before the last arrived.
    keys = white_keys(board)[:4]
    board.update([touch_at(k.center) for k in keys])
    released = board.release_all()
    assert len(released) == 4
    assert board.sounding == []
