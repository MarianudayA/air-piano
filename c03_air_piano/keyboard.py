"""Keyboard geometry and press detection.

A piano is a good test of gesture design, because the demands pull in opposite
directions. It has to fire the instant a finger arrives -- any delay reads as
the instrument being broken -- while landmark jitter of a few pixels near a key
edge must not machine-gun the note.

So the two directions are treated differently: a press is immediate, and a
release has to persist for a couple of frames. Being slightly slow to let go is
unnoticeable; being slow to sound is not.

Black keys overlap the white ones on screen and are tested first, exactly as
your finger would meet them on a real keyboard.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from common.audio import is_black_key, note_name

# How the seven white keys of an octave map to semitone offsets.
WHITE_OFFSETS = (0, 2, 4, 5, 7, 9, 11)

RELEASE_FRAMES = 2          # frames a key must be untouched before it lifts
MIN_VELOCITY = 0.35         # a gentle touch still makes a sound


@dataclass
class Key:
    """One key: which note it plays and where it is on screen."""

    note: int
    black: bool
    x: int
    y: int
    w: int
    h: int

    @property
    def name(self) -> str:
        return note_name(self.note)

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2

    def contains(self, point) -> bool:
        return (self.x <= point[0] < self.x + self.w
                and self.y <= point[1] < self.y + self.h)


@dataclass
class Touch:
    """A fingertip that might be pressing a key."""

    point: np.ndarray
    speed: float = 0.0          # downward pixels per second


def build_keys(width: int, height: int, start_note: int = 48,
               octaves: int = 2, band: float = 0.42) -> list[Key]:
    """Lay out a keyboard across the bottom `band` of the frame."""
    white_count = 7 * octaves
    key_w = width // white_count
    key_h = int(height * band)
    top = height - key_h

    keys: list[Key] = []
    for index in range(white_count):
        octave, degree = divmod(index, 7)
        note = start_note + octave * 12 + WHITE_OFFSETS[degree]
        keys.append(Key(note=note, black=False, x=index * key_w, y=top,
                        w=key_w, h=key_h))

    # Black keys sit between their neighbours and reach only part way down.
    black_w = max(8, int(key_w * 0.62))
    black_h = int(key_h * 0.62)
    for index in range(white_count - 1):
        octave, degree = divmod(index, 7)
        note = start_note + octave * 12 + WHITE_OFFSETS[degree] + 1
        if not is_black_key(note):
            continue
        keys.append(Key(note=note, black=True,
                        x=(index + 1) * key_w - black_w // 2, y=top,
                        w=black_w, h=black_h))

    # Black first, so hit tests meet them before the white key underneath.
    return sorted(keys, key=lambda k: not k.black)


class Keyboard:
    """Turns fingertip positions into note-on and note-off events."""

    def __init__(self, width: int, height: int, start_note: int = 48,
                 octaves: int = 2, band: float = 0.42):
        self.keys = build_keys(width, height, start_note, octaves, band)
        self.width = width
        self.height = height
        self.top = min(key.y for key in self.keys)
        self.pressed: dict[int, bool] = {}
        self._quiet_frames: dict[int, int] = {}
        self.velocities: dict[int, float] = {}

    def key_at(self, point) -> Key | None:
        for key in self.keys:                   # already black-first
            if key.contains(point):
                return key
        return None

    @staticmethod
    def velocity_for(speed: float) -> float:
        """A faster stab plays louder, the way a real key responds."""
        return float(np.clip(MIN_VELOCITY + speed / 900.0, MIN_VELOCITY, 1.0))

    def update(self, touches: list[Touch]) -> tuple[list[tuple[int, float]], list[int]]:
        """Feed this frame's fingertips; returns (notes started, notes ended)."""
        touched: dict[int, float] = {}
        for touch in touches:
            key = self.key_at(touch.point)
            if key is not None:
                touched[key.note] = max(touched.get(key.note, 0.0), touch.speed)

        started: list[tuple[int, float]] = []
        for note, speed in touched.items():
            self._quiet_frames[note] = 0
            if not self.pressed.get(note):
                self.pressed[note] = True
                velocity = self.velocity_for(speed)
                self.velocities[note] = velocity
                started.append((note, velocity))

        ended: list[int] = []
        for note in list(self.pressed):
            if note in touched or not self.pressed[note]:
                continue
            # Let go only after a couple of empty frames: a fingertip wobbling
            # on a key edge would otherwise retrigger the note constantly.
            self._quiet_frames[note] = self._quiet_frames.get(note, 0) + 1
            if self._quiet_frames[note] >= RELEASE_FRAMES:
                self.pressed[note] = False
                self.velocities.pop(note, None)
                ended.append(note)

        return started, ended

    @property
    def sounding(self) -> list[int]:
        return sorted(note for note, down in self.pressed.items() if down)

    def release_all(self) -> list[int]:
        notes = self.sounding
        for note in notes:
            self.pressed[note] = False
        self.velocities.clear()
        return notes
