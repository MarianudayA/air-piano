"""Tests for the synthesiser.

All of this runs on `SynthCore`, which never touches a sound card -- so the
audio can be checked the way any other numeric output would be: measure the
frequency that came out, look at where the envelope starts and ends, count the
voices.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.audio import (SAMPLE_RATE, WAVEFORMS, Envelope, SynthCore,  # noqa: E402
                          is_black_key, midi_to_frequency, note_name, write_wav)

A4 = 69
C4 = 60


def dominant_frequency(samples: np.ndarray, rate: int = SAMPLE_RATE) -> float:
    windowed = samples * np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(windowed))
    return float(np.fft.rfftfreq(len(samples), 1 / rate)[int(np.argmax(spectrum))])


# -- note maths ----------------------------------------------------------
def test_a4_is_440_hertz():
    assert midi_to_frequency(A4) == pytest.approx(440.0)


def test_an_octave_doubles_the_frequency():
    assert midi_to_frequency(A4 + 12) == pytest.approx(880.0)
    assert midi_to_frequency(A4 - 12) == pytest.approx(220.0)


def test_note_names_read_correctly():
    assert note_name(60) == "C4"
    assert note_name(69) == "A4"
    assert note_name(61) == "C#4"


def test_black_keys_are_the_sharps():
    assert [n for n in range(60, 72) if is_black_key(n)] == [61, 63, 66, 68, 70]


# -- what comes out ------------------------------------------------------
def test_a_note_plays_at_the_right_pitch():
    core = SynthCore(voices=1, waveform="sine")
    core.note_on(A4)
    audio = core.render_seconds(0.5)
    assert dominant_frequency(audio) == pytest.approx(440.0, abs=3.0)


def test_a_higher_note_is_a_higher_pitch():
    def pitch(note):
        core = SynthCore(voices=1, waveform="sine")
        core.note_on(note)
        return dominant_frequency(core.render_seconds(0.4))

    assert pitch(C4 + 12) > pitch(C4)


def test_silence_before_any_note():
    core = SynthCore()
    assert np.abs(core.render_seconds(0.1)).max() == 0.0


def test_a_note_starts_quietly_rather_than_snapping_on():
    """A step in the waveform is a click -- every frequency at once."""
    core = SynthCore(voices=1, envelope=Envelope(attack=0.02))
    core.note_on(C4, 1.0)
    audio = core.render(256)
    assert abs(audio[0]) < 0.02
    assert np.abs(audio).max() > abs(audio[0])


def test_a_released_note_fades_to_silence():
    core = SynthCore(voices=1, envelope=Envelope(release=0.1))
    core.note_on(C4)
    core.render_seconds(0.3)
    core.note_off(C4)
    tail = core.render_seconds(0.5)
    assert np.abs(tail[-200:]).max() < 1e-4


def test_the_voice_is_freed_after_it_finishes():
    core = SynthCore(voices=2, envelope=Envelope(release=0.05))
    core.note_on(C4)
    core.render_seconds(0.2)
    core.note_off(C4)
    core.render_seconds(0.4)
    assert core.sounding == 0


@pytest.mark.parametrize("waveform", WAVEFORMS)
def test_every_waveform_produces_bounded_audio(waveform):
    core = SynthCore(voices=3, waveform=waveform)
    for note in (60, 64, 67):
        core.note_on(note)
    audio = core.render_seconds(0.4)
    assert np.isfinite(audio).all()
    assert np.abs(audio).max() <= 1.0


# -- polyphony -----------------------------------------------------------
def test_a_chord_uses_one_voice_per_note():
    core = SynthCore(voices=8)
    for note in (60, 64, 67):
        core.note_on(note)
    core.render(256)
    assert core.sounding == 3
    assert core.active_notes == [60, 64, 67]


def test_pressing_the_same_note_again_does_not_stack_voices():
    core = SynthCore(voices=8)
    for _ in range(5):
        core.note_on(C4)
        core.render(256)
    assert core.sounding == 1


def test_running_out_of_voices_steals_instead_of_failing():
    core = SynthCore(voices=3)
    for note in range(60, 68):
        core.note_on(note)
        core.render(128)
    assert core.sounding <= 3
    assert np.isfinite(core.render(256)).all()


def test_releasing_one_note_leaves_the_others_playing():
    core = SynthCore(voices=8, envelope=Envelope(release=0.02))
    for note in (60, 64, 67):
        core.note_on(note)
    core.render(256)
    core.note_off(64)
    core.render_seconds(0.2)
    assert core.active_notes == [60, 67]


def test_all_off_releases_everything():
    core = SynthCore(voices=8, envelope=Envelope(release=0.02))
    for note in (60, 64, 67):
        core.note_on(note)
    core.render(256)
    core.all_off()
    core.render_seconds(0.3)
    assert core.sounding == 0


def test_louder_velocity_is_louder():
    def peak(velocity):
        core = SynthCore(voices=1)
        core.note_on(C4, velocity)
        return float(np.abs(core.render_seconds(0.3)).max())

    assert peak(1.0) > peak(0.3)


def test_a_pile_of_notes_does_not_clip():
    """Ten notes at once must saturate smoothly, not wrap into distortion."""
    core = SynthCore(voices=12)
    for note in range(60, 70):
        core.note_on(note, 1.0)
    audio = core.render_seconds(0.4)
    assert np.abs(audio).max() < 1.0


# -- block behaviour -----------------------------------------------------
def test_render_returns_the_requested_size_and_type():
    core = SynthCore()
    block = core.render(512)
    assert block.shape == (512,)
    assert block.dtype == np.float32


def test_audio_is_continuous_across_block_boundaries():
    """A phase reset between blocks would be an audible click every 5 ms."""
    core = SynthCore(voices=1, waveform="sine",
                     envelope=Envelope(attack=0.001, decay=0.001, sustain=1.0))
    core.note_on(C4, 1.0)
    core.render_seconds(0.2)
    joined = np.concatenate([core.render(256) for _ in range(4)])
    jumps = np.abs(np.diff(joined))
    assert jumps.max() < 0.05, "no sample-to-sample step should stand out"


# -- files ---------------------------------------------------------------
def test_wav_round_trips(tmp_path):
    core = SynthCore(voices=3)
    for note in (60, 64, 67):
        core.note_on(note)
    audio = core.render_seconds(0.5)

    path = write_wav(tmp_path / "chord.wav", audio)
    with wave.open(str(path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == SAMPLE_RATE
        assert handle.getnframes() == len(audio)


def test_wav_preserves_the_pitch(tmp_path):
    core = SynthCore(voices=1, waveform="sine")
    core.note_on(A4)
    path = write_wav(tmp_path / "a440.wav", core.render_seconds(0.5))

    with wave.open(str(path), "rb") as handle:
        raw = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    assert dominant_frequency(raw.astype(np.float32) / 32767.0) == pytest.approx(
        440.0, abs=3.0)
