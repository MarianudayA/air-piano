"""Creative project 3 -- Air Piano.

A two-octave keyboard along the bottom of the frame. Reach a fingertip into a
key and it sounds; all ten fingers work, so chords do too.

    python c03_air_piano/air_piano.py
    python c03_air_piano/air_piano.py --demo          # no camera, writes a WAV

Press harder -- move your finger down faster -- and the note is louder, the way
a weighted key responds. The sound is synthesised from scratch: no samples, no
soundfont, just oscillators and envelopes.

Keys:  q / ESC quit  |  w waveform  |  [ ] transpose an octave  |  m mute
       |  h hide overlay  |  d debug
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from keyboard import Keyboard, Touch  # noqa: E402

from common.audio import (SOFT, WAVEFORMS, Envelope, Synth, SynthCore,  # noqa: E402
                          note_name, write_wav)
from common.camera import CameraStream  # noqa: E402
from common.hands import TIPS, HandTracker  # noqa: E402
from common.hud import (AMBER, FpsMeter, GREEN, GREY, WHITE, lines, panel, save_shot,  # noqa: E402
                        status_bar, text)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

WHITE_KEY = (238, 238, 238)
BLACK_KEY = (28, 28, 30)
LIT = (120, 230, 255)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Play a piano in the air")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--octaves", type=int, default=2)
    ap.add_argument("--start-note", type=int, default=48, help="MIDI note of the lowest key")
    ap.add_argument("--waveform", default=SOFT, choices=WAVEFORMS)
    ap.add_argument("--fingers", type=int, default=5, metavar="N",
                    help="how many fingertips per hand can play, 1-5")
    ap.add_argument("--demo", action="store_true",
                    help="play a scripted piece without a camera and write a WAV")
    ap.add_argument("--out", help="where the demo WAV goes")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def draw_keyboard(frame, keyboard: Keyboard, now: float) -> None:
    """White keys first, then black on top, then the lights."""
    for key in sorted(keyboard.keys, key=lambda k: k.black):
        lit = keyboard.pressed.get(key.note, False)
        if key.black:
            base = LIT if lit else BLACK_KEY
            cv2.rectangle(frame, (key.x, key.y), (key.x + key.w, key.y + key.h),
                          base, -1)
            cv2.rectangle(frame, (key.x, key.y), (key.x + key.w, key.y + key.h),
                          (10, 10, 10), 1)
        else:
            base = LIT if lit else WHITE_KEY
            cv2.rectangle(frame, (key.x, key.y), (key.x + key.w, key.y + key.h),
                          base, -1)
            cv2.rectangle(frame, (key.x, key.y), (key.x + key.w, key.y + key.h),
                          (90, 90, 90), 1)
            text(frame, key.name, (key.x + 6, key.y + key.h - 10), 0.42,
                 (60, 60, 60), 1, shadow=False)

    cv2.line(frame, (0, keyboard.top), (keyboard.width, keyboard.top),
             (200, 200, 200), 2)


def demo_score() -> list[tuple[float, int, float]]:
    """A short scripted piece: (start seconds, midi note, hold seconds)."""
    melody = [60, 62, 64, 65, 67, 65, 64, 62]
    score = [(i * 0.32, note, 0.3) for i, note in enumerate(melody)]
    # A chord underneath, to prove the polyphony works.
    score += [(0.0, 48, 1.3), (0.0, 52, 1.3), (0.0, 55, 1.3)]
    score += [(1.4, 53, 1.2), (1.4, 57, 1.2), (1.4, 60, 1.2)]
    score += [(2.7, 48, 1.6), (2.7, 55, 1.6), (2.7, 64, 1.6), (2.7, 67, 1.6)]
    return score


def run_demo(args) -> int:
    """Render the scripted piece offline and write it to a WAV."""
    core = SynthCore(voices=12, waveform=args.waveform,
                     envelope=Envelope(attack=0.008, decay=0.18,
                                       sustain=0.55, release=0.4))
    score = demo_score()
    end = max(start + hold for start, _, hold in score) + 1.0

    block = 256
    blocks = int(end * core.sample_rate / block)
    pending_on = sorted(score, key=lambda item: item[0])
    pending_off = sorted(((start + hold, note) for start, note, hold in score))
    chunks = []

    for index in range(blocks):
        now = index * block / core.sample_rate
        while pending_on and pending_on[0][0] <= now:
            _, note, _ = pending_on.pop(0)
            core.note_on(note, 0.85)
        while pending_off and pending_off[0][0] <= now:
            _, note = pending_off.pop(0)
            core.note_off(note)
        chunks.append(core.render(block))

    audio = np.concatenate(chunks)
    out = Path(args.out) if args.out else OUTPUT_DIR / "air-piano-demo.wav"
    write_wav(out, audio, core.sample_rate)
    print(f"rendered {len(audio) / core.sample_rate:.1f}s of {args.waveform} "
          f"({len(score)} notes, peak {np.abs(audio).max():.2f}) -> {out}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.demo:
        return run_demo(args)

    fingers = int(np.clip(args.fingers, 1, 5))
    tips = TIPS[:fingers] if fingers < 5 else TIPS
    core = SynthCore(voices=12, waveform=args.waveform,
                     envelope=Envelope(attack=0.008, decay=0.18,
                                       sustain=0.55, release=0.4))
    show_overlay = True
    debug = args.debug
    muted = False
    transpose = 0
    waveform_index = WAVEFORMS.index(args.waveform)
    fps_meter = FpsMeter()
    keyboard = None
    previous_tips: dict[tuple[int, int], np.ndarray] = {}
    last_time = time.time()
    recent: list[str] = []

    synth = Synth(core)
    try:
        synth.start()
        audio_ok = True
    except Exception as exc:                    # no sound card, still playable
        print(f"audio unavailable ({exc}); running silently")
        audio_ok = False

    try:
        with CameraStream(args.camera, args.width, args.height) as cam, \
                HandTracker(max_hands=2) as tracker:
            window = "Air Piano"
            if not args.selftest:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window, 1120, 630)

            rendered = 0
            while True:
                frame = cam.read()
                if frame is None:
                    continue
                h, w = frame.shape[:2]
                if keyboard is None:
                    # Stop above the 36 px status bar, which would hide the key names.
                    keyboard = Keyboard(w, h - 36, start_note=args.start_note,
                                        octaves=args.octaves)

                now = time.time()
                dt = min(0.1, max(1e-3, now - last_time))
                last_time = now
                fps = fps_meter.tick()

                hands = tracker.process(frame)

                touches: list[Touch] = []
                seen: set[tuple[int, int]] = set()
                for slot, hand in enumerate(hands[:2]):
                    for tip in tips:
                        key = (slot, tip)
                        seen.add(key)
                        point = hand.pts[tip].astype(np.float32)
                        last = previous_tips.get(key)
                        # Only downward motion counts as striking force.
                        speed = 0.0 if last is None else max(0.0, (point[1] - last[1]) / dt)
                        previous_tips[key] = point
                        touches.append(Touch(point=point, speed=speed))
                for stale in set(previous_tips) - seen:
                    del previous_tips[stale]

                started, ended = keyboard.update(touches)
                for note, velocity in started:
                    if not muted:
                        core.note_on(note + transpose, velocity)
                    recent.append(f"{note_name(note + transpose)} {velocity:.2f}")
                    del recent[:-6]
                for note in ended:
                    core.note_off(note + transpose)

                # -- draw ------------------------------------------------
                cv2.convertScaleAbs(frame, dst=frame, alpha=0.55)
                draw_keyboard(frame, keyboard, now)

                for touch in touches:
                    x, y = int(touch.point[0]), int(touch.point[1])
                    over = keyboard.key_at(touch.point) is not None
                    cv2.circle(frame, (x, y), 9, LIT if over else (170, 170, 170),
                               2, cv2.LINE_AA)

                if show_overlay:
                    panel(frame, 0, 0, 330, 74, alpha=0.45)
                    playing = keyboard.sounding
                    label = " ".join(note_name(n + transpose) for n in playing[:6])
                    text(frame, label or "-", (16, 42), 0.9,
                         GREEN if playing else GREY, 2)
                    text(frame, f"{WAVEFORMS[waveform_index]}"
                               f"{'   MUTED' if muted else ''}"
                               f"{'' if audio_ok else '   no audio device'}",
                         (16, 66), 0.45, AMBER if muted or not audio_ok else GREY)
                    if not touches:
                        s = "raise a hand, then dip a fingertip into a key"
                        tw = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 1)[0][0]
                        text(frame, s, ((w - tw) // 2, keyboard.top // 2), 0.9, WHITE)
                    if recent:
                        lines(frame, recent, x=w - 200, y=40, scale=0.45,
                              line_h=18, color=GREY)
                    if debug:
                        lines(frame, [
                            f"voices    {core.sounding}",
                            f"touches   {len(touches)}",
                            f"transpose {transpose:+d}",
                            f"underruns {synth.underruns}",
                        ], x=w - 220, y=h - 190, scale=0.45, line_h=18, color=GREY)
                    status_bar(frame, fps, "w waveform   [ ] octave   m mute   h overlay")

                rendered += 1
                if args.selftest:
                    if rendered >= args.selftest:
                        print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                              f"keys={len(keyboard.keys)}, touches={len(touches)}, "
                              f"sounding={core.sounding}, audio={audio_ok}")
                        if args.shot:
                            save_shot(args.shot, frame)
                        break
                    continue

                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("w"):
                    waveform_index = (waveform_index + 1) % len(WAVEFORMS)
                    core.waveform = WAVEFORMS[waveform_index]
                if key == ord("["):
                    transpose -= 12
                    core.all_off()
                if key == ord("]"):
                    transpose += 12
                    core.all_off()
                if key == ord("m"):
                    muted = not muted
                    if muted:
                        core.all_off()
                if key == ord("h"):
                    show_overlay = not show_overlay
                if key == ord("d"):
                    debug = not debug
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        synth.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
