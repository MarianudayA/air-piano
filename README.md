# Air Piano

A two-octave keyboard along the bottom of the frame. Reach a fingertip into a
key and it sounds; all ten fingers work, so chords do too.

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/air-piano.git
cd air-piano
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py hand_landmarker.task
python c03_air_piano/air_piano.py
```

Tests: `pip install pytest && pytest -q`

## About

    python c03_air_piano/air_piano.py
    python c03_air_piano/air_piano.py --demo          # no camera, writes a WAV

Press harder — move your finger down faster — and the note is louder, the way
a weighted key responds. The sound is synthesised from scratch: no samples, no
soundfont, just oscillators and envelopes.

Keys:  q / ESC quit  |  w waveform  |  [ ] transpose an octave  |  m mute
       |  h hide overlay  |  d debug

## The interface

<img src="c03_air_piano/output/ui.png" width="640" alt="Creative project 3 — Air Piano on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## Run

```
python c03_air_piano/air_piano.py
```

<details><summary>Options</summary>

```
usage: air_piano.py [-h] [--camera CAMERA] [--width WIDTH] [--height HEIGHT]
                    [--octaves OCTAVES] [--start-note START_NOTE]
                    [--waveform {sine,saw,square,triangle,soft}] [--fingers N]
                    [--demo] [--out OUT] [--debug] [--selftest N]
                    [--shot PATH]

Play a piano in the air

options:
  -h, --help            show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --octaves OCTAVES
  --start-note START_NOTE
                        MIDI note of the lowest key
  --waveform {sine,saw,square,triangle,soft}
  --fingers N           how many fingertips per hand can play, 1-5
  --demo                play a scripted piece without a camera and write a WAV
  --out OUT             where the demo WAV goes
  --debug
  --selftest N
  --shot PATH           save one composed frame, overlay included, to PATH and
                        exit
```

</details>

## Files

| File | Role |
| --- | --- |
| `air_piano.py` | Creative project 3 — Air Piano |
| `keyboard.py` | Keyboard geometry and press detection |

## License

MIT — see [LICENSE](LICENSE).
