# SELD+KWS dataset acquisition

This repository provides the code for recording a multi-channel dataset for
doing both sound event localization (SELD) and Keyword Spotting (KWS).

As of now, the expected setup is made up of two (or four) speakers playing a keyword from
the Google Speech Commands dataset and, optionally, an additional sound event
from the DCASE 2016 Task 2 dataset. A microphone array (in this case the Auralis
recorder) with 6 microphones will record them. There is also a servo motor,
controlled by an Arduino Uno, that moves the array so that each keyword and
interference sound is recorded from several directions.

There are three commands:

1. `plan` writes a recording plan. It fixes every setup, angle, sample and
   label in advance, using a random seed
2. `record` runs the plan on the hardware
3. `check` verifies that each clip starts in the recording where its label says.

The codebase has been primarily tested on MacOS using a Macbook Air M4 laptop.

## Installation

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

On Linux, also install PortAudio (`apt install libportaudio2`).

## Configuration

All settings are in `config.json`. A new configuration file that defines the
following sections should be created for every dataset that is recorded.

| Section | Contents |
| --- | --- |
| `datasets` | paths to the GSC and DCASE *test* splits (`<label>/<clip>.wav`), relative to the config file |
| `recording` | sample rate (8000, 16000, 24000, 32000, 64000, 128000 Hz) and length of one recording |
| `experiment` | rooms, heights, distances, keyword directions, keyword classes, interference on/off |
| `timing` | time at the start and end of each recording where no clip may play |
| `selection` | the random seed |
| `hardware` | Arduino serial port, recorder address, speaker devices, playback rate, latency and volume |

`hardware.speakers.speaker_c_device` and `speaker_d_device` are optional: they
are needed only with `--four-speakers`.

The `unknown` class uses every GSC word that is not a target word.
The `silence` class plays no keyword, only the interference if enabled.

Volume control is optional and currently implemented for macOS only. It is
useful to make sure that all the speakers have the required volume level before
recording.

## Recording a dataset

To record a dataset the following procedure should be followed:

1. Set up the hardware
2. Create the plan
3. Record the dataset

### Set up the hardware

The main steps for setting up the hardware are:
- Flashing the firmware on the Arduino
- Mounting the speaker array so that speaker A sits at servo motor 0 angle
- Set the config.json file up with the correct information about the setup
- Make sure to compute the latency of the Speakers used (for standard Bluetooth
  speakers it should be around ~100-200 ms)

### Plan 

To generate the plan use the following command:

```bash
python -m recording_pipeline plan --config config.json --output dataset/recording_plan.json
```

### Record

To start the recording use the following command:

```bash
python -m recording_pipeline record --config config.json --plan dataset/recording_plan.json --dataset-dir dataset
```

By default each recording is downloaded from the recorder right after it is
taken. At high sample rates (e.g. 128000 Hz) the files are larger and the
download of each file can add a considerable overhead. To reduce this, there are
two options:
- `--download block` to download entire blocks after it has been recorded
- `--download none` to avoid downloading records completely 

```bash
python -m recording_pipeline record --config config.json --plan dataset/recording_plan.json --dataset-dir dataset --download block
```

### Four speakers

To use two additional speakers (positioned with a direction offset of 90 degrees
with respect to speaker A and B) use the following command:

```bash
python -m recording_pipeline record --config config.json --plan dataset/recording_plan.json --dataset-dir dataset --four-speakers
```

The usage of the additional two speakers is to reduce the amount of human
intervention needed across blocks. More specifically, speakers A/B record
one block and speakers C/D the next, so the speakers are moved once every two blocks.

### Check dataset

The dataset recordings onsets can also be checked using the following command:

```bash
python -m recording_pipeline check --dataset-dir dataset
```

The checker uses GCC-PHAT-beta (beta = 0.75) algorithm to check whether the
metadata offset is correct or not (within a given tolerance value).

The checker first tries a stricter detection (strong match). If that fails,
it retries with a lower detection threshold (weak match).
Both check require consensus from the majority of the microphones.

Initially the checker looks for the event onset in the 1s window around the
given onset. If that fails, it looks in the whole sample. 

There are three possible failures:
- `FAIL [TIMING ERROR]` means a strong match fell outside the tolerance.
- `FAIL [UNCERTAIN TIMING ERROR]` means a weak match fell outside the tolerance.
- `FAIL [UNDETECTED]` means neither search found a match. Another sound may
  have masked the clip, or the recording may have captured only part of it.

By default the tolerance value is 40 ms, but it can be tuned using
`--tolerance-ms`.

## Stopping and resuming

While a recording is in progress, press Ctrl-C once to stop after it and twice
to stop at once.

Run the same `record` command to resume. A device error stops the session.

A recording whose WAV is rejected (too short, or the wrong sample rate) stays on
the SD card. Wipe the card (`python -m recording_pipeline.auralis wipe`) before
resuming, and it is recorded again.

## Output

The output dataset folder will have the following structure.

```
dataset/
  recording_plan.json      copy of the plan
  recording_log.jsonl      log of sessions, takes and failures
  recordings/R00001.WAV    multichannel recording
  metadata/R00001.json     setup, directions and labelled events
```

## Geometry

Directions are in degrees, counterclockwise around the array. The servo only
turns 180°, so speaker A covers 0–180° and speaker B is always opposite.

Each block is recorded in two turns over the servo positions (the configured
DOAs in 0–180°):

1. **Forward** (servo 0° -> 180°): speaker A plays the keyword, at DOA = servo angle
2. **Reverse** (servo 180° -> 0°): the speakers are inverted and speaker B plays
   the keyword, at DOA = servo angle + 180°

Make sure that the two speakers sit at the same height in opposite directions,
otherwise the two sounds cannot be swapped to cover the whole 360° degree range.

With four speakers, C and D stand 90° from A and B. With the servo at 0:

| Speaker | DOA |
| --- | --- |
| A | 0° |
| C | 90° |
| B | 180° |
| D | 270° |

