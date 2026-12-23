# Sing in My Voice

**Give it a song and 30 seconds of your voice. Get back the same song, sung by you.**

It keeps the original melody, timing and backing track, and replaces only the lead vocal. Everything runs on your own computer: no account, no API key, nothing uploaded.

```bash
singvoice song.mp3 --voice me.wav
```

It handles duets too. It works out who sings when, and you replace just one of the singers.

> **Your voice, or a voice you have permission to use.** The tool asks you to confirm this before every run. Please label what you share as AI-generated. Requests to add celebrity voices will be closed.

## Install

You need Python 3.11, git, ffmpeg and about 10 GB of free disk space. An Apple Silicon Mac or an NVIDIA GPU is strongly recommended.

```bash
git clone https://github.com/nishadh-a/sing-in-my-voice.git
cd sing-in-my-voice
./setup.sh
```

The setup creates two private Python environments and downloads [Seed-VC](https://github.com/Plachtaa/seed-vc) at a fixed version. The AI models download on first use.

## Your first song

1. **Record yourself** for 10 to 30 seconds. Speaking is fine. Use a quiet room, no music and no echo.
2. **Try 45 seconds first:**
   ```bash
   .venv/bin/singvoice song.mp3 --voice me.wav --preview 45
   ```
3. **Listen** to `output/song-45s/cover.mp3`. If you like it, run it again without `--preview`.

If a run is interrupted, use the same command again. Finished steps and finished parts of the vocal are kept.

## Duets

```bash
.venv/bin/singvoice duet.mp3 --voice me.wav --singers 2 --replace A
```

Singer A is the lowest voice and B the next. The tool prints a timeline so you can check it:

```text
singer A: median pitch 165 Hz  <- you
singer B: median pitch 294 Hz
   0.0 -   41.2 s  you
  41.2 -   78.6 s  original
```

Voices with a similar pitch are harder to tell apart. If the timeline looks wrong, try the other letter or a longer preview.

## Options

| Option | What it does |
|---|---|
| `--preview 45` | Only the first 45 seconds |
| `--steps 10` | Faster draft. The default is 30; more is slower and sometimes cleaner |
| `--semitones -12` | Sing an octave lower. Use `12` for an octave higher |
| `--vocal-db 1.5` | Make your voice louder in the mix |
| `--singers 2 --replace B` | Replace only one singer |
| `--check-pitch` | Measure how closely the result follows the melody |
| `--i-have-consent` | Skip the question, for scripts |

## How it works

```mermaid
flowchart LR
    S[Song] --> V[Vocals]
    S --> I[Instruments]
    V --> L[Lead vocal]
    V --> B[Backing vocals]
    L --> D{Duet?}
    D -->|who sings when| C[Convert to your voice]
    Y[Your recording] --> C
    C --> M[Mix and master]
    I --> M
    B --> M
    M --> R[cover.wav and cover.mp3]
```

The models do the hard part. This project makes them work together on a full song on a normal computer:

- **Long songs fit in memory.** The vocal is split about every 30 seconds, always at a quiet moment, and joined again with matched cross-fades.
- **The mix stays balanced.** Separation changes levels, so the original gains are solved for and restored.
- **Singer changes happen in the breaths,** not in the middle of a word.
- **Apple Silicon works.** A small patch fixes two Seed-VC problems on Mac GPUs.

## Troubleshooting

- **It sounds robotic or watery:** use a cleaner recording, then try `--steps 50`. Heavy reverb on the original vocal also causes this.
- **It sounds strained:** the song is outside your range. Try `--semitones -12` or `12`.
- **Out of memory:** close other apps that use the GPU and run the same command again.
- **You hear the original singer faintly:** some songs do not separate cleanly. There is no complete fix.

## Rights and consent

You need permission for the voice, and usually for the song as well: a private experiment and a public release are different things in law. No songs, voices or models are included in this repository.

## Credits

[Seed-VC](https://github.com/Plachtaa/seed-vc) (voice conversion), [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) with BS-Roformer and Mel-Band Roformer (separation), [Resemblyzer](https://github.com/resemble-ai/Resemblyzer) (telling singers apart), and FFmpeg.

## Licence

[GPL-3.0](LICENSE), because it builds on Seed-VC. Models have their own licences.
