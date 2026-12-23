"""singvoice song.mp3 --voice me.wav"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from . import dsp, pipeline as P

CONSENT = """
This tool makes a recording that sounds like a real person.

Use it only with your own voice, or the voice of someone who has agreed to this use, and only with songs you have
the right to adapt. Label the result as AI-generated when you share it. Never use it to deceive anyone.
"""


def parser():
    a = argparse.ArgumentParser(prog='singvoice', description='Replace the lead vocal of a song with your own voice, locally.')
    a.add_argument('song', type=Path, help='the song (any format ffmpeg reads)')
    a.add_argument('--voice', type=Path, required=True, help='10-30 s of clean speech or singing from the consenting person')
    a.add_argument('--out', type=Path, default=Path('output'), help='where results go (default: output/)')
    a.add_argument('--singers', type=int, default=1, help='number of lead singers, e.g. 2 for a duet')
    a.add_argument('--replace', default='A', help='which singer to replace in a duet: A is the lowest voice, B the next')
    a.add_argument('--semitones', type=int, default=0, help='shift your vocal, usually by -12 or 12 (default 0: original key)')
    a.add_argument('--steps', type=int, default=30, help='diffusion steps: 10 for a quick draft, 30-50 for quality')
    a.add_argument('--vocal-db', type=float, default=0.0, help='raise or lower your vocal in the mix')
    a.add_argument('--preview', type=float, metavar='SECONDS', help='only process the first SECONDS of the song')
    a.add_argument('--check-pitch', action='store_true', help='measure how closely the result follows the melody')
    a.add_argument('--i-have-consent', action='store_true', help='confirm the consent and rights statement without being asked')
    return a


def main(argv=None):
    o = parser().parse_args(argv)
    if not 1 <= o.singers <= 4:
        sys.exit('--singers must be between 1 and 4')
    who = ord(o.replace.upper()) - 65 if len(o.replace) == 1 else -1
    if not 0 <= who < o.singers:
        sys.exit(f'--replace must be a letter from A to {chr(64 + o.singers)}')
    for f in (o.song, o.voice):
        if not f.is_file():
            sys.exit(f'file not found: {f}')
    if not shutil.which('ffmpeg'):
        sys.exit('ffmpeg is not installed')
    print(CONSENT)
    if not o.i_have_consent:
        if not sys.stdin.isatty() or input('Type "yes" if this describes your use: ').strip().lower() != 'yes':
            sys.exit('Stopped: consent not confirmed (use --i-have-consent in scripts).')
    slug = re.sub(r'[^a-z0-9]+', '-', o.song.stem.lower()).strip('-') or 'song'
    if o.preview:
        slug += f'-{o.preview:g}s'
    out = o.out / slug
    work = out / 'work'
    work.mkdir(parents=True, exist_ok=True)
    say = lambda i, t: print(f'[{i}/5] {t}', flush=True)

    # a re-run reuses finished stages, but never with a different input
    ident = {k: [str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns] for k, f in (('song', o.song), ('voice', o.voice))}
    idf = work / 'inputs.json'
    old = json.loads(idf.read_text()) if idf.exists() else ident
    if old.get('song') != ident['song']:
        sys.exit(f'{out} was made from a different song file. Choose another --out or delete that folder.')
    if old.get('voice') != ident['voice']:
        print('new voice recording: converting again')
        for p in [work / 'voice.wav', *work.glob('converted_*.wav')]:
            p.unlink(missing_ok=True)
        for p in work.glob('chunks_s*'):
            shutil.rmtree(p)
    idf.write_text(json.dumps(ident))

    say(1, 'reading the song and your voice')
    P.to_wav(o.song, work / 'song.wav', 2, o.preview)
    P.to_wav(o.voice, work / 'voice.wav', 1, 30)
    say(2, 'separating vocals, backing vocals and instruments (slow: minutes)')
    P.separate(work, work / 'song.wav', P.SEP_MODEL, ('vocals.wav', 'instrumental.wav'))
    P.separate(work, work / 'vocals.wav', P.KARAOKE_MODEL, ('lead.wav', 'backing.wav'))
    mask, parts = None, None
    if o.singers > 1:
        say(3, 'working out who sings when')
        t, l, pitch = P.find_singers(work, o.singers)
        mask, parts = dsp.singer_mask(t, l, who, P.read(work / 'lead.wav').mean(1))
        for i, hz in enumerate(pitch):
            print(f'      singer {chr(65 + i)}: median pitch {hz:.0f} Hz' + ('  <- you' if i == who else ''))
        for a, b, v in parts:
            print(f'      {a:6.1f} - {b:6.1f} s  {"you" if v else "original"}')
    else:
        say(3, 'one lead singer: replacing the whole lead vocal')
    say(4, f'converting the lead vocal to your voice ({o.steps} steps; slow)')
    conv = P.convert(work, o.steps, o.semitones)
    say(5, 'mixing and mastering')
    rep = P.mix(work, out, conv, mask, o.vocal_db)
    if o.check_pitch:
        rep['pitch'] = P.pitch_check(work, conv)
    rep['settings'] = dict(steps=o.steps, semitones=o.semitones, singers=o.singers, replaced=o.replace.upper(), ai_generated_voice=True)
    (out / 'report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print(f'done: {out / "cover.mp3"} and {out / "cover.wav"}')


if __name__ == '__main__':
    main()
