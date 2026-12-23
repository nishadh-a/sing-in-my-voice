"""The stages. Each writes files into the project folder and is skipped when its output already exists."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from . import dsp

ROOT = Path(__file__).resolve().parents[1]
SEP_MODEL = 'model_bs_roformer_ep_317_sdr_12.9755.ckpt'                  # vocals / instrumental
KARAOKE_MODEL = 'mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt'  # lead / backing vocals
PAD = dsp.SR // 4


def run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], **kw)
    if r.returncode:
        raise SystemExit(f'step failed (exit {r.returncode}): {Path(str(cmd[0])).name} {cmd[1] if len(cmd) > 1 else ""}')
    return r


def tool(env, default):
    p = Path(os.environ.get(env) or default)
    if not p.exists():
        raise SystemExit(f'{p} not found. Run ./setup.sh first, or set {env}.')
    return p


def read(p):
    return sf.read(str(p), dtype='float32')[0]


def write(p, x):
    tmp = p.with_name('.' + p.name)
    sf.write(str(tmp), x, dsp.SR, subtype='FLOAT', format='WAV')
    tmp.rename(p)


def to_wav(src, dst, channels, max_s=None):
    if not dst.exists():
        cut = ['-t', max_s] if max_s else []
        run(['ffmpeg', '-v', 'error', '-y', '-i', src, *cut, '-vn', '-map_metadata', '-1', '-ar', dsp.SR, '-ac', channels, '-c:a', 'pcm_s16le', dst])


def separate(work, src, model, names):
    """names: (file for the Vocals stem, file for the Instrumental stem)"""
    if all((work / n).exists() for n in names):
        return
    exe = tool('AUDIO_SEPARATOR', ROOT / '.venv-sep/bin/audio-separator')
    models = Path(os.environ.get('AUDIO_SEPARATOR_MODELS') or ROOT / 'models')
    tmp = work / f'sep_{names[0].split(".")[0]}'
    run([exe, src, '-m', model, '--model_file_dir', models, '--output_dir', tmp, '--output_format', 'WAV'])
    for tag, name in zip(('Vocals', 'Instrumental'), names):
        hits = sorted(p for p in tmp.glob('*.wav') if p.stem.rfind(f'({tag})') > p.stem.rfind('(Instrumental)' if tag == 'Vocals' else '(Vocals)'))
        if not hits:
            raise SystemExit(f'separation produced no {tag} stem in {tmp}')
        hits[-1].rename(work / name)


def find_singers(work, n):
    """label 1.6 s windows of the lead vocal by who is singing. Returns (times, labels, {label: median pitch})"""
    out = work / f'singers_{n}.json'
    if not out.exists():
        import librosa
        from resemblyzer import VoiceEncoder
        from sklearn.cluster import KMeans
        y = librosa.load(str(work / 'lead.wav'), sr=16000, mono=True)[0]
        enc, win, hop, T, E = VoiceEncoder('cpu', verbose=False), 25600, 6400, [], []
        for s in range(0, len(y) - win, hop):
            seg = y[s:s + win]
            if 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9) > -38:
                E.append(enc.embed_utterance(seg))
                T.append(s / 16000)
        if len(T) < n:
            raise SystemExit('not enough singing in the lead vocal to tell singers apart')
        lab = KMeans(n, n_init=10, random_state=0).fit(np.array(E)).labels_
        f0 = librosa.pyin(y, fmin=65, fmax=900, sr=16000, frame_length=1024, hop_length=320)[0]
        pitch = {}
        for k in range(n):
            f = np.concatenate([f0[int(t * 50):int((t + 1.6) * 50)] for t, l in zip(T, lab) if l == k])
            pitch[k] = float(np.nanmedian(f)) if np.isfinite(f).any() else 0.0
        order = sorted(pitch, key=pitch.get)                              # A = lowest voice, B = next, ...
        rank = {k: i for i, k in enumerate(order)}
        out.write_text(json.dumps(dict(times=T, labels=[rank[int(l)] for l in lab], pitch_hz=[round(pitch[k], 1) for k in order])))
    d = json.loads(out.read_text())
    return d['times'], d['labels'], d['pitch_hz']


def convert(work, steps, semitones):
    tag = f's{steps}_t{semitones:+d}'
    dst = work / f'converted_{tag}.wav'
    if dst.exists():
        return dst
    seed = Path(os.environ.get('SEED_VC') or ROOT / 'third_party/seed-vc').resolve()
    if not (seed / 'inference.py').exists():
        raise SystemExit(f'Seed-VC not found at {seed}. Run ./setup.sh first, or set SEED_VC.')
    lead = read(work / 'lead.wav').mean(1)
    cuts = dsp.quiet_cuts(lead)
    chunks, out = work / 'chunks', work / f'chunks_{tag}'
    chunks.mkdir(exist_ok=True)
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        sf.write(str(chunks / f'c{i:03d}.wav'), lead[max(0, a - PAD):min(len(lead), b + PAD)], dsp.SR)
    env = dict(os.environ, HF_HUB_DISABLE_IMPLICIT_TOKEN='1')               # public models: never send a stored token
    run([sys.executable, Path(__file__).with_name('convert_worker.py').resolve(), chunks.resolve(), (work / 'voice.wav').resolve(), out.resolve(), steps, semitones], cwd=seed, env=env)
    parts = []
    for i in range(len(cuts) - 1):
        x, sr = sf.read(str(out / f'c{i:03d}.wav'), dtype='float32')
        x = x.mean(1) if x.ndim == 2 else x
        if sr != dsp.SR:
            import librosa
            x = librosa.resample(x, orig_sr=sr, target_sr=dsp.SR)
        parts.append(x)
    write(dst, dsp.crossfade_assemble(parts, cuts, PAD))
    return dst


def mix(work, out, converted, mask=None, vocal_db=0.0, name='cover'):
    song, inst, voc, lead, back = (read(work / f) for f in ('song.wav', 'instrumental.wav', 'vocals.wav', 'lead.wav', 'backing.wav'))
    n = min(map(len, (song, inst, voc, lead, back)))
    (gi, gv), res = dsp.fit_gains(song, [inst, voc])
    (gl, gb), _ = dsp.fit_gains(voc, [lead, back])
    lead = lead[:n] * gv * gl
    new = np.pad(read(converted), (0, n))[:n]
    new = new * dsp.level_match(new, lead.mean(1)) * 10 ** (vocal_db / 20)
    new = np.stack([new, new], 1)
    if mask is not None:
        new = new * mask[:n, None] + lead * (1 - mask[:n, None])
    out.mkdir(parents=True, exist_ok=True)
    raw = work / f'{name}_raw.wav'
    write(raw, (inst[:n] * gi + back[:n] * gv * gb + new).astype(np.float32))
    master(raw, out / name)
    return dict(separation_residual_db=round(res, 1))


def master(raw, base, lufs=-14.0, peak=-1.5):
    """two-pass loudness normalisation, then a 24-bit WAV and a 320 kbps MP3 without metadata"""
    spec = f'loudnorm=I={lufs}:TP={peak}:LRA=11'
    r = run(['ffmpeg', '-hide_banner', '-i', raw, '-af', spec + ':print_format=json', '-f', 'null', '-'], capture_output=True, text=True)
    m = json.loads(r.stderr[r.stderr.rindex('{'):r.stderr.rindex('}') + 1])
    af = (f"{spec}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
          f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    run(['ffmpeg', '-v', 'error', '-y', '-i', raw, '-af', af, '-ar', dsp.SR, '-c:a', 'pcm_s24le', f'{base}.wav'])
    run(['ffmpeg', '-v', 'error', '-y', '-i', f'{base}.wav', '-map_metadata', '-1', '-c:a', 'libmp3lame', '-b:a', '320k', f'{base}.mp3'])


def pitch_check(work, converted):
    import librosa
    f = lambda p: librosa.pyin(librosa.load(str(p), sr=16000, mono=True)[0], fmin=65, fmax=900, sr=16000, frame_length=1024, hop_length=320)[0]
    return dsp.pitch_report(f(work / 'lead.wav'), f(converted))
