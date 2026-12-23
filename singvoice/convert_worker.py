"""Runs inside third_party/seed-vc: converts every chunk with the models loaded once.

    python convert_worker.py <chunks_dir> <voice.wav> <out_dir> <diffusion_steps> <semitones>

Whole songs exhaust GPU memory on a 16 GB machine; ~30 s chunks do not. A chunk that already has an output is
skipped, so an interrupted run resumes where it stopped."""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path


def main():
    chunks, voice, out, steps, semis = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    sys.path.insert(0, os.getcwd())                                       # the seed-vc checkout
    import inference
    import torch
    load, models = inference.load_models, []

    def load_once(args):
        if not models:
            models.append(load(args))
        return models[0]
    inference.load_models = load_once
    out.mkdir(parents=True, exist_ok=True)
    todo = sorted(chunks.glob('c*.wav'))
    for i, src in enumerate(todo, 1):
        dst = out / src.name
        if dst.exists():
            continue
        with tempfile.TemporaryDirectory() as tmp:
            inference.main(argparse.Namespace(
                source=str(src), target=voice, output=tmp, diffusion_steps=steps, length_adjust=1.0, inference_cfg_rate=0.7,
                f0_condition=True, auto_f0_adjust=False, semi_tone_shift=semis, checkpoint=None, config=None, fp16=False))
            got = list(Path(tmp).glob('*.wav'))
            if len(got) != 1:
                raise SystemExit(f'{src.name}: expected one output file, got {len(got)}')
            part = dst.with_suffix('.part')
            shutil.move(str(got[0]), part)
            part.rename(dst)                                              # only complete chunks ever count as done
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        print(f'converted {i}/{len(todo)}', flush=True)


if __name__ == '__main__':
    main()
