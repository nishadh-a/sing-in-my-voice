import json
import numpy as np
import pytest
import soundfile as sf
from singvoice import cli, pipeline


@pytest.fixture
def files(tmp_path):
    r = np.random.default_rng(1)
    for n in ('My Song', 'me'):
        sf.write(tmp_path / f'{n}.wav', 0.1 * r.standard_normal((44100 * 3, 2)), 44100)
    return tmp_path


def test_nothing_runs_without_consent(files, monkeypatch):
    monkeypatch.setattr(pipeline, 'to_wav', lambda *a: pytest.fail('started without consent'))
    with pytest.raises(SystemExit, match='consent'):
        cli.main([str(files / 'My Song.wav'), '--voice', str(files / 'me.wav'), '--out', str(files / 'o')])
    assert not (files / 'o').exists()


@pytest.mark.parametrize('extra', [['--replace', 'B'], ['--singers', '9'], ['--replace', '?']])
def test_bad_singer_choices_are_refused(files, extra):
    with pytest.raises(SystemExit, match='--'):
        cli.main([str(files / 'My Song.wav'), '--voice', str(files / 'me.wav'), '--i-have-consent', *extra])


def test_whole_run_with_fake_models(files, monkeypatch):
    """everything but the two neural models is real: decoding, gains, mix, mastering, report"""
    def separate(work, src, model, names):
        x = pipeline.read(src)
        for n, g in zip(names, (0.6, 0.4)):
            pipeline.write(work / n, x * g)
    monkeypatch.setattr(pipeline, 'separate', separate)

    def convert(work, steps, semitones):
        pipeline.write(work / 'converted_x.wav', pipeline.read(work / 'lead.wav').mean(1))
        return work / 'converted_x.wav'
    monkeypatch.setattr(pipeline, 'convert', convert)
    args = [str(files / 'My Song.wav'), '--voice', str(files / 'me.wav'), '--out', str(files / 'o'), '--i-have-consent']
    cli.main(args)
    d = files / 'o' / 'my-song'
    y, sr = sf.read(d / 'cover.wav')
    assert sr == 44100 and y.shape == (44100 * 3, 2) and np.abs(y).max() < 1 and (d / 'cover.mp3').stat().st_size > 1000
    assert json.loads((d / 'report.json').read_text())['settings']['ai_generated_voice'] is True
    cli.main(args)                                             # running again reuses the finished stages
    sf.write(files / 'My Song.wav', np.zeros((44100, 2)), 44100)
    with pytest.raises(SystemExit, match='different song'):
        cli.main(args)
