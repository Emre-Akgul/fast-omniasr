import sys

import numpy as np
import pytest
import soundfile as sf

from fast_omniasr import OmniASR
from fast_omniasr.audio import load_audio, prepare_audio


def test_normalization_and_input_unchanged():
    source = np.tile(np.array([1, 3], dtype=np.float32), 400)
    original = source.copy()
    result = prepare_audio(source)
    assert result.shape == (1, 800)
    assert result.dtype == np.float32
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(source, original)
    assert abs(result.mean()) < 1e-7
    assert result.var() == pytest.approx(1 / (1 + 1e-5), abs=1e-6)


def test_silence_is_finite():
    np.testing.assert_array_equal(prepare_audio(np.ones(16000)), np.zeros((1,16000)))


@pytest.mark.parametrize("wave,rate", [(np.zeros(399),16000), (np.zeros((800,2)),16000),
                                      (np.zeros(800),8000), (np.full(800,np.nan),16000)])
def test_invalid_inputs(wave, rate):
    with pytest.raises(ValueError):
        prepare_audio(wave, rate)


def _tone(rate, seconds=1.0, hertz=1000.0):
    time = np.arange(int(rate * seconds)) / rate
    return (0.5 * np.sin(2 * np.pi * hertz * time)).astype(np.float32)


@pytest.mark.parametrize("wave,rate", [(np.zeros(44100), 44100), (np.zeros((16000, 2)), 16000)])
def test_strict_by_default_and_points_to_the_option(wave, rate):
    with pytest.raises(ValueError, match="convert_audio=True"):
        prepare_audio(wave, rate)


def test_conversion_leaves_mono_16k_audio_identical():
    source = np.random.default_rng(0).normal(size=16000).astype(np.float32)
    np.testing.assert_array_equal(prepare_audio(source, 16000, convert_audio=True),
                                  prepare_audio(source, 16000))


def test_downmix_averages_channels_without_resampler(monkeypatch):
    monkeypatch.setitem(sys.modules, "soxr", None)  # 16 kHz input never needs it
    left = np.random.default_rng(1).normal(size=16000).astype(np.float32)
    right = np.random.default_rng(2).normal(size=16000).astype(np.float32)
    converted = prepare_audio(np.stack([left, right], axis=1), convert_audio=True)
    np.testing.assert_array_almost_equal(converted, prepare_audio((left + right) / 2))


def test_opposite_channels_cancel_to_silence():
    tone = _tone(16000)
    converted = prepare_audio(np.stack([tone, -tone], axis=1), convert_audio=True)
    np.testing.assert_array_equal(converted, np.zeros((1, 16000)))


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000])
def test_resampling_keeps_length_and_pitch(rate):
    pytest.importorskip("soxr")
    converted = prepare_audio(_tone(rate), rate, convert_audio=True)
    assert converted.shape == (1, 16000)
    spectrum = np.abs(np.fft.rfft(converted[0]))
    assert abs(spectrum.argmax() - 1000) <= 1  # one second, so bins are 1 Hz wide


def test_resampling_filters_out_what_16k_cannot_hold():
    pytest.importorskip("soxr")
    audible, ultrasonic = _tone(44100, hertz=1000.0), _tone(44100, hertz=9000.0)
    converted = prepare_audio(audible + ultrasonic, 44100, convert_audio=True)[0]
    spectrum = np.abs(np.fft.rfft(converted * np.hanning(converted.size)))
    aliased = spectrum[7000 - 5:7000 + 6].max()  # 9 kHz folds to 7 kHz without filtering
    assert 20 * np.log10(aliased / spectrum[1000]) < -100


def test_resampling_keeps_timing():
    pytest.importorskip("soxr")
    impulse = np.zeros(48000, np.float32)
    impulse[24000] = 1.0
    converted = prepare_audio(impulse, 48000, convert_audio=True)[0]
    assert np.abs(converted).argmax() == 8000


def test_downmixes_then_resamples():
    pytest.importorskip("soxr")
    tone = _tone(48000)
    stereo = np.stack([tone, tone], axis=1)
    assert prepare_audio(stereo, 48000, convert_audio=True).shape == (1, 16000)


def test_missing_resampler_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "soxr", None)
    with pytest.raises(ImportError, match=r"fast-omniasr\[resample\]"):
        prepare_audio(np.zeros(44100), 44100, convert_audio=True)


@pytest.mark.parametrize("rate", [0, -8000, True, 44100.5, float("nan"), float("inf"), "44100",
                                  None, 16, 999, 1000001, 10**400])
def test_conversion_rejects_bad_sample_rates(rate):
    with pytest.raises(ValueError, match="sample_rate must be a whole number"):
        prepare_audio(np.zeros(800), rate, convert_audio=True)


@pytest.mark.parametrize("rate", [16000.0, np.float32(16000), np.int64(16000)])
def test_conversion_takes_the_rates_strict_mode_takes(rate):
    source = np.random.default_rng(0).normal(size=800).astype(np.float32)
    np.testing.assert_array_equal(prepare_audio(source, rate, convert_audio=True),
                                  prepare_audio(source, rate))


@pytest.mark.parametrize("wave", [object(), {}, "abc"])
def test_strict_rate_error_comes_before_reading_the_waveform(wave):
    with pytest.raises(ValueError, match="Expected 16 kHz"):
        prepare_audio(wave, 44100)


@pytest.mark.parametrize("shape", [(2, 16000), (16000, 0), (0, 2)])
def test_conversion_rejects_ambiguous_channel_layouts(shape):
    with pytest.raises(ValueError, match=r"\(samples, channels\)"):
        prepare_audio(np.zeros(shape), convert_audio=True)


def test_conversion_rejects_other_shapes_without_suggesting_itself():
    with pytest.raises(ValueError, match="mono") as caught:
        prepare_audio(np.zeros((2, 2, 800)), convert_audio=True)
    assert "convert_audio" not in str(caught.value)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_conversion_rejects_non_finite_audio_before_resampling(monkeypatch, value):
    monkeypatch.setitem(sys.modules, "soxr", None)  # would raise ImportError if reached
    wave = np.zeros(44100)
    wave[100] = value
    with pytest.raises(ValueError, match="NaN or infinity"):
        prepare_audio(wave, 44100, convert_audio=True)


def test_minimum_length_applies_after_conversion():
    pytest.importorskip("soxr")
    with pytest.raises(ValueError, match="At least 400"):
        prepare_audio(np.zeros(600), 44100, convert_audio=True)  # about 218 samples at 16 kHz


def test_empty_audio_is_rejected_by_the_length_check():
    with pytest.raises(ValueError, match="At least 400"):
        prepare_audio(np.zeros(0), 44100, convert_audio=True)


@pytest.mark.parametrize("flag", [1, "yes", None])
def test_convert_audio_must_be_a_bool(flag):
    with pytest.raises(TypeError, match="convert_audio"):
        prepare_audio(np.zeros(800), convert_audio=flag)


def test_load_audio_converts_a_stereo_file_by_default(tmp_path):
    pytest.importorskip("soxr")
    path = tmp_path / "stereo.wav"
    tone = _tone(44100)
    sf.write(path, np.stack([tone, tone], axis=1), 44100, subtype="FLOAT")
    with pytest.raises(ValueError, match="convert_audio=True"):
        load_audio(path, convert_audio=False)
    assert load_audio(path).shape == (1, 16000)


class _Backend:
    def __init__(self):
        self.seen = []

    def infer(self, audio):
        self.seen.append(audio)
        return np.zeros((1, 2, 3), np.float32)


class _Tokenizer:
    def decode(self, ids):
        return ""


def _model():
    model = object.__new__(OmniASR)
    model.backend, model.tokenizer = _Backend(), _Tokenizer()
    return model


def test_ctc_entry_points_offer_strict_mode(tmp_path):
    stereo = np.zeros((16000, 2), np.float32)
    path = tmp_path / "stereo.wav"
    sf.write(path, stereo, 16000, subtype="FLOAT")
    model = _model()
    with pytest.raises(ValueError, match="convert_audio=True"):
        model.transcribe_numpy(stereo, convert_audio=False)
    with pytest.raises(ValueError, match="convert_audio=True"):
        model.transcribe(path, convert_audio=False)
    assert model.backend.seen == []
    model.transcribe_numpy(stereo)
    model.transcribe(path)
    assert [audio.shape for audio in model.backend.seen] == [(1, 16000)] * 2


def test_conversion_arguments_are_keyword_only():
    with pytest.raises(TypeError):
        _model().transcribe_numpy(np.zeros(800), 16000, True)


def test_clip_apis_reuse_prepared_quiet_audio():
    from fast_omniasr.llm import OmniASRLLM

    waveform = np.linspace(-1e-4, 1e-4, 800, dtype=np.float32)
    prepared = prepare_audio(waveform)
    assert not np.array_equal(prepared, prepare_audio(prepared[0]))

    ctc = _model()
    raw = ctc.transcribe_numpy(waveform)
    assert ctc.transcribe_numpy(prepared).token_ids == raw.token_ids
    assert ctc.transcribe_batch([prepared])[0].token_ids == raw.token_ids
    for seen in ctc.backend.seen:
        np.testing.assert_array_equal(seen, prepared)

    llm = object.__new__(OmniASRLLM)
    llm._decode = lambda waveform, *_: waveform
    with pytest.warns(UserWarning, match="lang"):
        np.testing.assert_array_equal(llm.transcribe(prepared), prepared)


@pytest.mark.parametrize(("suffix", "encoder"), [
    ("m4a", "aac"), ("mp4", "aac"), ("aac", "aac"), ("webm", "libopus"),
])
def test_media_formats_through_ctc_llm_and_cli(suffix, encoder, tmp_path, monkeypatch):
    from io import BytesIO
    from shutil import which
    from subprocess import run

    from fast_omniasr.cli import main
    from fast_omniasr.llm import LLMTranscription, OmniASRLLM

    pytest.importorskip("av")
    pytest.importorskip("soxr")
    ffmpeg = which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg is needed to generate media fixtures")
    source = tmp_path / "source.wav"
    media = tmp_path / f"speech.{suffix}"
    rate = 48000 if suffix == "webm" else 44100
    tone = _tone(rate)
    sf.write(source, np.stack([tone, tone], axis=1), rate)
    video = ["-f", "lavfi", "-i", "color=size=32x32:rate=5", "-shortest",
             "-c:v", "mpeg4"] if suffix == "mp4" else []
    run([ffmpeg, "-v", "error", "-i", str(source), *video,
         "-c:a", encoder, str(media)], check=True, capture_output=True)

    ctc = _model()
    ctc.backend.close = lambda: None
    ctc.transcribe(media)
    stream = BytesIO(media.read_bytes())
    llm = object.__new__(OmniASRLLM)
    seen = []

    def decode(audio, *_):
        seen.append(audio)
        return LLMTranscription("decoded", [1], "eos")

    llm._decode = decode
    llm._language = lambda _: None
    llm.close = lambda: None
    assert llm.transcribe(stream, lang="eng_Latn").text == "decoded"
    assert not stream.closed
    np.testing.assert_array_equal(ctc.backend.seen[0], seen[0])
    assert seen[0].shape[0] == 1
    assert 15500 <= seen[0].size <= 17000
    monkeypatch.setattr(OmniASR, "from_pretrained", lambda *_, **__: ctc)
    assert main(["transcribe", str(media), "--model", "owner/repo"]) == 0
    assert main(["transcribe", str(media), "--model", "owner/repo", "--strict-audio"]) == 1
    monkeypatch.setattr(OmniASRLLM, "from_pretrained", lambda *_, **__: llm)
    assert main(["transcribe", str(media), "--model", "owner/repo", "--kind", "llm",
                 "--lang", "eng_Latn"]) == 0


def test_unreadable_media_explains_optional_extra(tmp_path, monkeypatch):
    media = tmp_path / "broken.mp4"
    media.write_bytes(b"not a soundfile")
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(ImportError, match=r"fast-omniasr\[media\]"):
        load_audio(media)
