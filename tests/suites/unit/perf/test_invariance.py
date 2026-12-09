from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray
from perf import invariance
from perf.invariance import (
    DEFAULT_SEED,
    INVARIANCE_SCHEMA,
    PERTURBATION_LIMITS,
    ClipInvarianceRow,
    PerturbationReading,
    SilenceClass,
    classify_silence,
    evaluate_invariance_rows,
    perturb_audio,
)

if TYPE_CHECKING:
    from ser.api import UtteranceRecord

RATE = 16_000
NAMES = tuple(PERTURBATION_LIMITS)


def _sine(seconds: float = 0.5, rate: int = RATE, amplitude: float = 0.25) -> NDArray[np.float32]:
    t = np.arange(int(seconds * rate), dtype=np.float64) / rate
    return np.asarray(amplitude * np.sin(2 * np.pi * 440.0 * t) + 0.01, dtype=np.float32)


def _row(
    index: int,
    *,
    silence_class: SilenceClass = "noise_floor",
    rate: int = RATE,
    margin: float = 0.5,
    dp: Mapping[str, float] | None = None,
    flipped: Mapping[str, bool] | None = None,
) -> ClipInvarianceRow:
    dp = dp or {}
    flipped = flipped or {}
    return ClipInvarianceRow(
        sample_id=f"clip-{index:04d}",
        silence_class=silence_class,
        native_sample_rate=rate,
        unperturbed_margin=margin,
        readings={
            name: PerturbationReading(max_dp=dp.get(name, 0.001), flipped=flipped.get(name, False))
            for name in NAMES
        },
    )


def _fp32_rows(count: int = 200, *, rate: int = 48_000) -> list[ClipInvarianceRow]:
    return [_row(i, rate=rate) for i in range(count)]


# --- classify_silence -------------------------------------------------------------------


def test_sine_with_noise_floor_is_noise_floor() -> None:
    assert classify_silence(_sine(), RATE) == "noise_floor"


def test_one_percent_exact_zeros_is_digital_silence() -> None:
    x = _sine(1.0)
    x[: x.size // 100] = 0.0
    assert classify_silence(x, RATE) == "digital_silence"


def test_just_under_one_percent_zeros_stays_noise_floor() -> None:
    x = _sine(1.0)
    # scattered so no 20 ms frame becomes quiet
    x[::101][: x.size // 100 - 1] = 0.0
    assert float(np.mean(x == 0)) < 0.01
    assert classify_silence(x, RATE) == "noise_floor"


def test_one_quiet_frame_below_minus_90_dbfs_is_digital_silence() -> None:
    x = _sine(1.0)
    frame = int(0.02 * RATE)
    x[frame : 2 * frame] = 1e-6  # -120 dBFS, nonzero so the zero-count rule does not fire
    assert float(np.mean(x == 0)) == 0.0
    assert classify_silence(x, RATE) == "digital_silence"


def test_stereo_is_mixed_to_mono_before_classifying() -> None:
    left = _sine()
    # opposite channels cancel to exact zeros once mixed
    assert classify_silence(np.stack((left, -left), axis=1), RATE) == "digital_silence"
    assert classify_silence(np.stack((left, left), axis=1), RATE) == "noise_floor"


# --- perturb_audio ----------------------------------------------------------------------


def test_gain_scales_by_float32_0999() -> None:
    x = _sine()
    out = perturb_audio(x, "gain_0.999")
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, x * np.float32(0.999))


def test_one_sample_late_shifts_and_keeps_length() -> None:
    x = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    out = perturb_audio(x, "one_sample_late")
    np.testing.assert_array_equal(out, np.array([0.0, 0.1, 0.2], dtype=np.float32))
    assert out.dtype == np.float32
    empty = perturb_audio(np.zeros(0, dtype=np.float32), "one_sample_late")
    assert empty.size == 0 and empty.dtype == np.float32


def test_pcm16_rounding_clips_and_quantizes() -> None:
    x = np.array([1.5, -1.5, 0.5, 1e-6], dtype=np.float32)
    out = perturb_audio(x, "pcm16_rounding")
    expected = np.array([1.0, -1.0, round(0.5 * 32767) / 32767, 0.0], dtype=np.float32)
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.float32


def test_dither_is_seeded_and_minus_90_dbfs() -> None:
    x = np.zeros(200_000, dtype=np.float32)
    a = perturb_audio(x, "dither_minus90dbfs")
    b = perturb_audio(x, "dither_minus90dbfs", seed=DEFAULT_SEED)
    c = perturb_audio(x, "dither_minus90dbfs", seed=DEFAULT_SEED + 1)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    expected = (
        x + np.random.default_rng(DEFAULT_SEED).normal(0.0, 10 ** (-90 / 20), x.size)
    ).astype(np.float32)
    np.testing.assert_array_equal(a, expected)
    assert float(np.std(a)) == pytest.approx(10 ** (-90 / 20), rel=0.01)


def test_unknown_perturbation_raises() -> None:
    with pytest.raises(ValueError, match="Unknown perturbation"):
        perturb_audio(_sine(), "gain_2")


# --- evaluate_invariance_rows -----------------------------------------------------------


def test_limits_are_immutable_and_exact() -> None:
    assert NAMES == ("gain_0.999", "pcm16_rounding", "dither_minus90dbfs", "one_sample_late")
    assert [(lim.max_dp_p95, lim.flip_rate_margin) for lim in PERTURBATION_LIMITS.values()] == [
        (0.02, 0.02),
        (0.02, 0.02),
        (0.08, 0.02),
        (0.13, 0.02),
    ]
    with pytest.raises(TypeError):
        cast(dict[str, Any], PERTURBATION_LIMITS)["gain_0.999"] = None


def test_fp32_like_rows_pass() -> None:
    result = evaluate_invariance_rows(_fp32_rows())
    assert result["passed"] is True
    assert result["failures"] == []
    assert result["n_noise_floor"] == 200
    m = result["noise_floor"]["gain_0.999"]
    assert m["n_clips"] == 200 and m["n_margin"] == 200
    assert m["max_dp_p50"] == pytest.approx(0.001)
    assert m["flip_rate"] == 0.0 and m["flip_rate_margin"] == 0.0


def test_int8_like_rows_fail_with_exact_perturbation_names() -> None:
    rows = [
        _row(
            i,
            rate=48_000,
            dp={"gain_0.999": 0.04, "one_sample_late": 0.05},
            # 10% of clips flip under pcm16 rounding, all with a wide margin
            flipped={"pcm16_rounding": i % 10 == 0},
        )
        for i in range(200)
    ]
    result = evaluate_invariance_rows(rows)
    assert result["passed"] is False
    failed = sorted({failure.split(":")[0] for failure in result["failures"]})
    assert failed == ["gain_0.999", "pcm16_rounding"]
    assert any("max_dp_p95" in f for f in result["failures"] if f.startswith("gain_0.999"))
    assert any("flip_rate_margin" in f for f in result["failures"] if f.startswith("pcm16"))


def test_flips_below_margin_threshold_do_not_count() -> None:
    rows = [_row(i, rate=48_000, margin=0.05, flipped={"gain_0.999": True}) for i in range(200)]
    result = evaluate_invariance_rows(rows)
    m = result["noise_floor"]["gain_0.999"]
    assert m["flip_rate"] == 1.0
    assert m["n_margin"] == 0 and m["flip_rate_margin"] is None
    assert result["passed"] is True


def test_p95_uses_numpy_percentile() -> None:
    dps = [0.0] * 189 + [0.5] * 11  # p95 lands in the tail
    rows = [_row(i, rate=48_000, dp={"dither_minus90dbfs": d}) for i, d in enumerate(dps)]
    result = evaluate_invariance_rows(rows)
    assert result["noise_floor"]["dither_minus90dbfs"]["max_dp_p95"] == pytest.approx(
        float(np.percentile(dps, 95))
    )
    assert result["failures"] == [
        f"dither_minus90dbfs: max_dp_p95 {float(np.percentile(dps, 95)):.4f} > 0.08"
    ]


def test_insufficient_noise_floor_clips_fail() -> None:
    result = evaluate_invariance_rows(_fp32_rows(199))
    assert result["passed"] is False
    assert result["failures"] == ["insufficient noise_floor clips: 199 < 200"]
    assert evaluate_invariance_rows(_fp32_rows(5), min_noise_floor_clips=5)["passed"] is True


def test_bad_digital_silence_is_reported_but_never_fails() -> None:
    bad = [
        _row(
            1000 + i,
            silence_class="digital_silence",
            dp=dict.fromkeys(NAMES, 0.3),
            flipped=dict.fromkeys(NAMES, i % 2 == 0),
        )
        for i in range(100)
    ]
    result = evaluate_invariance_rows([*_fp32_rows(), *bad])
    assert result["passed"] is True and result["failures"] == []
    assert result["n_digital_silence"] == 100
    for name in NAMES:
        m = result["digital_silence"][name]
        assert m["n_clips"] == 100
        assert m["flip_rate"] == 0.5 and m["flip_rate_margin"] == 0.5
        assert m["max_dp_p95"] == pytest.approx(0.3)


def test_high_rate_counter_and_warning() -> None:
    low = evaluate_invariance_rows(_fp32_rows(rate=RATE))
    assert low["native_high_rate_noise_floor_clips"] == 0
    assert low["passed"] is True
    assert len(low["warnings"]) == 1 and "44100" in low["warnings"][0]
    mixed = [*_fp32_rows(rate=RATE), _row(9999, rate=44_100)]
    high = evaluate_invariance_rows(mixed)
    assert high["native_high_rate_noise_floor_clips"] == 1
    assert high["warnings"] == []


# --- run_invariance_gate / CLI ----------------------------------------------------------


class _FakeAnalyzer:
    """Reads a constant distribution, shifted by ``shift`` for perturbed inputs."""

    def __init__(self, shift: float) -> None:
        self.shift = shift
        self.calls: list[tuple[int, int]] = []
        self._first: NDArray[np.float32] | None = None
        self.closed = False

    def __enter__(self) -> _FakeAnalyzer:
        return self

    def __exit__(self, *args: object) -> None:
        self.closed = True

    def analyze(
        self, audio: NDArray[np.float32], *, sample_rate_hz: int, language: None = None
    ) -> UtteranceRecord:
        assert audio.dtype == np.float32 and audio.ndim == 1
        self.calls.append((audio.size, sample_rate_hz))
        perturbed = len(self.calls) % 5 != 1
        happy = 0.7 - (self.shift if perturbed else 0.0)
        labels = {"happy": happy, "sad": 1.0 - happy}
        return cast(
            "UtteranceRecord",
            {"labels": labels, "status": "ok", "top_label": max(labels, key=labels.__getitem__)},
        )


def _manifest(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _clips(tmp_path: Path, count: int, *, rate: int = RATE) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        name = f"clip{i}.wav"
        sf.write(tmp_path / name, _sine(0.25, rate=rate, amplitude=0.1 + 0.01 * i), rate)
        rows.append({"audio_path": name, "sample_id": f"s{i}", "split": "dev"})
    return rows


def _factory(analyzer: _FakeAnalyzer) -> Callable[[str, Path], invariance.Analyzer]:
    def make(profile: str, model: Path) -> invariance.Analyzer:
        assert profile == "medium"
        return cast(invariance.Analyzer, analyzer)

    return make


def _argv(tmp_path: Path, manifest: Path, *extra: str) -> list[str]:
    return [
        "--manifest",
        str(manifest),
        "--model",
        str(tmp_path / "model.ser"),
        "--json-out",
        str(tmp_path / "out" / "inv.json"),
        "--markdown-out",
        str(tmp_path / "out" / "inv.md"),
        "--min-noise-floor-clips",
        "3",
        *extra,
    ]


def test_cli_passes_and_writes_json_and_markdown(tmp_path: Path) -> None:
    rows = _clips(tmp_path, 3, rate=44_100)
    fake = _FakeAnalyzer(shift=0.001)
    code = invariance.main(
        _argv(tmp_path, _manifest(tmp_path, rows)), analyzer_factory=_factory(fake)
    )
    assert code == 0
    assert fake.closed and len(fake.calls) == 15
    assert {rate for _, rate in fake.calls} == {RATE}
    assert {size for size, _ in fake.calls} == {(int(0.25 * 44_100) * RATE + 44_099) // 44_100}
    report = json.loads((tmp_path / "out" / "inv.json").read_text(encoding="utf-8"))
    assert report["schema"] == INVARIANCE_SCHEMA
    assert report["seed"] == DEFAULT_SEED
    assert report["gate"]["passed"] is True
    assert report["gate"]["native_high_rate_noise_floor_clips"] == 3
    pairs = sorted(
        (f"s{i}", hashlib.sha256((tmp_path / f"clip{i}.wav").read_bytes()).hexdigest())
        for i in range(3)
    )
    body = "".join(f"{sid}\t{digest}\n" for sid, digest in pairs)
    assert report["clip_list_sha256"] == hashlib.sha256(body.encode()).hexdigest()
    reading = report["clips"][0]["readings"]["gain_0.999"]
    assert reading["max_dp"] == pytest.approx(0.001) and reading["flipped"] is False
    markdown = (tmp_path / "out" / "inv.md").read_text(encoding="utf-8")
    assert "**PASS**" in markdown
    assert "| noise_floor | gain_0.999 | 3 |" in markdown
    assert report["clip_list_sha256"] in markdown


def test_cli_returns_1_on_gate_failure(tmp_path: Path) -> None:
    rows = _clips(tmp_path, 3)
    code = invariance.main(
        _argv(tmp_path, _manifest(tmp_path, rows)),
        analyzer_factory=_factory(_FakeAnalyzer(shift=0.25)),
    )
    assert code == 1
    report = json.loads((tmp_path / "out" / "inv.json").read_text(encoding="utf-8"))
    assert report["gate"]["passed"] is False
    failed = {f.split(":")[0] for f in report["gate"]["failures"]}
    assert failed == set(NAMES)
    assert "**FAIL**" in (tmp_path / "out" / "inv.md").read_text(encoding="utf-8")


def test_cli_refuses_test_split_unless_allowed(tmp_path: Path) -> None:
    rows = _clips(tmp_path, 3)
    rows[1]["split"] = "test"
    manifest = _manifest(tmp_path, rows)
    fake = _FakeAnalyzer(shift=0.0)
    assert invariance.main(_argv(tmp_path, manifest), analyzer_factory=_factory(fake)) == 2
    assert fake.calls == []
    assert not (tmp_path / "out" / "inv.json").exists()
    allowed = invariance.main(
        _argv(tmp_path, manifest, "--allow-non-dev"), analyzer_factory=_factory(fake)
    )
    assert allowed == 0


def test_cli_returns_2_on_invalid_args(tmp_path: Path) -> None:
    assert invariance.main(["--manifest", str(tmp_path / "m.jsonl")]) == 2
    missing = _argv(tmp_path, tmp_path / "absent.jsonl")
    assert invariance.main(missing, analyzer_factory=_factory(_FakeAnalyzer(0.0))) == 2


def test_run_gate_skips_clips_without_scores(tmp_path: Path) -> None:
    rows = _clips(tmp_path, 2)

    class Rejecting(_FakeAnalyzer):
        def analyze(
            self, audio: NDArray[np.float32], *, sample_rate_hz: int, language: None = None
        ) -> UtteranceRecord:
            super().analyze(audio, sample_rate_hz=sample_rate_hz)
            return cast("UtteranceRecord", {"labels": None, "status": "silent"})

    report = invariance.run_invariance_gate(
        manifest=_manifest(tmp_path, rows),
        model=tmp_path / "model.ser",
        min_noise_floor_clips=0,
        analyzer_factory=_factory(Rejecting(0.0)),
    )
    assert [s["reason"] for s in report["skipped"]] == ["unperturbed status silent"] * 2
    assert report["clips"] == []
