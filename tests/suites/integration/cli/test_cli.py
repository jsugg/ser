"""Behavior tests for CLI argument dispatch and exit semantics."""

import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, cast

import numpy as np
import pytest
import soundfile as sf

import ser.__main__ as cli
import ser._internal.data.adapters.ravdess as ravdess_adapter
import ser._internal.data.strategies.default as default_strategies
import ser._internal.models.emotion_model as emotion_model
import ser.config as config_module
from ser._internal.config.schema import profile_artifact_file_names
from ser._internal.data.curation_ledger import (
    CurationLedger,
    LedgerEntry,
    git_blob_sha1,
    git_tree_sha1,
    normalized_audio_sha256,
)
from ser._internal.license_check import load_persisted_backend_consents
from ser._internal.runtime.accurate_inference import AccurateRuntimeDependencyError
from ser._internal.runtime.commands import WorkflowErrorDisposition, classify_training_exception
from ser._internal.runtime.medium_inference import MediumRuntimeDependencyError
from ser._internal.runtime.registry import UnsupportedProfileError
from ser.runtime.contracts import InferenceRequest


def _patch_common_cli_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patches shared CLI dependencies to keep tests deterministic."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "reload_settings", lambda: config_module.reload_settings())
    monkeypatch.setattr(
        cli,
        "run_restricted_backend_cli_gate",
        lambda **_kwargs: ((), None),
    )
    monkeypatch.setattr(
        cli,
        "run_startup_preflight_cli_gate",
        lambda **_kwargs: ((), None),
    )


def test_cli_log_level_flag_overrides_environment_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--log-level` should override LOG_LEVEL for the command invocation."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--log-level", "DEBUG"],
    )
    configured_levels: list[str | int | None] = []

    def _capture_log_level(level: str | int | None = None) -> int:
        configured_levels.append(level)
        return 0

    class FakePipeline:
        def run_inference(self, _request: object) -> object:
            return SimpleNamespace(timeline_csv_path=None)

    monkeypatch.setattr(cli, "configure_logging", _capture_log_level)
    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    assert configured_levels[-1] == "DEBUG"


def test_cli_exits_with_error_when_file_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI should return exit code 1 when no prediction file is provided."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["ser"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1


def test_cli_calibration_requires_file_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibration mode should fail fast when `--file` is missing."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--calibrate-transcription-runtime"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_cli_calibration_dispatches_runtime_calibration_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibration mode should dispatch through the API runtime calibration workflow."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "ser",
            "--calibrate-transcription-runtime",
            "--file",
            "sample.wav",
            "--calibration-iterations",
            "3",
            "--calibration-profiles",
            "medium,accurate",
        ],
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        cli,
        "run_transcription_runtime_calibration_command",
        lambda **kwargs: (
            captured.setdefault("kwargs", kwargs),
            (
                SimpleNamespace(
                    report_path=Path("runtime_calibration.json"),
                    recommendations=(),
                ),
                None,
            ),
        )[1],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    kwargs = cast(dict[str, object], captured["kwargs"])
    assert kwargs["file_path"] == "sample.wav"
    assert kwargs["calibration_iterations"] == 3
    assert kwargs["calibration_profiles"] == "medium,accurate"
    assert kwargs["language"] == "en"


def test_cli_train_option_invokes_training_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--train` should dispatch to training workflow and exit successfully."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--train"])

    called = {"train": False}

    def fake_train_model() -> None:
        called["train"] = True

    monkeypatch.setattr(emotion_model, "train_model", fake_train_model)

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    assert called["train"] is True


def test_cli_prediction_passes_language_and_saves_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction path should pass language and transcript-save flags to pipeline."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--language", "es", "--save_transcript"],
    )

    calls: dict[str, object] = {}

    class FakePipeline:
        def run_inference(self, request: object) -> object:
            calls["request"] = request
            return SimpleNamespace(timeline_csv_path="out.csv")

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    request = cast(InferenceRequest, calls["request"])
    assert request.file_path == "sample.wav"
    assert request.language == "es"
    assert request.save_transcript is True
    assert request.include_transcript is True


def test_cli_prediction_with_no_transcript_disables_transcript_in_pipeline_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction path should disable transcript extraction when --no-transcript is set."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--file", "sample.wav", "--no-transcript"])

    calls: dict[str, object] = {}

    class FakePipeline:
        def run_inference(self, request: object) -> object:
            calls["request"] = request
            return SimpleNamespace(timeline_csv_path=None)

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    request = cast(InferenceRequest, calls["request"])
    assert request.file_path == "sample.wav"
    assert request.save_transcript is False
    assert request.include_transcript is False


def test_cli_prediction_does_not_save_when_flag_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction path should pass save_transcript=False when flag is absent."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--file", "sample.wav"])
    calls: dict[str, object] = {}

    class FakePipeline:
        def run_inference(self, request: object) -> object:
            calls["request"] = request
            return SimpleNamespace(timeline_csv_path=None)

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    request = cast(InferenceRequest, calls["request"])
    assert request.file_path == "sample.wav"
    assert request.save_transcript is False
    assert request.include_transcript is True


def test_cli_prediction_passes_subtitle_export_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction path should pass normalized subtitle export settings to pipeline."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--subtitle-output", "exports/sample.vtt"],
    )
    calls: dict[str, object] = {}

    class FakePipeline:
        def run_inference(self, request: object) -> object:
            calls["request"] = request
            return SimpleNamespace(timeline_csv_path=None, subtitle_path="exports/sample.vtt")

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    request = cast(InferenceRequest, calls["request"])
    assert request.file_path == "sample.wav"
    assert request.subtitle_output_path == "exports/sample.vtt"
    assert request.subtitle_format == "vtt"
    assert request.include_transcript is True


def test_cli_prediction_allows_default_subtitle_path_when_format_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit subtitle format alone should request default subtitle placement."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--subtitle-format", "ass"],
    )
    calls: dict[str, object] = {}

    class FakePipeline:
        def run_inference(self, request: object) -> object:
            calls["request"] = request
            return SimpleNamespace(timeline_csv_path=None, subtitle_path="sample.ass")

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    request = cast(InferenceRequest, calls["request"])
    assert request.subtitle_output_path is None
    assert request.subtitle_format == "ass"


def test_cli_prediction_rejects_subtitle_export_without_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subtitle export should fail fast when transcript extraction is disabled."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--no-transcript", "--subtitle-format", "srt"],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_cli_train_option_uses_runtime_pipeline_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--train` should dispatch through runtime pipeline when flag is enabled."""
    _patch_common_cli_dependencies(monkeypatch)
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(base_settings.runtime_flags, profile_pipeline=True),
        ),
    )
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--train"])

    called = {"train": False}

    class FakePipeline:
        def run_training(self) -> None:
            called["train"] = True

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    assert called["train"] is True


def test_cli_training_mode_start_logs_before_preflight(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Training mode should be visible before preflight can start long readiness work."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        cli,
        "run_restricted_backend_cli_gate",
        lambda **_kwargs: ((), None),
    )
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(base_settings.runtime_flags, profile_pipeline=True),
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--train", "--profile", "medium", "--dry-run"],
    )
    caplog.set_level(logging.INFO, logger="ser")

    def _preflight_gate(**_kwargs: object) -> tuple[tuple[tuple[str, str], ...], None]:
        assert any("TRAIN_MODE_START mode=dry_run" in item.message for item in caplog.records)
        return ((), None)

    class FakePipeline:
        def run_training(self) -> None:
            return None

    monkeypatch.setattr(cli, "run_startup_preflight_cli_gate", _preflight_gate)
    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0


def test_cli_prediction_uses_runtime_pipeline_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction should route through runtime pipeline when flag is enabled."""
    _patch_common_cli_dependencies(monkeypatch)
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(base_settings.runtime_flags, profile_pipeline=True),
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--language", "pt", "--save_transcript"],
    )

    calls: dict[str, object] = {}

    class FakePipeline:
        def run_training(self) -> None:
            raise AssertionError("Training path should not run for prediction command.")

        def run_inference(self, request: object) -> object:
            calls["request"] = request
            return SimpleNamespace(timeline_csv_path="timeline.csv")

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    request = cast(InferenceRequest, calls["request"])
    assert request.file_path == "sample.wav"
    assert request.language == "pt"
    assert request.save_transcript is True
    assert request.include_transcript is True


def test_cli_prediction_pipeline_honors_no_transcript_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pipeline request should disable transcript extraction when --no-transcript is set."""
    _patch_common_cli_dependencies(monkeypatch)
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(base_settings.runtime_flags, profile_pipeline=True),
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--language", "pt", "--no-transcript"],
    )

    calls: dict[str, object] = {}

    class FakePipeline:
        def run_training(self) -> None:
            raise AssertionError("Training path should not run for prediction command.")

        def run_inference(self, request: object) -> object:
            calls["request"] = request
            return SimpleNamespace(timeline_csv_path=None)

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    request = cast(InferenceRequest, calls["request"])
    assert request.file_path == "sample.wav"
    assert request.language == "pt"
    assert request.save_transcript is False
    assert request.include_transcript is False


def test_cli_prediction_pipeline_unsupported_profile_exits_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pipeline capability failures should map to exit code 2."""
    _patch_common_cli_dependencies(monkeypatch)
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(base_settings.runtime_flags, profile_pipeline=True),
        ),
    )
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--file", "sample.wav"])

    class FakePipeline:
        def run_training(self) -> None:
            raise AssertionError("Training path should not run for prediction command.")

        def run_inference(self, _request: object) -> object:
            raise UnsupportedProfileError("Runtime profile 'medium' is not implemented.")

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_cli_prediction_pipeline_medium_dependency_error_exits_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Medium dependency/runtime readiness errors should map to exit code 2."""
    _patch_common_cli_dependencies(monkeypatch)
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(base_settings.runtime_flags, profile_pipeline=True),
        ),
    )
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--file", "sample.wav"])

    class FakePipeline:
        def run_training(self) -> None:
            raise AssertionError("Training path should not run for prediction command.")

        def run_inference(self, _request: object) -> object:
            raise MediumRuntimeDependencyError(
                "Runtime profile 'medium' requires missing dependency: transformers."
            )

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_cli_prediction_pipeline_accurate_dependency_error_exits_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accurate dependency/runtime readiness errors should map to exit code 2."""
    _patch_common_cli_dependencies(monkeypatch)
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(base_settings.runtime_flags, profile_pipeline=True),
        ),
    )
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--file", "sample.wav"])

    class FakePipeline:
        def run_training(self) -> None:
            raise AssertionError("Training path should not run for prediction command.")

        def run_inference(self, _request: object) -> object:
            raise AccurateRuntimeDependencyError(
                "Runtime profile 'accurate' requires missing dependency: transformers."
            )

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2


def test_cli_profile_option_enables_pipeline_and_overrides_runtime_flags_for_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--profile` should enable pipeline mode and override runtime flags."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        cli,
        "run_restricted_backend_cli_gate",
        lambda **_kwargs: ((), None),
    )
    monkeypatch.setattr(
        cli,
        "run_startup_preflight_cli_gate",
        lambda **_kwargs: ((), None),
    )
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(
                base_settings.runtime_flags,
                profile_pipeline=False,
                medium_profile=False,
                accurate_profile=False,
                accurate_research_profile=False,
                restricted_backends=False,
            ),
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--train", "--profile", "accurate-research"],
    )

    captured: dict[str, object] = {"called": False}

    class FakePipeline:
        def run_training(self) -> None:
            captured["called"] = True

    def _build_pipeline(settings: object) -> FakePipeline:
        runtime_flags = cast(config_module.AppConfig, settings).runtime_flags
        captured["profile_pipeline"] = runtime_flags.profile_pipeline
        captured["medium_profile"] = runtime_flags.medium_profile
        captured["accurate_profile"] = runtime_flags.accurate_profile
        captured["accurate_research_profile"] = runtime_flags.accurate_research_profile
        captured["restricted_backends"] = runtime_flags.restricted_backends
        return FakePipeline()

    monkeypatch.setattr(cli, "build_runtime_pipeline", _build_pipeline)

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    assert captured["called"] is True
    assert captured["profile_pipeline"] is True
    assert captured["medium_profile"] is False
    assert captured["accurate_profile"] is False
    assert captured["accurate_research_profile"] is True
    assert captured["restricted_backends"] is False


def test_cli_profile_option_routes_prediction_with_selected_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prediction should route through pipeline when `--profile` is provided."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        cli,
        "run_restricted_backend_cli_gate",
        lambda **_kwargs: ((), None),
    )
    monkeypatch.setattr(
        cli,
        "run_startup_preflight_cli_gate",
        lambda **_kwargs: ((), None),
    )
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(
        cli,
        "reload_settings",
        lambda: replace(
            base_settings,
            runtime_flags=replace(
                base_settings.runtime_flags,
                profile_pipeline=False,
                medium_profile=False,
                accurate_profile=False,
                accurate_research_profile=False,
                restricted_backends=False,
            ),
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--profile", "medium"],
    )

    captured: dict[str, object] = {}

    class FakePipeline:
        def run_training(self) -> None:
            raise AssertionError("Training path should not run for prediction command.")

        def run_inference(self, request: object) -> object:
            captured["request"] = request
            return SimpleNamespace(timeline_csv_path=None)

    def _build_pipeline(settings: object) -> FakePipeline:
        runtime_flags = cast(config_module.AppConfig, settings).runtime_flags
        captured["profile_pipeline"] = runtime_flags.profile_pipeline
        captured["medium_profile"] = runtime_flags.medium_profile
        captured["accurate_profile"] = runtime_flags.accurate_profile
        captured["accurate_research_profile"] = runtime_flags.accurate_research_profile
        return FakePipeline()

    monkeypatch.setattr(cli, "build_runtime_pipeline", _build_pipeline)

    cli.main()

    request = cast(InferenceRequest, captured["request"])
    assert request.file_path == "sample.wav"
    assert request.language == "en"
    assert request.save_transcript is False
    assert request.include_transcript is True
    assert captured["profile_pipeline"] is True
    assert captured["medium_profile"] is True
    assert captured["accurate_profile"] is False
    assert captured["accurate_research_profile"] is False


def test_cli_profile_override_sets_profile_specific_artifact_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--profile` should select profile/model-id specific artifact names."""
    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    monkeypatch.delenv("SER_SECURE_MODEL_FILE_NAME", raising=False)
    monkeypatch.delenv("SER_TRAINING_REPORT_FILE_NAME", raising=False)
    settings = config_module.reload_settings()
    expected_names = profile_artifact_file_names(
        profile="medium",
        medium_model_id=settings.models.medium_model_id,
        accurate_model_id=settings.models.accurate_model_id,
        accurate_research_model_id=settings.models.accurate_research_model_id,
    )

    resolved = cli.apply_cli_profile_override(settings, "medium")

    assert resolved.models.model_file_name == expected_names[0]
    assert resolved.models.secure_model_file_name == expected_names[1]
    assert resolved.models.training_report_file_name == expected_names[2]


def test_cli_profile_override_preserves_explicit_artifact_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit artifact environment overrides must win over profile defaults."""
    monkeypatch.setenv("SER_MODEL_FILE_NAME", "custom_model.pkl")
    monkeypatch.setenv("SER_SECURE_MODEL_FILE_NAME", "custom_model.skops")
    monkeypatch.setenv("SER_TRAINING_REPORT_FILE_NAME", "custom_report.json")
    settings = config_module.reload_settings()

    resolved = cli.apply_cli_profile_override(settings, "accurate")

    assert resolved.models.model_file_name == "custom_model.pkl"
    assert resolved.models.secure_model_file_name == "custom_model.skops"
    assert resolved.models.training_report_file_name == "custom_report.json"


def test_cli_profile_override_accurate_name_tracks_backend_model_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accurate defaults should include backend model id in artifact filenames."""
    monkeypatch.delenv("SER_MODEL_FILE_NAME", raising=False)
    monkeypatch.delenv("SER_SECURE_MODEL_FILE_NAME", raising=False)
    monkeypatch.delenv("SER_TRAINING_REPORT_FILE_NAME", raising=False)
    monkeypatch.setenv("SER_ACCURATE_MODEL_ID", "unit-test/whisper-large")
    settings_a = config_module.reload_settings()
    resolved_a = cli.apply_cli_profile_override(settings_a, "accurate")

    monkeypatch.setenv("SER_ACCURATE_MODEL_ID", "unit-test/whisper-tiny")
    settings_b = config_module.reload_settings()
    resolved_b = cli.apply_cli_profile_override(settings_b, "accurate")

    assert resolved_a.models.model_file_name != resolved_b.models.model_file_name
    assert resolved_a.models.secure_model_file_name != resolved_b.models.secure_model_file_name
    assert (
        resolved_a.models.training_report_file_name != resolved_b.models.training_report_file_name
    )


def test_cli_profile_override_updates_transcription_defaults_by_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI profile override should switch Whisper transcription defaults."""
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    monkeypatch.delenv("WHISPER_DEMUCS", raising=False)
    monkeypatch.delenv("WHISPER_VAD", raising=False)
    settings = config_module.reload_settings()

    resolved_fast = cli.apply_cli_profile_override(settings, "fast")
    resolved_medium = cli.apply_cli_profile_override(settings, "medium")
    resolved_accurate = cli.apply_cli_profile_override(settings, "accurate")
    resolved_accurate_research = cli.apply_cli_profile_override(settings, "accurate-research")

    assert resolved_fast.transcription.backend_id == "faster_whisper"
    assert resolved_fast.models.whisper_model.name == "distil-large-v3"
    assert resolved_fast.transcription.use_demucs is False
    assert resolved_fast.transcription.use_vad is True
    assert resolved_medium.transcription.backend_id == "stable_whisper"
    assert resolved_medium.models.whisper_model.name == "turbo"
    assert resolved_medium.transcription.use_demucs is True
    assert resolved_medium.transcription.use_vad is True
    assert resolved_accurate.transcription.backend_id == "stable_whisper"
    assert resolved_accurate.models.whisper_model.name == "large"
    assert resolved_accurate_research.transcription.backend_id == "stable_whisper"
    assert resolved_accurate_research.models.whisper_model.name == "large"


def test_cli_timeout_override_sets_all_profile_timeouts_to_zero() -> None:
    """Timeout override should force all profile timeout budgets to zero."""
    settings = config_module.reload_settings()

    resolved = cli.apply_cli_timeout_override(settings, disable_timeouts=True)

    assert resolved.fast_runtime.timeout_seconds == 0.0
    assert resolved.medium_runtime.timeout_seconds == 0.0
    assert resolved.accurate_runtime.timeout_seconds == 0.0
    assert resolved.accurate_research_runtime.timeout_seconds == 0.0


def test_cli_disable_timeouts_flag_applies_to_selected_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--disable-timeouts` should override selected profile timeout budget."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "ser",
            "--file",
            "sample.wav",
            "--profile",
            "accurate",
            "--disable-timeouts",
            "--preflight",
            "off",
        ],
    )

    captured: dict[str, object] = {}

    class FakePipeline:
        def run_training(self) -> None:
            raise AssertionError("Training path should not run for prediction command.")

        def run_inference(self, request: object) -> object:
            captured["request"] = request
            return SimpleNamespace(timeline_csv_path=None)

    def _build_pipeline(runtime_settings: object) -> FakePipeline:
        app_settings = cast(config_module.AppConfig, runtime_settings)
        captured["timeout_seconds"] = app_settings.accurate_runtime.timeout_seconds
        return FakePipeline()

    monkeypatch.setattr(cli, "build_runtime_pipeline", _build_pipeline)

    cli.main()

    assert captured["timeout_seconds"] == 0.0


def test_cli_profile_override_is_scoped_to_command_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI profile overrides should not leak beyond the current invocation."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    base_settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: base_settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--profile", "accurate", "--preflight", "off"],
    )
    captured: dict[str, object] = {}

    class FakePipeline:
        def run_inference(self, _request: object) -> object:
            captured["active_settings_during_run"] = config_module.get_settings()
            return SimpleNamespace(timeline_csv_path=None)

    def _build_pipeline(runtime_settings: object) -> FakePipeline:
        captured["pipeline_settings"] = runtime_settings
        captured["active_settings_during_build"] = config_module.get_settings()
        return FakePipeline()

    monkeypatch.setattr(cli, "build_runtime_pipeline", _build_pipeline)

    cli.main()

    build_settings = cast(
        config_module.AppConfig,
        captured["active_settings_during_build"],
    )
    run_settings = cast(
        config_module.AppConfig,
        captured["active_settings_during_run"],
    )
    assert build_settings.runtime_flags.accurate_profile is True
    assert run_settings.runtime_flags.accurate_profile is True
    restored_settings = config_module.get_settings()
    assert restored_settings is not run_settings
    assert restored_settings == base_settings
    assert restored_settings.runtime_flags.accurate_profile is False


def test_cli_train_path_calls_api_delegates_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Train path should invoke core API delegates exactly once."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--train", "--preflight", "off"])
    captured: dict[str, int] = {"profile": 0, "timeout": 0, "train": 0}

    def _apply_profile(settings_obj: object, profile: object) -> object:
        captured["profile"] += 1
        del profile
        return settings_obj

    def _apply_timeout(settings_obj: object, *, disable_timeouts: bool) -> object:
        captured["timeout"] += 1
        del disable_timeouts
        return settings_obj

    def _run_training_command(**_kwargs: object) -> object:
        captured["train"] += 1
        return None

    monkeypatch.setattr(cli, "apply_cli_profile_override", _apply_profile)
    monkeypatch.setattr(cli, "apply_cli_timeout_override", _apply_timeout)
    monkeypatch.setattr(cli, "run_training_command", _run_training_command)

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    assert captured == {"profile": 1, "timeout": 1, "train": 1}


def test_cli_training_failure_logs_preserved_traceback(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training failures should log their real traceback outside the catch scope."""

    def _failure_disposition() -> WorkflowErrorDisposition:
        try:
            raise OSError("invalid audio bytes")
        except OSError as err:
            return classify_training_exception(err)

    monkeypatch.setattr(
        cli,
        "run_training_command",
        lambda **_kwargs: _failure_disposition(),
    )

    with caplog.at_level("ERROR"), pytest.raises(SystemExit) as exc_info:
        cli._run_training_or_exit(active_settings=config_module.reload_settings())

    assert exc_info.value.code == 1
    assert "OSError: invalid audio bytes" in caplog.text
    assert "NoneType: None" not in caplog.text


def test_cli_infer_path_calls_api_delegates_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Infer path should invoke API delegates exactly once on success path."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--preflight", "off"],
    )
    captured: dict[str, int] = {
        "profile": 0,
        "timeout": 0,
        "workflow_profile": 0,
        "infer": 0,
    }

    def _apply_profile(settings_obj: object, profile: object) -> object:
        captured["profile"] += 1
        del profile
        return settings_obj

    def _apply_timeout(settings_obj: object, *, disable_timeouts: bool) -> object:
        captured["timeout"] += 1
        del disable_timeouts
        return settings_obj

    def _resolve_workflow_profile(_settings_obj: object) -> str:
        captured["workflow_profile"] += 1
        return "fast"

    def _run_inference_command(**_kwargs: object) -> object:
        captured["infer"] += 1
        return (SimpleNamespace(timeline_csv_path=None), None)

    monkeypatch.setattr(cli, "apply_cli_profile_override", _apply_profile)
    monkeypatch.setattr(cli, "apply_cli_timeout_override", _apply_timeout)
    monkeypatch.setattr(cli, "resolve_cli_workflow_profile", _resolve_workflow_profile)
    monkeypatch.setattr(cli, "run_inference_command", _run_inference_command)

    cli.main()

    assert captured == {
        "profile": 1,
        "timeout": 1,
        "workflow_profile": 1,
        "infer": 1,
    }


def test_cli_preflight_path_calls_api_delegates_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight path should invoke one API gate delegate exactly once."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--preflight", "warn"],
    )
    captured: dict[str, object] = {}

    def _run_startup_preflight_cli_gate(**kwargs: object) -> object:
        captured["calls"] = int(cast(int | None, captured.get("calls")) or 0) + 1
        captured["kwargs"] = kwargs
        return ((), None)

    monkeypatch.setattr(
        cli,
        "run_startup_preflight_cli_gate",
        _run_startup_preflight_cli_gate,
    )
    monkeypatch.setattr(
        cli,
        "run_inference_command",
        lambda **_kwargs: (SimpleNamespace(timeline_csv_path=None), None),
    )

    cli.main()

    assert captured["calls"] == 1
    kwargs = cast(dict[str, object], captured["kwargs"])
    assert kwargs["settings"] is settings
    assert kwargs["mode"] == "warn"
    assert kwargs["profile"] is None
    assert kwargs["train_requested"] is False
    assert kwargs["file_path"] == "sample.wav"
    assert kwargs["no_transcript"] is False
    assert kwargs["calibrate_transcription_runtime"] is False


def test_cli_accept_restricted_backends_persists_active_profile_consent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLI opt-in flag should persist consent for active restricted profile backend."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setenv(
        "SER_RESTRICTED_BACKENDS_CONSENT_FILE",
        str(tmp_path / "restricted-backend-consent.json"),
    )
    monkeypatch.delenv("SER_ALLOWED_RESTRICTED_BACKENDS", raising=False)
    monkeypatch.delenv("SER_ENABLE_RESTRICTED_BACKENDS", raising=False)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "ser",
            "--profile",
            "accurate-research",
            "--accept-restricted-backends",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    persisted = load_persisted_backend_consents(settings=settings)
    assert "emotion2vec" in persisted
    assert persisted["emotion2vec"].consent_source == "cli_flag_accept_restricted"


def test_cli_accept_restricted_backends_delegates_to_api_runtime_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restricted-backend opt-in should route through API runtime helpers."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--profile", "accurate-research", "--accept-restricted-backends"],
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        cli,
        "run_restricted_backend_cli_gate",
        lambda **kwargs: (
            captured.setdefault("kwargs", kwargs),
            ((), 0),
        )[1],
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    kwargs = cast(dict[str, object], captured["kwargs"])
    assert kwargs["profile_resolution_enabled"] is True
    assert kwargs["train_requested"] is False
    assert kwargs["file_path"] is None
    assert kwargs["accept_restricted_backends"] is True
    assert kwargs["accept_all_restricted_backends"] is False


def test_cli_accept_all_restricted_backends_persists_all_and_exits_zero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Bulk opt-in flag should persist consent for all known restricted backends."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setenv(
        "SER_RESTRICTED_BACKENDS_CONSENT_FILE",
        str(tmp_path / "restricted-backend-consent.json"),
    )
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--accept-all-restricted-backends"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    persisted = load_persisted_backend_consents(settings=settings)
    assert "emotion2vec" in persisted
    assert persisted["emotion2vec"].consent_source == "cli_flag_accept_all"


def test_cli_interactive_restricted_backend_prompt_persists_consent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Interactive prompt should persist consent and continue command execution."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setenv(
        "SER_RESTRICTED_BACKENDS_CONSENT_FILE",
        str(tmp_path / "restricted-backend-consent.json"),
    )
    monkeypatch.delenv("SER_ALLOWED_RESTRICTED_BACKENDS", raising=False)
    monkeypatch.delenv("SER_ENABLE_RESTRICTED_BACKENDS", raising=False)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "ser",
            "--file",
            "sample.wav",
            "--profile",
            "accurate-research",
            "--preflight",
            "off",
        ],
    )
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")

    class FakePipeline:
        def run_training(self) -> None:
            raise AssertionError("Training path should not run for prediction command.")

        def run_inference(self, _request: object) -> object:
            return SimpleNamespace(timeline_csv_path=None)

    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    cli.main()

    persisted = load_persisted_backend_consents(settings=settings)
    assert "emotion2vec" in persisted
    assert persisted["emotion2vec"].consent_source == "interactive_prompt"


def test_cli_dispatches_configure_subcommand_with_global_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dataset configure subcommand should dispatch after pre-arg parsing."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--log-level", "DEBUG", "configure", "--show"],
    )
    captured: dict[str, object] = {}

    def _run_configure_command(argv: list[str], *, settings: object | None = None) -> int:
        captured["argv"] = argv
        captured["settings"] = settings
        return 0

    monkeypatch.setattr(
        "ser._internal.data.cli.run_configure_command",
        _run_configure_command,
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    assert captured["argv"] == ["--show"]
    assert isinstance(captured["settings"], config_module.AppConfig)


def test_cli_dispatches_data_subcommand_after_global_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dataset data subcommand should dispatch when global flags appear first."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--log-level", "INFO", "data", "download", "--dataset", "ravdess"],
    )
    captured: dict[str, object] = {}

    def _run_data_command(argv: list[str], *, settings: object | None = None) -> int:
        captured["argv"] = argv
        captured["settings"] = settings
        return 0

    monkeypatch.setattr(
        "ser._internal.data.cli.run_data_command",
        _run_data_command,
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    assert captured["argv"] == ["download", "--dataset", "ravdess"]
    assert isinstance(captured["settings"], config_module.AppConfig)


def test_cli_dispatches_doctor_subcommand_after_global_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Diagnostics doctor subcommand should dispatch when global flags appear first."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--log-level", "INFO", "doctor", "--strict"],
    )
    captured: dict[str, object] = {}

    def _run_doctor_command(argv: list[str], *, settings: object | None = None) -> int:
        captured["argv"] = argv
        captured["settings"] = settings
        return 0

    monkeypatch.setattr(
        "ser._internal.diagnostics.command.run_doctor_command",
        _run_doctor_command,
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    assert captured["argv"] == ["--strict"]
    assert isinstance(captured["settings"], config_module.AppConfig)


def test_cli_preflight_warn_mode_logs_findings_and_allows_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warn preflight should log findings but continue execution when non-blocking."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--preflight", "warn"],
    )
    captured: dict[str, object] = {}
    info_logs: list[str] = []

    def _run_startup_preflight_cli_gate(**kwargs: object) -> object:
        captured["kwargs"] = kwargs
        return (
            (
                (
                    "info",
                    "Startup preflight advisory: warning(s) detected. Run `ser doctor`.",
                ),
            ),
            None,
        )

    class FakePipeline:
        def run_inference(self, _request: object) -> object:
            captured["inference_called"] = True
            return SimpleNamespace(timeline_csv_path=None)

    monkeypatch.setattr(
        cli,
        "run_startup_preflight_cli_gate",
        _run_startup_preflight_cli_gate,
    )
    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())
    monkeypatch.setattr(
        cli.logger,
        "info",
        lambda msg, *args, **_kwargs: info_logs.append(msg % args if args else msg),
    )

    cli.main()

    kwargs = cast(dict[str, object], captured["kwargs"])
    assert kwargs["settings"] is settings
    assert kwargs["mode"] == "warn"
    assert kwargs["file_path"] == "sample.wav"
    assert kwargs["no_transcript"] is False
    assert kwargs["calibrate_transcription_runtime"] is False
    assert captured["inference_called"] is True
    assert any("Startup preflight advisory" in message for message in info_logs)
    assert any("ser doctor" in message for message in info_logs)


def test_cli_preflight_strict_mode_exits_two_on_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict preflight should fail command execution when warnings are present."""
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    settings = config_module.reload_settings()
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["ser", "--file", "sample.wav", "--preflight", "strict"],
    )
    captured: dict[str, object] = {}
    called = {"inference": False}

    def _run_startup_preflight_cli_gate(**kwargs: object) -> object:
        captured["settings"] = settings
        captured["kwargs"] = kwargs
        return (
            (
                (
                    "error",
                    "Startup preflight advisory: warning(s) detected. Run `ser doctor`.",
                ),
                ("error", "Startup preflight failed (mode=strict)."),
            ),
            2,
        )

    class FakePipeline:
        def run_inference(self, _request: object) -> object:
            called["inference"] = True
            return SimpleNamespace(timeline_csv_path=None)

    monkeypatch.setattr(
        cli,
        "run_startup_preflight_cli_gate",
        _run_startup_preflight_cli_gate,
    )
    monkeypatch.setattr(cli, "build_runtime_pipeline", lambda _settings: FakePipeline())

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
    kwargs = cast(dict[str, object], captured["kwargs"])
    assert kwargs["settings"] is settings
    assert kwargs["mode"] == "strict"
    assert kwargs["file_path"] == "sample.wav"
    assert kwargs["no_transcript"] is False
    assert kwargs["calibrate_transcription_runtime"] is False
    assert called["inference"] is False


def test_cli_dataset_workflow_configure_download_and_registry_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """End-to-end dataset workflow should persist consent and load registry manifests."""
    import ser._internal.data.data_loader as data_loader_module
    from ser._internal.data.dataset_consents import load_persisted_dataset_consents
    from ser._internal.data.dataset_registry import load_dataset_registry

    dataset_root = tmp_path / "datasets" / "ravdess"
    (dataset_root / "Actor_01").mkdir(parents=True, exist_ok=True)
    (dataset_root / "Actor_02").mkdir(parents=True, exist_ok=True)
    for seed, rel in enumerate(
        ("Actor_01/03-01-03-01-01-01-01.wav", "Actor_02/03-01-04-01-01-01-02.wav")
    ):
        rng = np.random.default_rng(seed)
        sf.write(dataset_root / rel, rng.uniform(-0.5, 0.5, 400).astype(np.float32), 16_000)
    kept = "Actor_01/03-01-03-01-01-01-01.wav"
    repeat = "Actor_01/03-01-03-01-01-02-01.wav"
    (dataset_root / repeat).write_bytes((dataset_root / kept).read_bytes())
    decision = LedgerEntry(
        corpus="ravdess",
        dataset_revision=ravdess_adapter.RAVDESS_DATASET_REVISION,
        sample_id=f"ravdess:{repeat}",
        kept_sample_id=f"ravdess:{kept}",
        reason="exact_repeat_same_label",
        normalized_audio_sha256=normalized_audio_sha256(dataset_root / repeat),
    )
    monkeypatch.setattr(
        ravdess_adapter,
        "RAVDESS_AUDIO_TREE_SHA1",
        git_tree_sha1(
            {
                path.relative_to(dataset_root).as_posix(): git_blob_sha1(path)
                for path in dataset_root.rglob("*.wav")
            }
        ),
    )
    monkeypatch.setattr(
        default_strategies,
        "load_builtin_curation_ledger",
        lambda: CurationLedger(ledger_id="fixture", version="1", entries=(decision,)),
    )
    manifest_path = tmp_path / "manifests" / "ravdess.jsonl"

    settings = cast(
        config_module.AppConfig,
        SimpleNamespace(
            default_language="en",
            emotions={"03": "happy", "04": "sad"},
            dataset=SimpleNamespace(
                folder=dataset_root,
                subfolder_prefix="Actor_*",
                extension="*.wav",
                manifest_paths=(),
                glob_pattern=str(dataset_root / "Actor_*" / "*.wav"),
            ),
            models=SimpleNamespace(
                folder=tmp_path / "data" / "models",
                num_cores=1,
            ),
            data_loader=SimpleNamespace(
                max_failed_file_ratio=1.0,
                max_workers=1,
            ),
        ),
    )

    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "configure_logging", lambda _level=None: 0)
    monkeypatch.setattr(cli, "reload_settings", lambda: settings)
    monkeypatch.setattr(data_loader_module, "reload_settings", lambda: settings)

    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "ser",
            "configure",
            "--accept-dataset-policy",
            "noncommercial",
            "--accept-dataset-license",
            "cc-by-nc-sa-4.0",
            "--persist",
        ],
    )
    with pytest.raises(SystemExit) as configure_exit:
        cli.main()
    assert configure_exit.value.code == 0

    persisted_consents = load_persisted_dataset_consents(settings=settings)
    assert persisted_consents.policy_consents["noncommercial"] == "ser configure"
    assert persisted_consents.license_consents["cc-by-nc-sa-4.0"] == "ser configure"

    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "ser",
            "--log-level",
            "INFO",
            "data",
            "download",
            "--dataset",
            "ravdess",
            "--dataset-root",
            str(dataset_root),
            "--manifest-path",
            str(manifest_path),
            "--skip-download",
        ],
    )
    with pytest.raises(SystemExit) as download_exit:
        cli.main()
    assert download_exit.value.code == 0
    assert manifest_path.is_file()

    registry = load_dataset_registry(settings=settings)
    assert "ravdess" in registry
    assert registry["ravdess"].manifest_path == manifest_path

    loaded = data_loader_module.load_utterances()
    assert loaded is not None
    assert [item.label for item in loaded] == ["happy", "sad"]
    assert all(item.corpus == "ravdess" for item in loaded)


def test_cli_help_lists_dataset_commands_and_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Top-level help should advertise dataset workflow commands and key flags."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "ser configure --show" in help_text
    assert "ser data registry" in help_text
    assert "ser data download --dataset" in help_text
    assert "--accept-dataset-policy" in help_text
    assert "--accept-dataset-license" in help_text
    assert "--persist" in help_text
    assert "--no-transcript" in help_text
    assert "--labels-csv-path" in help_text
    assert "--audio-base-dir" in help_text
    assert "--skip-download" in help_text
    assert "--source" in help_text
    assert "--source-revision" in help_text
    assert "--accept-license" in help_text


def test_cli_dataset_subcommand_help_includes_configure_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ser configure --help` should expose dataset consent flags."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "configure", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--accept-dataset-policy" in help_text
    assert "--accept-dataset-license" in help_text
    assert "--persist" in help_text
    assert "--show" in help_text


def test_cli_dataset_subcommand_help_includes_download_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ser data download --help` should expose dataset preparation flags."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "data", "download", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--dataset" in help_text
    assert "--dataset-root" in help_text
    assert "--manifest-path" in help_text
    assert "--labels-csv-path" in help_text
    assert "--audio-base-dir" in help_text
    assert "--skip-download" in help_text
    assert "--source" in help_text
    assert "--source-revision" in help_text
    assert "--accept-license" in help_text


def test_cli_dataset_subcommand_help_includes_registry_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ser data registry --help` should expose registry inspection flags."""
    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(cli.sys, "argv", ["ser", "data", "registry", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--show" in help_text
    assert "--format" in help_text
    assert "--strict" in help_text


@pytest.mark.parametrize("profile", ["fast", "medium", "accurate", "accurate-research"])
def test_cli_train_refuses_invalid_training_inventory_for_all_safe_profiles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile: Literal["fast", "medium", "accurate", "accurate-research"],
) -> None:
    """Invalid SER_TRAINING_INVENTORY_FILE exits 2 before training on every profile."""
    from ser._internal.config.schema import encoder_analysis_file

    _patch_common_cli_dependencies(monkeypatch)
    monkeypatch.setattr(
        cli,
        "run_training_command",
        lambda **_kwargs: pytest.fail("training should not start after inventory refusal"),
    )
    settings = config_module.reload_settings()
    active_settings = cli.apply_cli_profile_override(settings, profile)
    model_output = (
        active_settings.models.model_file
        if profile == "fast"
        else encoder_analysis_file(
            active_settings.models,
            "medium" if profile == "medium" else "accurate",
        )
    )

    for invalid_path in (tmp_path, model_output):
        monkeypatch.setenv("SER_TRAINING_INVENTORY_FILE", str(invalid_path))
        monkeypatch.setattr(
            cli.sys,
            "argv",
            ["ser", "--train", "--profile", profile, "--preflight", "off"],
        )
        with pytest.raises(SystemExit) as exc_info:
            cli.main()
        assert exc_info.value.code == 2


def test_classify_training_exception_maps_consent_and_policy_refusals_to_exit_2() -> None:
    """Dataset consent and restricted-backend policy refusals in training map to exit code 2."""
    from ser._internal.data.dataset_consents import DatasetConsentError
    from ser._internal.license_check import BackendLicensePolicyError

    for err in (
        DatasetConsentError("missing dataset consent"),
        BackendLicensePolicyError("restricted backend not opted in"),
    ):
        disposition = classify_training_exception(err)
        assert disposition.exit_code == 2
        assert disposition.include_traceback is False
        assert disposition.message == str(err)


def test_classify_inference_exception_maps_analysis_model_refusals_to_exit_2() -> None:
    """Analysis model refusal errors map to exit code 2 without traceback in CLI inference."""
    from ser._internal.analysis.artifact import _ModelRefused
    from ser._internal.analysis.errors import (
        AnalysisFeatureVersionError,
        AnalysisModelNotConformingError,
        AnalysisModelUnavailableError,
    )
    from ser._internal.runtime.commands import classify_inference_exception

    for err in (
        AnalysisModelUnavailableError("No model file is available."),
        AnalysisModelNotConformingError("The legacy model requires baseline opt-in."),
        AnalysisFeatureVersionError("Unsupported handcrafted feature version 99."),
        _ModelRefused("The model digest does not match."),
    ):
        disposition = classify_inference_exception(err)
        assert disposition.exit_code == 2
        assert disposition.include_traceback is False
        assert disposition.message == str(err)
