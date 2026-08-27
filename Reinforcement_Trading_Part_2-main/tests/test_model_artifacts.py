import json
from pathlib import Path

import pytest

from model_artifacts import load_run_info, resolve_project_path, resolve_sb3_model_path


class TestResolveProjectPath:
    def test_relative_path_joined_to_base_dir(self, tmp_path):
        assert resolve_project_path("models/ppo.zip", base_dir=tmp_path) == tmp_path / "models/ppo.zip"

    def test_relative_path_unchanged_without_base_dir(self):
        assert resolve_project_path("models/ppo.zip") == Path("models/ppo.zip")

    def test_absolute_path_ignores_base_dir(self, tmp_path):
        absolute = Path("/opt/models/ppo.zip")
        assert resolve_project_path(absolute, base_dir=tmp_path) == absolute

    def test_does_not_require_existence(self, tmp_path):
        resolved = resolve_project_path("missing.zip", base_dir=tmp_path)
        assert not resolved.exists()
        assert resolved == tmp_path / "missing.zip"

    def test_accepts_path_objects(self, tmp_path):
        assert resolve_project_path(Path("a/b.zip"), base_dir=str(tmp_path)) == tmp_path / "a/b.zip"


class TestResolveSb3ModelPath:
    def test_returns_requested_path_when_present(self, tmp_path):
        target = tmp_path / "ppo.zip"
        target.touch()
        assert resolve_sb3_model_path("ppo.zip", base_dir=tmp_path) == target

    def test_falls_back_to_legacy_save_without_zip_suffix(self, tmp_path):
        legacy = tmp_path / "ppo_lr6e-05_ent0.03"
        legacy.touch()
        requested = f"{legacy.name}.zip"
        assert resolve_sb3_model_path(requested, base_dir=tmp_path) == legacy

    def test_appends_zip_when_requested_without_suffix(self, tmp_path):
        zipped = tmp_path / "ppo.zip"
        zipped.touch()
        assert resolve_sb3_model_path("ppo", base_dir=tmp_path) == zipped

    def test_prefers_exact_request_over_fallback(self, tmp_path):
        exact = tmp_path / "ppo"
        exact.touch()
        (tmp_path / "ppo.zip").touch()
        assert resolve_sb3_model_path("ppo", base_dir=tmp_path) == exact

    def test_suffix_match_is_case_insensitive(self, tmp_path):
        legacy = tmp_path / "ppo_v1.2"
        legacy.touch()
        assert resolve_sb3_model_path("ppo_v1.2.ZIP", base_dir=tmp_path) == legacy

    def test_missing_artifact_lists_attempted_paths(self, tmp_path):
        with pytest.raises(FileNotFoundError) as excinfo:
            resolve_sb3_model_path("ppo.zip", base_dir=tmp_path)
        message = str(excinfo.value)
        assert str(tmp_path / "ppo.zip") in message
        assert str(tmp_path / "ppo") in message


class TestLoadRunInfo:
    def test_returns_path_and_parsed_payload(self, tmp_path):
        payload = {"model_path": "models/ppo.zip", "feature_cols": ["ret1_atr"]}
        (tmp_path / "run_info.json").write_text(json.dumps(payload))
        path, info = load_run_info(tmp_path)
        assert path == tmp_path / "run_info.json"
        assert info == payload

    def test_missing_file_raises_with_guidance(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="train_ppo.py first"):
            load_run_info(tmp_path)

    def test_accepts_string_directory(self, tmp_path):
        (tmp_path / "run_info.json").write_text("{}")
        _, info = load_run_info(str(tmp_path))
        assert info == {}

    def test_invalid_json_propagates(self, tmp_path):
        (tmp_path / "run_info.json").write_text("{not json")
        with pytest.raises(json.JSONDecodeError):
            load_run_info(tmp_path)
