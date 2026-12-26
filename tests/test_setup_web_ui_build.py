"""Tests for the web UI build prerequisites in ``setup.py``."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest


def _load_setup_module() -> ModuleType:
    """Load repo-root ``setup.py`` without running the real ``setup()``.

    ``setup.py`` calls ``setup(...)`` at module scope, which would drive
    setuptools off pytest's argv; patch it to a no-op during load so we
    can exercise the module's helpers in isolation.
    """
    path = Path(__file__).resolve().parents[1] / "setup.py"
    spec = importlib.util.spec_from_file_location("_omnigent_setup_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    setuptools = ModuleType("setuptools")
    setuptools.setup = mock.Mock()  # type: ignore[attr-defined]
    setuptools_command = ModuleType("setuptools.command")
    setuptools_build_py = ModuleType("setuptools.command.build_py")
    setuptools_build_py.build_py = type("build_py", (), {})  # type: ignore[attr-defined]
    setuptools_sdist = ModuleType("setuptools.command.sdist")
    setuptools_sdist.sdist = type("sdist", (), {})  # type: ignore[attr-defined]
    with mock.patch.dict(
        sys.modules,
        {
            "setuptools": setuptools,
            "setuptools.command": setuptools_command,
            "setuptools.command.build_py": setuptools_build_py,
            "setuptools.command.sdist": setuptools_sdist,
        },
    ):
        spec.loader.exec_module(module)
    return module


def _run_node_version_check(module: ModuleType, version_output: str) -> str:
    """Invoke the Node.js gate with ``node --version`` stubbed."""
    completed = mock.Mock(stdout=version_output)
    with (
        mock.patch("shutil.which", return_value="/usr/bin/node"),
        mock.patch.object(module.subprocess, "run", return_value=completed),
    ):
        return module._require_supported_node()


def test_node_22_13_passes() -> None:
    module = _load_setup_module()
    assert _run_node_version_check(module, "v22.13.0\n") == "22.13.0"


@pytest.mark.parametrize("version", ["v23.0.0\n", "v24.14.0\n", "v25.2.1\n"])
def test_newer_node_versions_pass(version: str) -> None:
    module = _load_setup_module()
    assert _run_node_version_check(module, version) == version.strip().lstrip("v")


@pytest.mark.parametrize("version", ["v22.12.0\n", "v20.20.1\n"])
def test_older_node_fails(version: str) -> None:
    module = _load_setup_module()
    with pytest.raises(SystemExit) as excinfo:
        _run_node_version_check(module, version)
    message = str(excinfo.value)
    assert "Node.js 22.13.0 or newer is required" in message
    assert version.strip().lstrip("v") in message
    assert "https://nodejs.org/en/download" in message
    assert "OMNIGENT_SKIP_WEB_UI=true" in message


def test_unparseable_version_fails() -> None:
    module = _load_setup_module()
    with pytest.raises(SystemExit) as excinfo:
        _run_node_version_check(module, "not-a-version\n")
    message = str(excinfo.value)
    assert "could not parse Node.js version not-a-version" in message
    assert "Node.js 22.13.0 or newer is required" in message
    assert "https://nodejs.org/en/download" in message
    assert "OMNIGENT_SKIP_WEB_UI=true" in message


def test_node_missing_fails() -> None:
    module = _load_setup_module()
    with mock.patch("shutil.which", return_value=None):
        with pytest.raises(SystemExit) as excinfo:
            module._require_supported_node()
    message = str(excinfo.value)
    assert "Node.js not found on PATH" in message
    assert "Node.js 22.13.0 or newer is required" in message
    assert "https://nodejs.org/en/download" in message
    assert "OMNIGENT_SKIP_WEB_UI=true" in message


def test_node_version_probe_failure_fails() -> None:
    module = _load_setup_module()
    with (
        mock.patch("shutil.which", return_value="/usr/bin/node"),
        mock.patch.object(
            module.subprocess,
            "run",
            side_effect=OSError("boom"),
        ),
    ):
        with pytest.raises(SystemExit) as excinfo:
            module._require_supported_node()
    message = str(excinfo.value)
    assert "could not determine the Node.js version" in message
    assert "Node.js 22.13.0 or newer is required" in message
    assert "https://nodejs.org/en/download" in message
    assert "OMNIGENT_SKIP_WEB_UI=true" in message


def test_skip_web_ui_bypasses_node_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_setup_module()
    monkeypatch.setenv("OMNIGENT_SKIP_WEB_UI", "true")
    require_node = mock.Mock()
    with mock.patch.object(module, "_require_supported_node", require_node):
        module._GenerateBuildInfo._build_web_ui(object())
    require_node.assert_not_called()


def test_newer_node_build_failure_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_setup_module()
    monkeypatch.delenv("OMNIGENT_SKIP_WEB_UI", raising=False)
    monkeypatch.setenv("OMNIGENT_BUILD_WEB_UI", "1")
    failure = module.subprocess.CalledProcessError(
        1,
        ["pnpm", "install"],
        stderr="ERR_PNPM_UNSUPPORTED_ENGINE: use Node.js 22.13.0 or newer",
    )
    with (
        mock.patch.object(module, "_require_supported_node", return_value="25.2.1"),
        mock.patch("shutil.which", return_value="/usr/bin/pnpm"),
        mock.patch.object(module.subprocess, "run", side_effect=failure),
        pytest.raises(SystemExit) as excinfo,
    ):
        module._GenerateBuildInfo._build_web_ui(object())
    message = str(excinfo.value)
    assert "web UI build failed on Node.js 25.2.1" in message
    assert "ERR_PNPM_UNSUPPORTED_ENGINE" in message
    assert "upgrade to Node.js 22.13.0 or newer" in message
    assert "OMNIGENT_SKIP_WEB_UI=true" in message
    assert excinfo.value.__cause__ is failure


def test_real_node_floor_matches_pinned_pnpm() -> None:
    """Exercise the setup gate and pinned pnpm with real boundary binaries.

    Set both environment variables to opt in. Keeping this test explicit avoids
    downloading Node during ordinary pytest runs while providing a real
    toolchain check that cannot pass from mocked ``node --version`` output.
    """
    node_paths = {
        "22.12.0": os.environ.get("OMNIGENT_TEST_NODE_22_12"),
        "22.13.0": os.environ.get("OMNIGENT_TEST_NODE_22_13"),
    }
    if not any(node_paths.values()):
        pytest.skip(
            "set OMNIGENT_TEST_NODE_22_12 and OMNIGENT_TEST_NODE_22_13 "
            "to run the real toolchain boundary check"
        )
    assert all(node_paths.values()), "both real Node boundary binaries are required"

    root = Path(__file__).resolve().parents[1]
    package_manager = json.loads((root / "package.json").read_text())["packageManager"]
    assert package_manager == "pnpm@11.15.1"
    module = _load_setup_module()

    for expected_version, raw_node_path in node_paths.items():
        assert raw_node_path is not None
        node_path = Path(raw_node_path).resolve()
        assert node_path.is_file(), f"Node binary not found: {node_path}"
        version_result = subprocess.run(
            [node_path, "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert version_result.stdout.strip() == f"v{expected_version}"

        with mock.patch("shutil.which", return_value=str(node_path)):
            if expected_version == "22.12.0":
                with pytest.raises(SystemExit):
                    module._require_supported_node()
            else:
                assert module._require_supported_node() == expected_version

        corepack_path = node_path.parent / "corepack"
        assert corepack_path.is_file(), f"Corepack not found: {corepack_path}"
        env = {
            **os.environ,
            "COREPACK_DEFAULT_TO_LATEST": "0",
            "COREPACK_ENABLE_DOWNLOAD_PROMPT": "0",
            "PATH": f"{node_path.parent}{os.pathsep}{os.environ['PATH']}",
        }
        pnpm_result = subprocess.run(
            [corepack_path, "pnpm", "--version"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        output = f"{pnpm_result.stdout}\n{pnpm_result.stderr}"
        if expected_version == "22.12.0":
            assert pnpm_result.returncode != 0
            assert "requires at least Node.js v22.13" in output
        else:
            assert pnpm_result.returncode == 0, output
            assert "11.15.1" in pnpm_result.stdout


def _init_fake_web_repo(root: Path) -> Path:
    """Create a minimal repo layout with frontend inputs under ``root``."""
    (root / "package.json").write_text('{"name": "omnigent"}\n', encoding="utf-8")
    (root / "pnpm-lock.yaml").write_text("lockfileVersion: '9.0'\n", encoding="utf-8")
    (root / "pnpm-workspace.yaml").write_text("packages:\n  - 'web'\n", encoding="utf-8")
    (root / "web" / "src").mkdir(parents=True)
    (root / "web" / "package.json").write_text('{"name": "web"}\n', encoding="utf-8")
    (root / "web" / "src" / "App.tsx").write_text(
        "export const App = () => 'v1';\n", encoding="utf-8"
    )
    return root / "omnigent" / "server" / "static" / "web-ui"


def _run_build_with_fake_pnpm(
    module: ModuleType,
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> list[list[str]]:
    """Run ``_build_web_ui`` against ``root`` with pnpm stubbed and return pnpm cmds."""
    monkeypatch.setattr(module, "_REPO_ROOT", root)
    bundle_dir = root / "omnigent" / "server" / "static" / "web-ui"
    pnpm_calls: list[list[str]] = []
    real_run = subprocess.run

    def fake_run(
        cmd: list[str], *args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[object]:
        if cmd and cmd[0] == "/usr/bin/pnpm":
            pnpm_calls.append(list(cmd))
            if "build" in cmd:
                bundle_dir.mkdir(parents=True, exist_ok=True)
                (bundle_dir / "index.html").write_text("<html>v</html>\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)
        return real_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    with (
        mock.patch.object(module, "_require_supported_node", return_value="22.13.0"),
        mock.patch("shutil.which", return_value="/usr/bin/pnpm"),
        mock.patch.object(module.subprocess, "run", side_effect=fake_run),
    ):
        module._GenerateBuildInfo._build_web_ui(object())
    return pnpm_calls


def test_existing_bundle_without_stamp_rebuilds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_setup_module()
    monkeypatch.delenv("OMNIGENT_SKIP_WEB_UI", raising=False)
    monkeypatch.delenv("OMNIGENT_BUILD_WEB_UI", raising=False)
    bundle_dir = _init_fake_web_repo(tmp_path)
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "index.html").write_text("<html>old</html>\n", encoding="utf-8")

    calls = _run_build_with_fake_pnpm(module, tmp_path, monkeypatch)

    assert len(calls) == 2
    assert (bundle_dir / ".build-stamp.json").is_file()


def test_fresh_bundle_skips_rebuild_until_inputs_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_setup_module()
    monkeypatch.delenv("OMNIGENT_SKIP_WEB_UI", raising=False)
    monkeypatch.delenv("OMNIGENT_BUILD_WEB_UI", raising=False)
    bundle_dir = _init_fake_web_repo(tmp_path)

    # First build populates bundle + stamp.
    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2
    first_stamp = json.loads((bundle_dir / ".build-stamp.json").read_text(encoding="utf-8"))

    # Unchanged inputs take the fast path without invoking pnpm or node.
    assert _run_build_with_fake_pnpm(module, tmp_path, monkeypatch) == []

    # Modifying a web source file invalidates the stamp and triggers a rebuild.
    (tmp_path / "web" / "src" / "App.tsx").write_text(
        "export const App = () => 'v2';\n", encoding="utf-8"
    )
    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2
    second_stamp = json.loads((bundle_dir / ".build-stamp.json").read_text(encoding="utf-8"))
    assert second_stamp["fingerprint"] != first_stamp["fingerprint"]

    # Modifying root lockfile also invalidates the stamp.
    (tmp_path / "pnpm-lock.yaml").write_text("lockfileVersion: '9.1'\n", encoding="utf-8")
    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2

    # Unchanged again skips.
    assert _run_build_with_fake_pnpm(module, tmp_path, monkeypatch) == []


def test_corrupt_stamp_triggers_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_setup_module()
    monkeypatch.delenv("OMNIGENT_SKIP_WEB_UI", raising=False)
    monkeypatch.delenv("OMNIGENT_BUILD_WEB_UI", raising=False)
    bundle_dir = _init_fake_web_repo(tmp_path)
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "index.html").write_text("<html>old</html>\n", encoding="utf-8")
    (bundle_dir / ".build-stamp.json").write_text("{corrupt", encoding="utf-8")

    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2
    stamp = json.loads((bundle_dir / ".build-stamp.json").read_text(encoding="utf-8"))
    assert isinstance(stamp["fingerprint"], str) and stamp["fingerprint"]


def test_force_env_rebuilds_even_with_matching_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_setup_module()
    monkeypatch.delenv("OMNIGENT_SKIP_WEB_UI", raising=False)
    monkeypatch.delenv("OMNIGENT_BUILD_WEB_UI", raising=False)
    _init_fake_web_repo(tmp_path)

    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2
    monkeypatch.setenv("OMNIGENT_BUILD_WEB_UI", "1")
    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2


def test_git_repo_fingerprint_excludes_ignored_and_tracks_untracked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_setup_module()
    monkeypatch.delenv("OMNIGENT_SKIP_WEB_UI", raising=False)
    monkeypatch.delenv("OMNIGENT_BUILD_WEB_UI", raising=False)
    bundle_dir = _init_fake_web_repo(tmp_path)
    (tmp_path / ".gitignore").write_text("web/node_modules/\nomnigent/server/static/web-ui/\n")

    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        env=git_env,
    )
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()

    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2
    stamp = json.loads((bundle_dir / ".build-stamp.json").read_text(encoding="utf-8"))
    assert stamp["commit"] == head_sha

    # Gitignored files under web/ do not trigger a rebuild.
    ignored = tmp_path / "web" / "node_modules" / "pkg" / "index.js"
    ignored.parent.mkdir(parents=True)
    ignored.write_text("module.exports = 1;\n", encoding="utf-8")
    assert _run_build_with_fake_pnpm(module, tmp_path, monkeypatch) == []

    # Untracked non-ignored files under web/ do trigger a rebuild.
    (tmp_path / "web" / "src" / "Extra.tsx").write_text(
        "export const Extra = 1;\n", encoding="utf-8"
    )
    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2

    # Deleting a tracked file under web/ triggers a rebuild.
    (tmp_path / "web" / "src" / "App.tsx").unlink()
    assert len(_run_build_with_fake_pnpm(module, tmp_path, monkeypatch)) == 2
