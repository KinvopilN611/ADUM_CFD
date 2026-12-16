import importlib

import pytest

from binary_paths import (
    BinaryResolutionError,
    resolve_avl_path,
    resolve_xfoil_path,
)


@pytest.mark.parametrize(
    ("env_var", "resolver", "command"),
    [
        ("AVL_EXE", resolve_avl_path, "avl"),
        ("XFOIL_EXE", resolve_xfoil_path, "xfoil"),
    ],
)
def test_env_binary_wins_over_default(
    tmp_path,
    monkeypatch,
    env_var,
    resolver,
    command,
):
    env_binary = tmp_path / f"{command}-env"
    default_binary = tmp_path / f"{command}-default"
    env_binary.write_text("")
    default_binary.write_text("")
    monkeypatch.setenv(env_var, str(env_binary))

    assert resolver(str(default_binary)) == str(env_binary)


@pytest.mark.parametrize(
    ("env_var", "resolver", "command"),
    [
        ("AVL_EXE", resolve_avl_path, "avl"),
        ("XFOIL_EXE", resolve_xfoil_path, "xfoil"),
    ],
)
def test_default_binary_used_when_env_unset(
    tmp_path,
    monkeypatch,
    env_var,
    resolver,
    command,
):
    default_binary = tmp_path / f"{command}-default"
    default_binary.write_text("")
    monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr("binary_paths.shutil.which", lambda name: None)

    assert resolver(str(default_binary)) == str(default_binary)


@pytest.mark.parametrize(
    ("env_var", "resolver", "command"),
    [
        ("AVL_EXE", resolve_avl_path, "avl"),
        ("XFOIL_EXE", resolve_xfoil_path, "xfoil"),
    ],
)
def test_missing_everything_reports_sources(
    tmp_path,
    monkeypatch,
    env_var,
    resolver,
    command,
):
    missing_env = tmp_path / f"{command}-missing-env"
    missing_default = tmp_path / f"{command}-missing-default"
    monkeypatch.setenv(env_var, str(missing_env))
    monkeypatch.setattr("binary_paths.shutil.which", lambda name: None)

    with pytest.raises(BinaryResolutionError) as exc_info:
        resolver(str(missing_default))

    message = str(exc_info.value)
    assert env_var in message
    assert str(missing_default) in message
    assert command in message


def test_binary_paths_import_does_not_raise():
    module = importlib.import_module("binary_paths")
    assert module.resolve_avl_path
    assert module.resolve_xfoil_path
    assert importlib.import_module("lf_evaluator")
    assert importlib.import_module("multi_fidelity_campaign")
