from __future__ import annotations

import os
import shutil
from pathlib import Path


AVL_DEFAULT_PATH = str(Path.home() / "Downloads" / "avl352.exe")
LF_XFOIL_DEFAULT_PATH = str(Path.home() / "Documents" / "Xfoil" / "xfoil.exe")
XFOIL_DEFAULT_PATH = str(Path.home() / "Documents" / "Xfoil" / "xfoil.exe")


class BinaryResolutionError(RuntimeError):
    def __init__(
        self,
        label: str,
        env_var: str,
        env_value: str | None,
        default_path: str,
        command: str,
    ):
        self.label = label
        self.env_var = env_var
        self.env_value = env_value
        self.default_path = default_path
        self.command = command
        env_source = f"{env_var}={env_value!r}" if env_value else f"{env_var} (unset)"
        super().__init__(
            f"{label} executable not found. Tried {env_source}, "
            f"default '{default_path}', and PATH command '{command}'."
        )


def _existing_file(value: str | os.PathLike[str] | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text)
    if path.is_file():
        return str(path)
    return None


def resolve_binary(
    *,
    label: str,
    env_var: str,
    default_path: str,
    command: str,
    environ: dict[str, str] | None = None,
) -> str:
    environment = os.environ if environ is None else environ

    env_path = _existing_file(environment.get(env_var))
    if env_path is not None:
        return env_path

    default_match = _existing_file(default_path)
    if default_match is not None:
        return default_match

    command_match = shutil.which(command)
    if command_match:
        command_path = _existing_file(command_match)
        if command_path is not None:
            return command_path

    env_value = environment.get(env_var)
    raise BinaryResolutionError(label, env_var, env_value, default_path, command)


def resolve_avl_path(
    default_path: str = AVL_DEFAULT_PATH,
    environ: dict[str, str] | None = None,
) -> str:
    return resolve_binary(
        label="AVL",
        env_var="AVL_EXE",
        default_path=default_path,
        command="avl",
        environ=environ,
    )


def resolve_xfoil_path(
    default_path: str = XFOIL_DEFAULT_PATH,
    environ: dict[str, str] | None = None,
) -> str:
    return resolve_binary(
        label="XFoil",
        env_var="XFOIL_EXE",
        default_path=default_path,
        command="xfoil",
        environ=environ,
    )
