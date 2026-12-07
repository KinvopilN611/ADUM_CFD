"""Every .py file copied into a cluster mesh case must run on the cluster's Python 3.6."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from modules.openfoam_runner.cluster_runner import ClusterConfig, ClusterRunner

BANNED = {
    "from __future__ import annotations": re.compile(r"from\s+__future__\s+import\s+annotations"),
    "dataclasses": re.compile(r"\bdataclass(es)?\b"),
    "walrus": re.compile(r"(?<!\[):=(?!\])"),
    "capture_output": re.compile(r"\bcapture_output\b"),
    "text=True": re.compile(r"\btext\s*=\s*True\b"),
    "removeprefix/removesuffix": re.compile(r"\.remove(prefix|suffix)\("),
    "f-string '='": re.compile(r"\{[^{}'\"]*[^{}=!<>'\"\s]\s*=\s*(![rsa])?(:[^{}]*)?\}"),
    "PEP 585 generic": re.compile(r"\b(list|dict|tuple|set|frozenset|type)\["),
    "PEP 604 union": re.compile(r"\|\s*None\b"),
}


def _copied_python_files(tmp_path: Path) -> list[Path]:
    for container in ("/opt/of.sif", None):
        case = tmp_path / f"case-{bool(container)}"
        case.mkdir()
        ClusterRunner(ClusterConfig(container_path=container)).generate_mesh_slurm(str(case), 4)
    files = sorted(tmp_path.glob("case-*/*.py"))
    assert files, "generate_mesh_slurm copied no .py file"
    return files


def test_copied_cluster_scripts_are_python36_compatible(tmp_path: Path) -> None:
    for path in _copied_python_files(tmp_path):
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path), feature_version=(3, 6))
        found = [name for name, pattern in BANNED.items() if pattern.search(source)]
        assert not found, f"{path.name} uses Python >3.6 constructs: {found}"


@pytest.mark.parametrize(
    "snippet",
    [
        "from __future__ import annotations",
        "@dataclass\nclass A: pass",
        "if (n := 1): pass",
        "subprocess.run(x, capture_output=True)",
        "subprocess.run(x, text=True)",
        "s.removeprefix('a')",
        "f'{x=}'",
        "def f(a: list[int]): pass",
        "def f(a: int | None): pass",
    ],
)
def test_banned_patterns_detect_newer_syntax(snippet: str) -> None:
    assert any(pattern.search(snippet) for pattern in BANNED.values())


def test_ordinary_fstrings_are_not_flagged() -> None:
    assert not BANNED["f-string '='"].search("f'{failed[-1]} and {x!r:>5}'")


def test_positional_only_parameters_are_rejected_by_the_parser() -> None:
    with pytest.raises(SyntaxError):
        ast.parse("def f(a, /): pass", feature_version=(3, 6))
