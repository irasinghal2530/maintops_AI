"""The package boundaries, checked from the source: RAG and the equipment tools stay independent."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import maintops_ai
from maintops_ai.cli import build_parser

PACKAGE = Path(maintops_ai.__file__).parent

FORBIDDEN = {
    "rag": {"tools", "equipment", "agent", "evaluation"},
    "tools": {"rag", "agent", "evaluation", "llm"},
    "equipment": {"rag", "tools", "agent", "evaluation", "llm"},
    "agent": {"evaluation"},
}


def internal_imports(path: Path) -> set[str]:
    """Top-level maintops_ai parts a file imports, including imports inside functions."""
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path}: use absolute imports"
            names += [f"{node.module}.{alias.name}" for alias in node.names]
    return {name.split(".")[1] for name in names if name.startswith("maintops_ai.")}


@pytest.mark.parametrize("package", FORBIDDEN)
def test_package_boundaries(package):
    files = list((PACKAGE / package).rglob("*.py"))
    assert files
    for path in files:
        assert not internal_imports(path) & FORBIDDEN[package], path


def test_runtime_imports_stay_light():
    """PyTorch and Docling must load on first use, not when the agent or RAG modules are imported."""
    code = ("import sys, maintops_ai.agent.agent, maintops_ai.rag.generator; "
            "print([m for m in ('torch', 'sentence_transformers', 'docling', 'sklearn') if m in sys.modules])")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize("argv", [
    ["ask", "q"], ["search", "q", "--method", "sparse"], ["agent", "q"], ["ingest"], ["ingest", "chunk", "--check"],
    ["simulate"], ["eval", "retrieval", "hybrid"], ["eval", "answers", "3"], ["eval", "agent", "V1"], ["eval", "anomaly"],
])
def test_cli_commands_parse(argv):
    assert callable(build_parser().parse_args(argv).function)
