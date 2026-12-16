import ast
import pathlib
import re
import warnings

ROOT = pathlib.Path(__file__).parent.parent


def declared_min_python() -> tuple:
    pyproject = (ROOT / "pyproject.toml").read_text()
    match = re.search(r'requires-python\s*=\s*">=\s*(\d+)\.(\d+)"', pyproject)
    assert match is not None
    return (int(match.group(1)), int(match.group(2)))


def evaluated_annotations(tree: ast.Module):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = node.args
            for arg in arguments.posonlyargs + arguments.args + arguments.kwonlyargs + [arguments.vararg, arguments.kwarg]:
                if arg is not None and arg.annotation is not None:
                    yield arg.annotation
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation


def required_min_python(tree: ast.Module) -> tuple:
    # Annotations are evaluated when functions are defined, unless the module has `from __future__ import annotations`
    if any(isinstance(node, ast.ImportFrom) and node.module == "__future__" and any(a.name == "annotations" for a in node.names)
           for node in tree.body):
        return (3, 0)
    required = (3, 0)
    for annotation in evaluated_annotations(tree):
        for node in ast.walk(annotation):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
                required = max(required, (3, 10))  # PEP 604 unions, e.g. `float | None`
            elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in {"list", "dict", "set", "frozenset", "tuple", "type"}:
                required = max(required, (3, 9))  # PEP 585 generics, e.g. `list[float]`
    return required


def test_requires_python_covers_the_annotations_used():
    declared = declared_min_python()
    for path in (ROOT / "flowpaths").rglob("*.py"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # e.g. invalid escape sequences in docstrings
            tree = ast.parse(path.read_text())
        required = required_min_python(tree)
        assert declared >= required, f"{path.relative_to(ROOT)} needs Python >= {required}, but pyproject.toml declares >= {declared}"


def test_python_version_statements_agree_with_pyproject():
    declared = "%d.%d" % declared_min_python()
    for name in ["README.md", "CONTRIBUTING.md", "docs/faq.md"]:
        text = (ROOT / name).read_text()
        for version in re.findall(r"Python\s*(?:>=\s*)?(3\.\d+)", text):
            assert version == declared, f"{name} states Python {version}, but pyproject.toml declares >= {declared}"
