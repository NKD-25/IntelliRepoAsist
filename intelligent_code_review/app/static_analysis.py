"""Static analysis for changed code.

Two layers of analysis:

1. **External tools** (bandit, pylint, radon) run via subprocess with a
   timeout. Results are mapped onto the unified :class:`Issue` schema.
   If a tool is missing or times out we degrade gracefully and continue.

2. **Custom AST-based detectors** that never depend on external tools:
   SQL injection, unsafe yaml.load, dangerous calls (eval/exec/os.system/
   subprocess shell=True), hardcoded secrets, and unsafe deserialization
   (pickle/marshal).

Every finding is normalized into :class:`app.schemas.Issue`.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

from app.config import settings
from app.schemas import Issue, Metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom AST detectors
# ---------------------------------------------------------------------------

# Patterns matched against literal string values of assignments.
_SECRET_PATTERNS: list[tuple[str, str, str]] = [
    (
        "hardcoded_secret",
        r"AKIA[0-9A-Z]{16}",  # AWS access key id
        "AWS access key id detected.",
    ),
    (
        "hardcoded_secret",
        r"(?i)(sk|pk|api_key|apikey|secret|token|password|passwd|client_secret)\s*[:=]\s*['\"][^'\"]{8,}['\"]",
        "Hardcoded secret-like value assigned to a variable.",
    ),
    (
        "hardcoded_secret",
        r"(?i)-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----",
        "Embedded private key material detected.",
    ),
]

# Names that are dangerous when imported or called.
_DANGEROUS_CALLS: dict[str, tuple[str, str]] = {
    "eval": ("dangerous_eval", "Uses of eval() execute arbitrary code."),
    "exec": ("dangerous_eval", "Uses of exec() execute arbitrary code."),
    "input": ("dangerous_input", "Python 2-style input() evaluates user input."),
}

# subprocess/related attributes that are dangerous without restriction.
_DANGEROUS_ATTRS: dict[str, str] = {
    "os.system": "Dangerous shell call os.system().",
    "pickle.load": "Unsafe deserialization via pickle.load().",
    "pickle.loads": "Unsafe deserialization via pickle.loads().",
    "marshal.load": "Unsafe deserialization via marshal.load().",
    "marshal.loads": "Unsafe deserialization via marshal.loads().",
    "yaml.load": "yaml.load() without a SafeLoader can deserialize arbitrary objects.",
}


def _parse_source(source: str) -> ast.Module | None:
    """Parse ``source`` returning an AST, or None on syntax errors."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    return tree


def detect_sql_injection(source: str) -> list[Issue]:
    """Detect SQL built with string interpolation (f-strings, %-formatting).

    Flags assignments and call args whose value is a string containing SQL
    keywords *and* interpolation syntax like ``{var}`` or ``%s`` / ``%(x)s``
    formatting that mixes user input.
    """
    issues: list[Issue] = []
    tree = _parse_source(source)
    if tree is None:
        return issues

    sql_kw = re.compile(
        r"\b(SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|CREATE\s+TABLE|DROP\s+TABLE|ALTER)\b",
        re.IGNORECASE,
    )
    interpolation = re.compile(r"(f['\"]|[%]\s*[sd]|\{[\w_.]+\})")

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if sql_kw.search(value) and (interpolation.search(value) or "%(" in value):
                issues.append(
                    Issue(
                        type="sql_injection",
                        severity="high",
                        line=getattr(node, "lineno", None),
                        message="String-formatted SQL detected; interpolating values into "
                        "queries leads to SQL injection.",
                        suggestion="Use parameterized queries with placeholders "
                        "(e.g. cursor.execute(sql, params)).",
                    )
                )
        elif isinstance(node, ast.JoinedStr):  # f"..."
            parts = node.values
            # f-string building SQL with an expression -> suspicious
            has_expr = any(isinstance(p, ast.FormattedValue) for p in parts)
            text_parts = [
                p.value
                for p in parts
                if isinstance(p, ast.Constant) and isinstance(p.value, str)
            ]
            joined = " ".join(text_parts)
            if has_expr and sql_kw.search(joined):
                issues.append(
                    Issue(
                        type="sql_injection",
                        severity="high",
                        line=getattr(node, "lineno", None),
                        message="f-string used to build SQL with inline expressions.",
                        suggestion="Use parameterized queries with placeholders.",
                    )
                )
    return issues


def detect_unsafe_yaml(source: str) -> list[Issue]:
    """Detect yaml.load() without explicit SafeLoader."""
    issues: list[Issue] = []
    tree = _parse_source(source)
    if tree is None:
        return issues

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            call_name = _call_name(node)
            if call_name in {"yaml.load", "yaml.unsafe_load"}:
                is_unsafe_load = call_name == "yaml.unsafe_load"
                safe = False
                for kw in node.keywords:
                    if kw.arg == "Loader":
                        value = _const_value(kw.value)
                        if value is not None and "SafeLoader" in str(value):
                            safe = True
                # positional Loader arg (legacy yaml.load(stream, Loader=...))
                positional_loader = (
                    node.args[1] if len(node.args) >= 2 else None
                )
                if positional_loader is not None:
                    val = _const_value(positional_loader)
                    if val is not None and "SafeLoader" in str(val):
                        safe = True
                if is_unsafe_load or not safe:
                    issues.append(
                        Issue(
                            type="unsafe_yaml",
                            severity="high",
                            line=getattr(node, "lineno", None),
                            message="yaml.load() without SafeLoader can execute arbitrary "
                            "object constructors.",
                            suggestion="Use yaml.safe_load() or "
                            "yaml.load(data, Loader=yaml.SafeLoader).",
                        )
                    )
    return issues


def detect_dangerous_calls(source: str) -> list[Issue]:
    """Detect eval/exec/os.system/subprocess shell=True constructs."""
    issues: list[Issue] = []
    tree = _parse_source(source)
    if tree is None:
        return issues

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            call_name = _call_name(node)
            severity = "high"

            if call_name in _DANGEROUS_CALLS:
                isc, msg = _DANGEROUS_CALLS[call_name]
                issues.append(
                    Issue(
                        type=isc,
                        severity=severity,
                        line=getattr(node, "lineno", None),
                        message=msg,
                        suggestion="Avoid eval()/exec(); prefer explicit, data-driven logic.",
                    )
                )
                continue

            if call_name == "os.system":
                issues.append(
                    Issue(
                        type="dangerous_shell",
                        severity="high",
                        line=getattr(node, "lineno", None),
                        message="os.system() runs the command through a shell.",
                        suggestion="Use subprocess.run() with a list of arguments and "
                        "shell=False.",
                    )
                )
                continue

            # subprocess.run(...) / subprocess.Popen(...) with shell=True
            if call_name in {"subprocess.run", "subprocess.Popen",
                             "subprocess.check_output", "subprocess.call",
                             "subprocess.check_call"}:
                shell_true = any(
                    kw.arg == "shell" and kw.value is not None
                    and _const_value(kw.value) is True
                    for kw in node.keywords
                )
                if shell_true:
                    issues.append(
                        Issue(
                            type="dangerous_shell",
                            severity="high",
                            line=getattr(node, "lineno", None),
                            message="subprocess call uses shell=True, enabling command "
                            "injection through shell metacharacters.",
                            suggestion="Pass arguments as a list and set shell=False.",
                        )
                    )

            if call_name in {"pickle.load", "pickle.loads", "marshal.load", "marshal.loads"}:
                issues.append(
                    Issue(
                        type="unsafe_deserialization",
                        severity="medium",
                        line=getattr(node, "lineno", None),
                        message=_DANGEROUS_ATTRS[call_name],
                        suggestion="Never deserialize untrusted pickles; verify data "
                        "provenance and use safer formats (JSON) where possible.",
                    )
                )
    return issues


def detect_hardcoded_secrets(source: str) -> list[Issue]:
    """Detect likely hardcoded secrets via regex over assignment nodes.

    The variable name is combined with the assigned literal (re-quoted) so
    patterns can match both ``KEY = "value"`` shapes and secret-shaped
    values standing alone.
    """
    issues: list[Issue] = []
    tree = _parse_source(source)
    if tree is None:
        return issues

    seen: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        value = node.value
        data: str | None = None
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            data = value.value
        elif isinstance(value, ast.JoinedStr):
            data = "".join(
                p.value
                if isinstance(p, ast.Constant) and isinstance(p.value, str)
                else ""
                for p in value.values
            )
        if data is None:
            continue

        names: list[str] = []
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]

        line_no = getattr(node, "lineno", None)
        candidates = [repr(data)] + [f"{name} = {repr(data)}" for name in names]
        for candidate in candidates:
            for isc_type, pattern, i_msg in _SECRET_PATTERNS:
                try:
                    matched = re.search(pattern, candidate)
                except re.error:
                    matched = None
                if matched:
                    issues.append(
                        Issue(
                            type=isc_type,
                            severity="high",
                            line=line_no,
                            message=i_msg,
                            suggestion="Move secrets to environment variables and "
                            "load them through the application config.",
                        )
                    )
    return issues


def _call_name(node: ast.Call) -> str:
    """Return dotted name of the called function, e.g. ``subprocess.run``."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parts: list[str] = []
        curr: ast.AST = func
        while isinstance(curr, ast.Attribute):
            parts.append(curr.attr)
            curr = curr.value
        if isinstance(curr, ast.Name):
            parts.append(curr.id)
        elif isinstance(curr, ast.Call) and isinstance(curr.func, ast.Name):
            parts.append(curr.func.id)
        return ".".join(reversed(parts))
    if isinstance(func, ast.Call):
        inner = _call_name(func)

        return inner
    return ""


def _const_value(node: ast.AST) -> Any:
    """Best-effort literal extraction from an AST node."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        pass
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts: list[str] = []
        curr: ast.AST = node
        while isinstance(curr, ast.Attribute):
            parts.append(curr.attr)
            curr = curr.value
        if isinstance(curr, ast.Name):
            parts.append(curr.id)
        return ".".join(reversed(parts))
    if isinstance(node, ast.Starred):
        return _const_value(node.value)
    return None


# Registry of custom detectors -> analyzed by analyze_source()
CUSTOM_DETECTORS: list[Callable[[str], list[Issue]]] = [
    detect_sql_injection,
    detect_unsafe_yaml,
    detect_dangerous_calls,
    detect_hardcoded_secrets,
]


def analyze_source(source: str) -> tuple[list[Issue], Metrics]:
    """Run all custom AST detectors over ``source``.

    Returns ``(issues, metrics)`` where metrics captures code-shape signals
    (SLOC, complexity estimate, imports, functions, classes, nesting depth,
    risky API count) without invoking any external tool.
    """
    issues: list[Issue] = []
    for detector in CUSTOM_DETECTORS:
        try:
            issues.extend(detector(source))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Custom detector %s failed: %s", detector.__name__, exc)

    metrics = compute_code_metrics(source, issues=issues)
    return issues, metrics


# ---------------------------------------------------------------------------
# Pure-Python complexity / structure metrics (used when radon is unavailable)
# ---------------------------------------------------------------------------
def compute_code_metrics(
    source: str, issues: list[Issue] | None = None
) -> Metrics:
    """Compute structural metrics from source without external tools.

    Cyclomatic complexity is estimated per-function with McCabe's rule
    (1 + decision points). When radon is present the service layer calls
    ``measure_radon`` instead.
    """
    issues = issues or []
    metrics = Metrics()
    tree = _parse_source(source)
    lines = source.splitlines()
    non_blank = [ln for ln in lines if ln.strip()]
    metrics.sloc = len(non_blank)
    metrics.risky_api_count = sum(
        1 for i in issues if i.severity in {"medium", "high"}
    )

    if tree is None:
        return metrics

    imports = sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    )
    metrics.num_imports = imports

    max_depth = 0

    def walk_children(node: ast.AST, depth: int) -> None:
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        for child in ast.iter_child_nodes(node):
            walk_children(child, depth + 1)

    walk_children(tree, 1)

    funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    classes: list[ast.ClassDef] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(node)
        elif isinstance(node, ast.ClassDef):
            classes.append(node)

    metrics.num_functions = len(funcs)
    metrics.num_classes = len(classes)
    metrics.nesting_depth = max(0, max_depth - 1)

    total_cc = 0
    for func in funcs:
        total_cc += _cyclomatic_complexity(func)
    metrics.cyclomatic_complexity = max(len(funcs), total_cc)

    return metrics


def _cyclomatic_complexity(func: ast.AST) -> int:
    """McCabe-style complexity for a single function AST."""

    # Count decision points.
    bases = (ast.If, ast.While, ast.For, ast.AsyncFor, ast.ExceptHandler)
    # Boolean operators add one per extra operand beyond the first.
    decisions = 1
    for node in ast.walk(func):
        if isinstance(node, bases):
            decisions += 1
        elif isinstance(node, ast.BoolOp):
            decisions += max(0, len(node.values) - 1)
        elif isinstance(node, ast.IfExp):
            decisions += 1
        elif isinstance(node, (ast.Compare,)):
            pass
    # Handle `and`/`or` in conditions handled above via BoolOp.
    for node in ast.walk(func):
        if isinstance(node, ast.If):
            decisions += sum(
                1
                for n in ast.walk(node.test)
                if isinstance(n, (ast.BoolOp, ast.Compare))
            )
    return decisions


# ---------------------------------------------------------------------------
# External tool integrations (optional)
# ---------------------------------------------------------------------------
async def run_bandit(path: Path) -> list[Issue]:
    """Run bandit on a file; return parsed issues (empty if unavailable)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "bandit",
            "-f",
            "json",
            "-q",
            str(path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(
            proc.communicate(), timeout=settings.TOOL_TIMEOUT_SECONDS
        )
    except (FileNotFoundError, asyncio.TimeoutError, OSError):
        return []
    if proc.returncode is None or proc.returncode not in (0, 1):
        return []
    try:
        import json

        data = json.loads(stdout.decode("utf-8", errors="replace"))
    except (ValueError, UnicodeDecodeError):
        return []
    issues: list[Issue] = []
    for result in data.get("results", []):
        severity = _map_bandit_severity(result.get("issue_severity", "LOW"))
        issues.append(
            Issue(
                type=result.get("test_id", "bandit"),
                severity=severity,
                line=int(result.get("line_number") or 0) or None,
                message=result.get("issue_text", "Bandit finding."),
                suggestion=_bandit_advice(result),
            )
        )
    return issues


def _map_bandit_severity(value: str) -> str:
    value = value.upper()
    if value == "HIGH":
        return "high"
    if value == "MEDIUM":
        return "medium"
    return "low"


def _bandit_advice(result: dict) -> str | None:
    lines = result.get("more_info")
    if lines:
        return lines.split("\n")[0].strip() or None
    return None


async def run_pylint(path: Path) -> list[Issue]:
    """Run pylint on a file; return parsed issues (empty if unavailable)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "pylint",
            "--output-format=text",
            "--disable=all",
            "--enable=E,F",
            str(path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(
            proc.communicate(), timeout=settings.TOOL_TIMEOUT_SECONDS
        )
    except (FileNotFoundError, asyncio.TimeoutError, OSError):
        return []

    text = stdout.decode("utf-8", errors="replace")
    issues: list[Issue] = []
    import re as _re

    # examples/foo.py:12:22: E0102: func already defined line 5 (function-redefined)
    pattern = _re.compile(r"^(.*?):(\d+):\d+:\s+([EWF]\d+):\s+(.*)")
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        code = match.group(3)
        message = match.group(4)
        severity = "high" if code.startswith("F") else "medium"
        issues.append(
            Issue(
                type=f"pylint_{code}",
                severity=severity,
                line=int(match.group(2)),
                message=message.strip(),
                suggestion="Fix the reported static error to reduce bug risk.",
            )
        )
    return issues


async def measure_radon(path: Path) -> Metrics | None:
    """Compute cyclomatic complexity (CC) via radon; None if unavailable."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "radon",
            "cc",
            "-s",
            str(path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(
            proc.communicate(), timeout=settings.TOOL_TIMEOUT_SECONDS
        )
    except (FileNotFoundError, asyncio.TimeoutError, OSError):
        return None
    if proc.returncode not in (0,):
        return None
    text = stdout.decode("utf-8", errors="replace")

    # radon cc output lines: "    M 12:4 func_name - C"
    import re as _re

    metrics = Metrics()
    max_cc = 0
    count = 0
    for line in text.splitlines():
        match = _re.match(r"\s+([ABCDEF])\s+(\d+):\d+\s+", line)
        if match:
            count += 1
            complexity = int(match.group(2))
            max_cc = max(max_cc, complexity)
    if count:
        metrics.cyclomatic_complexity = max(count, max_cc) if count > 1 else max_cc
    return metrics


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------
async def run_static_analysis(
    content: str, path: str = "unknown.py"
) -> tuple[list[Issue], Metrics]:
    """Run every analysis layer over ``content``.

    Args:
        content: Full source code of the (new) file.
        path: Display path used for error messages only.

    Returns:
        ``(issues, metrics)`` with all findings normalized to :class:`Issue`.
        External tools are best-effort; custom detectors always run.
    """
    issues, metrics = analyze_source(content)

    # Offload heavier custom grammar checks that are slow (regex on whole source).
    pure_py_metrics = compute_code_metrics(content, issues=issues)

    # External tools only make sense on real Python files.
    if not content.strip():
        return issues, metrics

    with tempfile.TemporaryDirectory(prefix="icr_analysis_") as tmpdir:
        target = Path(tmpdir) / os.path.basename(path or "code.py")
        target.write_text(content, encoding="utf-8")

        bandit_issues, pylint_issues, radon_metrics = await asyncio.gather(
            run_bandit(target),
            run_pylint(target),
            measure_radon(target),
        )

    issues.extend(bandit_issues)
    issues.extend(pylint_issues)

    # Merge radon complexity when available; else fall back to our estimation.
    if radon_metrics and radon_metrics.cyclomatic_complexity is not None:
        metrics.cyclomatic_complexity = radon_metrics.cyclomatic_complexity
    if metrics.cyclomatic_complexity is None:
        metrics.cyclomatic_complexity = pure_py_metrics.cyclomatic_complexity
    metrics.sloc = metrics.sloc or pure_py_metrics.sloc
    metrics.num_functions = metrics.num_functions or pure_py_metrics.num_functions
    metrics.num_classes = metrics.num_classes or pure_py_metrics.num_classes
    metrics.num_imports = metrics.num_imports or pure_py_metrics.num_imports
    metrics.nesting_depth = max(metrics.nesting_depth, pure_py_metrics.nesting_depth)

    return issues, metrics