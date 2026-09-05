"""Tests for static-analysis rules (custom AST detectors)."""

from app.static_analysis import (
    analyze_source,
    detect_dangerous_calls,
    detect_hardcoded_secrets,
    detect_sql_injection,
    detect_unsafe_yaml,
)


def test_sql_injection_fstring() -> None:
    source = '''
def login(username):
    query = f"SELECT * FROM users WHERE name='{username}'"
    return db.execute(query)
'''
    issues = detect_sql_injection(source)
    assert len(issues) == 1
    issue = issues[0]
    assert issue.type == "sql_injection"
    assert issue.severity == "high"
    assert issue.line is not None


def test_sql_injection_percent_format() -> None:
    source = 'query = "SELECT * FROM user WHERE id = %s" % user_id\n'
    issues = detect_sql_injection(source)
    assert any(i.type == "sql_injection" for i in issues)


def test_safe_query_not_flagged() -> None:
    source = '''
def get_user(user_id):
    return db.execute("SELECT * FROM users WHERE id=?", (user_id,))
'''
    assert detect_sql_injection(source) == []


def test_unsafe_yaml_load() -> None:
    source = '''
import yaml
data = yaml.load(stream)
'''
    issues = detect_unsafe_yaml(source)
    assert len(issues) == 1
    assert issues[0].type == "unsafe_yaml"
    assert issues[0].severity == "high"


def test_unsafe_yaml_with_loader_ok() -> None:
    source = '''
import yaml
data = yaml.load(stream, Loader=yaml.SafeLoader)
'''
    assert detect_unsafe_yaml(source) == []


def test_hardcoded_secret() -> None:
    source = (
        'API_KEY = "sk-proj-1234567890abcdef=ABCDEFGH"'
        "\npassword = 'S3cretP@ssw0rd!'"
    )
    issues = detect_hardcoded_secrets(source)
    assert len(issues) >= 1
    assert all(i.type == "hardcoded_secret" for i in issues)
    assert all(i.severity == "high" for i in issues)


def test_dangerous_eval_exec() -> None:
    source = "result = eval(user_input)\nexec(code)\n"
    issues = detect_dangerous_calls(source)
    types = {i.type for i in issues}
    assert "dangerous_eval" in types


def test_os_system() -> None:
    source = "import os\nos.system('rm -rf /')\n"
    issues = detect_dangerous_calls(source)
    assert any(i.type == "dangerous_shell" for i in issues)


def test_subprocess_shell_true() -> None:
    source = "import subprocess\nsubprocess.run(cmd, shell=True)\n"
    issues = detect_dangerous_calls(source)
    assert any(i.type == "dangerous_shell" for i in issues)


def test_pickle_unsafe_deserialization() -> None:
    source = "import pickle\nobj = pickle.loads(untrusted)\n"
    issues = detect_dangerous_calls(source)
    assert any(i.type == "unsafe_deserialization" for i in issues)
    assert any(i.severity == "medium" for i in issues)


def test_analyze_source_returns_metrics() -> None:
    source = '''
import os
import sys

class Foo:
    def bar(self, x):
        if x:
            return os.popen(command)
        return None
'''
    issues, metrics = analyze_source(source)
    assert metrics.sloc is not None and metrics.sloc > 0
    assert metrics.num_functions >= 1
    assert metrics.num_classes == 1
    assert metrics.num_imports == 2
    assert isinstance(metrics.cyclomatic_complexity, int)