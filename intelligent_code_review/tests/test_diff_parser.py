"""Tests for the unified diff parser."""

from app.diff_parser import FileChange, parse_diff

SAMPLE_DIFF = """diff --git a/app/auth.py b/app/auth.py
index 1111111..2222222 100644
--- a/app/auth.py
+++ b/app/auth.py
@@ -10,7 +10,9 @@ def login(request):
 def login(request):
     username = request.get("username")
     password = request.get("password")
-    query = f"SELECT * FROM users WHERE user='{username}'"
+    query = f"SELECT * FROM users WHERE user='{username}'"
+    conn = get_connection()
+    rows = conn.execute(query)
+    return rows.fetchall()
@@ -40,3 +42,4 @@ def logout(request):
 def logout(request):
     session.clear()
+    logger.info("logout complete")
"""

NEW_FILE_DIFF = """diff --git a/new/thing.py b/new/thing.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/new/thing.py
@@ -0,0 +1,4 @@
+import os
+
+def main():
+    return os.getpid()
"""


def test_parse_basic_diff() -> None:
    files = parse_diff(SAMPLE_DIFF)
    assert len(files) == 1

    fc = files[0]
    assert fc.path == "app/auth.py"
    assert fc.old_path == "app/auth.py"
    assert fc.new_path == "app/auth.py"
    assert not fc.is_new_file
    assert fc.hunk_count == 2
    assert fc.lines_added == 5
    assert fc.lines_deleted == 1


def test_new_file_detection() -> None:
    files = parse_diff(NEW_FILE_DIFF)
    assert len(files) == 1
    fc = files[0]
    assert fc.is_new_file
    assert fc.path == "new/thing.py"
    assert fc.lines_added == 4
    assert fc.lines_deleted == 0
    # Reconstructed new content should contain the added lines w/o '+' marker.
    content = fc.new_content()
    assert "def main():" in content
    assert "+ " not in content


def test_empty_diff_returns_empty_list() -> None:
    assert parse_diff("") == []


def test_non_code_diff_skipped() -> None:
    files = parse_diff("Binary files /a/x.png and /b/x.png differ\n")
    assert files == []


def test_hunk_positions() -> None:
    files = parse_diff(SAMPLE_DIFF)
    fc = files[0]
    assert fc.hunks[0].old_start == 10
    assert fc.hunks[0].new_start == 10
    assert fc.hunks[1].new_start == 42


def test_is_python_file() -> None:
    from app.diff_parser import is_python_file

    assert is_python_file("app/auth.py")
    assert is_python_file("src/module.pyi")
    assert not is_python_file("app/styles.css")


def test_reconstruct_context_indentation() -> None:
    """Context lines must strip their leading diff marker so code parses."""
    diff = """diff --git a/app/x.py b/app/x.py
--- a/app/x.py
+++ b/app/x.py
@@ -1,5 +1,6 @@
 def existing():
-    old = 1
+    old = 2
+    new = 3
     return old
"""
    fc = parse_diff(diff)[0]
    new = fc.new_content()
    assert new.splitlines()[0] == "def existing():"
    assert new.splitlines()[1] == "    old = 2"
    assert new.splitlines()[2] == "    new = 3"
    assert new.splitlines()[3] == "    return old"
    # Surrounding blank lines avoid false positives from dedent.
    assert " def existing" not in new

    old = fc.old_content()
    assert old.splitlines()[1] == "    old = 1"