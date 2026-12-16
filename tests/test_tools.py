"""Unit tests for the tool implementations in agent.py.

Focus: path sandboxing (resolve_path) and each tool's behavior, all run inside
an isolated temp workspace (see the ``workspace`` fixture).
"""
from __future__ import annotations

import pytest

import agent
from agent import (
    resolve_path,
    tool_list_dir,
    tool_read_file,
    tool_run_command,
    tool_search_files,
    tool_write_file,
    truncate,
)


# ---------------------------------------------------------------- sandboxing

def test_resolve_path_allows_inside_workspace(workspace):
    p = resolve_path("hello.txt")
    assert p == workspace / "hello.txt"


def test_resolve_path_rejects_parent_escape(workspace):
    with pytest.raises(ValueError):
        resolve_path("../secret.txt")


def test_resolve_path_rejects_absolute_outside(workspace):
    with pytest.raises(ValueError):
        resolve_path("/etc/passwd")


def test_resolve_path_rejects_deep_escape(workspace):
    with pytest.raises(ValueError):
        resolve_path("a/../../../etc/passwd")


# ---------------------------------------------------------------- truncate

def test_truncate_short_unchanged():
    assert truncate("short") == "short"


def test_truncate_long_adds_marker(monkeypatch):
    monkeypatch.setattr(agent, "MAX_TOOL_OUTPUT", 10)
    out = truncate("x" * 50)
    assert out.startswith("x" * 10)
    assert "truncated" in out
    assert "50 chars total" in out


# ---------------------------------------------------------------- read_file

def test_read_file_line_numbers(workspace):
    (workspace / "foo.txt").write_text("alpha\nbeta\ngamma\n")
    out = tool_read_file({"path": "foo.txt"})
    assert "1: alpha" in out
    assert "2: beta" in out
    assert "3: gamma" in out


def test_read_file_missing_raises(workspace):
    with pytest.raises(Exception):
        tool_read_file({"path": "nope.txt"})


# ---------------------------------------------------------------- write_file

def test_write_file_creates(workspace):
    out = tool_write_file({"path": "sub/new.txt", "content": "hi"})
    assert (workspace / "sub" / "new.txt").read_text() == "hi"
    assert "Created" in out


def test_write_file_overwrites(workspace):
    (workspace / "foo.txt").write_text("old")
    out = tool_write_file({"path": "foo.txt", "content": "new"})
    assert (workspace / "foo.txt").read_text() == "new"
    assert "Overwrote" in out


# ---------------------------------------------------------------- list_dir

def test_list_dir(workspace):
    (workspace / "a.txt").write_text("x")
    (workspace / "b").mkdir()
    out = tool_list_dir({"path": "."})
    assert "a.txt" in out
    assert "b" in out


# ---------------------------------------------------------------- search_files

def test_search_files_finds_pattern(workspace):
    (workspace / "code.py").write_text("import os\nprint('hello')\n")
    out = tool_search_files({"pattern": "hello"})
    assert "code.py:2" in out
    assert "print('hello')" in out


def test_search_files_no_match(workspace):
    (workspace / "code.py").write_text("nothing here\n")
    assert tool_search_files({"pattern": "zzz_no_match"}) == "No matches."


# ---------------------------------------------------------------- run_command

def test_run_command_approved(workspace):
    out = tool_run_command({"command": "echo hello"}, lambda cmd: True)
    assert "hello" in out
    assert "exit code: 0" in out


def test_run_command_denied(workspace):
    out = tool_run_command({"command": "echo hello"}, lambda cmd: False)
    assert "did not approve" in out
    assert "hello" not in out.split("did not approve")[0]