"""scripts/publish_check.py: what a workflow that downloads with the repository's Copernicus secrets runs before publishing
files. It must refuse a credential in any file, in any of the forms it declares, allow publication only after looking, and never
allow it when there is nothing to look for."""
import importlib.util
import json
from pathlib import Path
from urllib.parse import quote, quote_plus

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "publish_check.py"
spec = importlib.util.spec_from_file_location("publish_check", SCRIPT)
pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)

USER, PASSWORD = "someone@example.org", 'p"ss w&rd\\x'


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", USER)
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", PASSWORD)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "gh_output"))
    return tmp_path


def _output(tmp_path):
    f = tmp_path / "gh_output"
    return f.read_text() if f.exists() else ""


def _folder(tmp_path, name="out", content=b"nothing here", file="a/b/data.bin"):
    f = tmp_path / name / file
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(content)
    return str(tmp_path / name)


def test_clean_folders_are_allowed(env):
    assert pc.main([_folder(env), _folder(env, "second")]) == 0
    assert _output(env) == "publish=true\n"


@pytest.mark.parametrize("content", [
    PASSWORD.encode(), USER.encode(), b"\x00\xff" + PASSWORD.encode() + b"\xfe", json.dumps(PASSWORD).encode(), repr(PASSWORD).encode(),
    quote(PASSWORD, safe="").encode(), quote_plus(PASSWORD).encode(), quote(USER, safe="").encode(),
], ids=["password", "username", "binary", "json", "repr", "url", "url-plus", "url-username"])
def test_a_credential_in_any_file_of_any_folder_is_refused(env, content, capsys):
    first, second = _folder(env), _folder(env, "second", b"before " + content + b" after", ".hidden/x.unknown")
    assert pc.main([first, second]) == 2
    assert _output(env) == ""
    err = capsys.readouterr().err
    assert "credentials found in" in err and USER not in err and PASSWORD not in err


def test_a_credential_in_a_file_name_is_refused_without_printing_the_name(env, capsys):
    assert pc.main([_folder(env, file=f"{USER}-cache.json")]) == 2
    seen = capsys.readouterr()
    assert _output(env) == "" and USER not in seen.out + seen.err


@pytest.mark.parametrize("missing", ["COPERNICUSMARINE_SERVICE_USERNAME", "COPERNICUSMARINE_SERVICE_PASSWORD"])
def test_without_the_credentials_to_look_for_nothing_is_allowed(env, monkeypatch, missing):
    monkeypatch.delenv(missing)
    assert pc.main([_folder(env)]) == 2 and _output(env) == ""


def test_a_folder_that_does_not_exist_allows_nothing_and_is_not_an_error(env):
    assert pc.main([str(env / "never-written")]) == 0 and _output(env) == ""


def test_without_a_folder_it_is_a_usage_error(env):
    assert pc.main([]) == 2 and _output(env) == ""


def test_it_needs_only_the_standard_library():
    import ast
    names = {a.name.split(".")[0] for n in ast.walk(ast.parse(SCRIPT.read_text())) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(ast.parse(SCRIPT.read_text())) if isinstance(n, ast.ImportFrom)}
    assert names <= {"json", "os", "re", "sys", "pathlib", "urllib"}, names


# --- after the independent review ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("secrets", [[], [None, None], [USER, None], [None, PASSWORD], [USER, ""], ["", PASSWORD], [PASSWORD], [USER, "  "]],
                         ids=["empty", "none", "no-password", "no-user", "empty-password", "empty-user", "one-only", "blank-password"])
def test_nothing_is_allowed_without_both_credentials_to_look_for(env, secrets):
    assert pc.allow_publication([_folder(env)], secrets) is False and _output(env) == ""


SLASHED = "pa/ss word\u00e9\"x"


@pytest.mark.parametrize("secret,content", [
    (SLASHED, quote(SLASHED)),                                              # the default of quote keeps the slash
    (SLASHED, quote(SLASHED, safe="").replace("%2F", "%2f").replace("%C3%A9", "%c3%a9")),
    (SLASHED, json.dumps(SLASHED, ensure_ascii=False)),
    (SLASHED, json.dumps(SLASHED)),                                          # the non-ASCII letter escaped
    ("a-password-with-newline\n", "x a-password-with-newline y"),          # a secret stored with a trailing newline
], ids=["quote-default", "lower-hex", "json-unicode", "json-escaped", "stripped"])
def test_the_other_forms_of_a_credential_are_refused_too(env, secret, content):
    assert pc.allow_publication([_folder(env, content=content.encode())], [USER, secret]) is False and _output(env) == ""


@pytest.mark.parametrize("target", ["directory", "file", "missing"])
def test_a_link_in_a_folder_is_refused(env, target):
    outside = env / "outside"; outside.mkdir()
    (outside / "x.txt").write_text(PASSWORD)
    out = _folder(env)
    (Path(out) / "link").symlink_to({"directory": outside, "file": outside / "x.txt", "missing": env / "nothing"}[target])
    assert pc.main([out]) == 2 and _output(env) == ""


def test_a_folder_that_is_itself_a_link_is_refused(env):
    real = _folder(env, "real")
    (env / "linked").symlink_to(real)
    assert pc.main([str(env / "linked")]) == 2 and _output(env) == ""


@pytest.mark.parametrize("with_a_folder", [True, False])
def test_an_argument_that_is_not_a_folder_is_refused_not_skipped(env, with_a_folder):
    loose = env / "loose.txt"; loose.write_text(PASSWORD)
    assert pc.main([str(loose)] + ([_folder(env)] if with_a_folder else [])) == 2 and _output(env) == ""
