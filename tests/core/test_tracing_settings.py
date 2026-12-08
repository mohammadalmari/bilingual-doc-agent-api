"""
Unit tests for the tracing switch: what it refuses, and what tracing off
leaves out. No app, no database.

What tracing off leaves out is checked in a fresh interpreter: in this one,
other tests load Langfuse.
"""

import json
import os
import subprocess
import sys
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from app.core.settings import Settings
from app.core.settings.environment import ROOT_DIR
from app.core.tracing import Tracer, build_tracer, step


def test_tracing_is_off_unless_turned_on() -> None:
    settings = Settings(_env_file=None, debug=True)

    assert settings.tracing is False
    assert type(build_tracer(settings)) is Tracer


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param({}, id="neither"),
        pytest.param({"LANGFUSE_PUBLIC_KEY": "pk-lf-1"}, id="no secret key"),
        pytest.param({"LANGFUSE_SECRET_KEY": "sk-lf-1"}, id="no public key"),
    ],
)
def test_tracing_on_without_the_projects_keys_is_refused(keys: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"):
        Settings(_env_file=None, debug=True, tracing=True, **keys)


def test_tracing_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTAPI_TRACING", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-1")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-1")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://langfuse-web:3000/")

    settings = Settings(_env_file=None, debug=True)

    assert settings.tracing is True
    assert settings.langfuse_public_key == "pk-lf-1"
    assert settings.langfuse_secret_key == SecretStr("sk-lf-1")
    assert settings.langfuse_base_url == "http://langfuse-web:3000"


def test_langfuse_is_this_machine_unless_set() -> None:
    # Never Langfuse's cloud: a trace holds the question and its passages.
    assert Settings(_env_file=None, debug=True).langfuse_base_url == "http://localhost:3000"


def test_a_langfuse_address_without_its_scheme_is_refused() -> None:
    with pytest.raises(ValidationError, match="must include the scheme"):
        Settings(_env_file=None, debug=True, LANGFUSE_BASE_URL="langfuse-web:3000")


def test_a_step_outside_a_traced_question_records_nothing() -> None:
    with step("retrieval", "retriever") as recorded:
        assert recorded is None


def _loaded_in_a_fresh_interpreter(code: str) -> list[str]:
    """The Langfuse modules loaded once `code` has run, in a new Python."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("FASTAPI_", "LANGFUSE_"))
    }
    result = subprocess.run(  # noqa: S603 - this interpreter, code written here
        [
            sys.executable,
            "-c",
            code
            + "\nimport json, sys; print(json.dumps([m for m in sys.modules if 'langfuse' in m]))",
        ],
        cwd=ROOT_DIR,
        env={**environment, "FASTAPI_DEBUG": "true"},
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = json.loads(result.stdout.strip().splitlines()[-1])
    assert isinstance(loaded, list)
    return [str(name) for name in loaded]


def test_with_tracing_off_the_app_loads_nothing_of_langfuse() -> None:
    loaded = _loaded_in_a_fresh_interpreter(
        "from app.core.settings import Settings\n"
        "from app.core.tracing import build_tracer\n"
        "from app.main import create_app\n"
        "settings = Settings(_env_file=None, debug=True)\n"
        "create_app(settings)\n"
        "build_tracer(settings)\n"
    )

    assert loaded == []


def test_the_eval_harness_loads_nothing_of_langfuse() -> None:
    loaded = _loaded_in_a_fresh_interpreter("import app.evals.__main__\nimport app.evals.harness\n")

    assert loaded == []
