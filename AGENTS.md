# AGENTS.md

FastAPI service for a bilingual (Arabic/English) document agent that answers
questions with citations to the exact document and page. Setup, configuration
and running are in [README.md](README.md); every environment variable is in
[.env.example](.env.example).

## Constraints

- Arabic and English are equal: answers come back in the language of the
  question, and text handling must not assume left-to-right or ASCII.

## Commands

Use `uv` for everything; never `pip`. Add dependencies with `uv add` (or
`uv add --dev`), not by editing `pyproject.toml`, so `uv.lock` stays in step.

Before finishing a change, all of these must pass (CI and pre-commit run the
same ones):

```bash
uv run ruff format .
uv run ruff check .
uv run ty check
```

Fix the cause of a failure rather than suppressing it. When a suppression is
truly needed, name the rule: `# ty: ignore[rule-name]`, `# noqa: RULE`.

## Code

- **App factory.** Build everything inside `create_app()` in
  [app/main.py](app/main.py), not at import time: tests call it with their own
  settings.
- **Settings.** One `Settings` class, assembled from the modules in
  [app/core/settings/](app/core/settings/). Those modules import only from
  `environment`, never from each other. Read settings through `get_settings()`
  or a `SettingsDep` parameter; tests swap them with
  `app.dependency_overrides[get_settings]`.
- **Production is the default.** `FASTAPI_DEBUG` is the only dev/prod switch;
  don't add another. Don't loosen the security middleware, request size limit,
  allowed hosts or CORS allow-list for convenience.
- **Types.** ty is strict (see [ty.toml](ty.toml)): no bare `list`/`dict`,
  `@override` on overridden methods, no `Any` leaking through.
- **Comments** say why, not what. Keep them short.

## Skills

Read [.agents/skills/fastapi](.agents/skills/fastapi) before writing FastAPI
code.
