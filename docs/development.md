# Development and troubleshooting

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Ollama discovery fails | Check the running service and host address, then select **Refresh models**. Listing and inspection use a two-second timeout by default. |
| Ollama returns an empty list | Check that a model with completion support is installed on that host. |
| Model inspection fails | Refresh after restoring the connection. Generation requires a successful inspection. |
| Context runs out | Reduce thinking or choose a larger context if the model and memory allow it. If the model fails to load, try a smaller preset. |
| MIDI works but playback fails | Check FluidSynth, FFmpeg and the SoundFont setup, then [retry audio](audio-and-data.md#mp3-previews). |

For a package-relative traceback alongside each failure, run
`uv run --locked conductor-studio --debug`. Studio redacts local paths in
error text. Keep provider messages and credentials out of logs.

## Local checks

Run from the repository root. The tests run offline.

```powershell
uv sync --locked --all-groups
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest -q
uv run --locked --group docs mkdocs build
uv build
```

Preview changes with `uv run --locked --group docs mkdocs serve`.
MkDocs reads `docs/` and builds the site in `site/`. Strict mode treats
warnings as errors.

## Core integration

Route provider calls through `core_adapter.py`. Keep error wording and buttons
in `errors.py`. Keep the Core Git revision in `pyproject.toml` pinned and update
the README and lockfile with it.

Build controls from Core metadata. If a model supports effort levels and
`thinking_off: "disabled"` but lacks a native `none` level, Studio adds
**none** and sends `use_thinking=False`. A native `none` remains an effort.

## Manual checks

Use disposable sessions. Live provider checks are opt-in and may cost money.

- Compare models with effort levels, a thinking toggle and no reasoning control.
- Generate a batch. Check shared progress, simultaneous downloads and one cost total.
- Interrupt generation and restart. Check that no request repeats.
- Retry a failed preview. Check for a new audio URL and no provider activity.
- Reopen a favorite in History. Delete its finished session and check that
  the favorite disappears and the old media URL stops working.
