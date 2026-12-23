# Conductor Studio

[![Quality](https://github.com/laceyp99/conductor-studio/actions/workflows/quality.yml/badge.svg?branch=main)](https://github.com/laceyp99/conductor-studio/actions/workflows/quality.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2EA44F)](LICENSE)

Compare **2 to 8 MIDI loops** from one prompt in a local Gradio app.
Inspect the notes, audition optional MP3 previews, and download your favorites.
Each session uses one [Conductor Core](https://github.com/laceyp99/conductor-core)
batch request.

![Studio comparing four example piano loops with audio previews and MIDI downloads](docs/assets/studio.png)

## Quick start

With Python 3.11+, Git and [uv](https://docs.astral.sh/uv/) 0.12.6+ installed,
run these commands from the repository root.

```powershell
uv sync --locked
uv run --locked conductor-studio
```

Open [localhost:7860](http://127.0.0.1:7860), configure a provider in **Settings**,
then choose **Generate Variations** in **Generate**. MIDI works without audio tools.

**Keep Studio private.** It has no authentication. Anyone who can reach the app
can read saved sessions, including prompts and model responses.

## Documentation

- [Getting started](docs/getting-started.md)
- [Generating and comparing loops](docs/usage.md)
- [Audio, storage and recovery](docs/audio-and-data.md)
- [Development and troubleshooting](docs/development.md)
- [Changelog](CHANGELOG.md)

Run `uv run --locked --group docs mkdocs serve` to preview the
[documentation](docs/index.md) at [localhost:8003](http://127.0.0.1:8003).

Studio pins [Conductor Core v0.25.0](https://github.com/laceyp99/conductor-core/commit/60d560abc57510bb299a1618e3f72331f0262f09)
in [pyproject.toml](pyproject.toml). Studio is [MIT licensed](LICENSE).
