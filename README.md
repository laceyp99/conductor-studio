# Conductor Studio

Conductor Studio is a local-first Gradio application for comparing two to eight musical
loop variations. One Generate click creates a new Studio session and makes one
Conductor Core batch request for the selected number of variations. The prompt, musical
settings, provider, model, and generation controls are immutable for that
session; generate again to start a separate request.

Studio is a personal, single-process tool. It has no accounts, authentication,
billing, public sharing, or hosted multi-user mode.

## Prerequisites

- Windows, macOS, or Linux with Python 3.11 or newer.
- [uv](https://docs.astral.sh/uv/) 0.12.6 or newer.
- FluidSynth and FFmpeg on `PATH` for optional MP3 previews. MIDI generation
  and downloads do not require the audio toolchain.
- Credentials for the providers you use. Ollama also needs a reachable service.

## Install and run

```powershell
uv sync --all-groups
uv run conductor-studio
```

The server binds to `127.0.0.1` and Gradio sharing is disabled. Network binding
is an explicit, unauthenticated opt-in:

```powershell
uv run conductor-studio --host 0.0.0.0 --port 7860 --allow-network
```

Failures log one line by default. Add `--debug` to also log a traceback for
each failure, with frames shown relative to their package (for example
`conductor_core/midi.py:88 in build_loop`) and paths in error text redacted:

```powershell
uv run conductor-studio --debug
```

Studio installs Conductor Core v0.16.2 from the immutable commit below, never
from a sibling checkout or mutable branch:

```text
https://github.com/laceyp99/conductor-core.git
45f5161ce4317bc63cbda65fa92c0176980b102a
```

## Credentials and controls

| Provider | Environment variable |
|---|---|
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| Ollama host | `OLLAMA_API_HOST_ADDRESS` |

Settings can hold temporary overrides in process memory. Overrides take
precedence over the environment and disappear at restart; credentials are never
persisted.

Provider and model controls come from Core metadata, never from provider or
model names. Each model gets at most one way to choose reasoning:

- **Reasoning effort** for every model with effort levels. When reasoning can
  be turned off (`thinking_off: "disabled"`), the lowest level is `none`:
  either Core's own `none` effort (OpenAI GPT-5.1 and later), or one Studio
  adds that sends Core's thinking-off setting (Claude Opus 4.6 through Opus 5,
  Sonnet 4.6 and 5, and Ollama models that accept `think=false`). Models whose
  reasoning cannot be turned off (`thinking_off: "lowest_effort"`) get no
  `none` level.
- **Extended thinking** toggle for models without effort levels that can turn
  reasoning off, such as the Claude 4.5 models and Gemini 2.5 Flash.
- No reasoning control when reasoning cannot be turned off and there are no
  levels (for example Gemini 2.5 Pro). Studio requests thinking, and Core uses
  the model's full thinking budget.
- **Temperature** appears only when `temperature_supported` is not `false`. While
  thinking, a model's `thinking_fixed_temperature` (for example `1.0` for
  Claude Opus 4.6, Sonnet 4.6, and the Claude 4.5 models) locks the slider and
  becomes the effective temperature. Other models keep the requested value,
  which is restored when thinking is turned off or `none` is chosen.

Studio opens on Google's newest model (the first one Core lists) with the
description "a rhythmic sad pop piano". The default requested temperature is `0.7`
within Studio's `0.0`–`1.0` slider range for all models, avoiding values that
some providers reject. The pinned Core contract has no seed field, so
Studio neither offers nor emulates one.

### Ollama model discovery

Ollama models are discovered when the page loads and again on **Refresh Ollama
models**. Core checks each installed model and filters out those that report
no completion support. Studio caches controls for the selected model until the next
refresh, including when switching hosts. Their controls follow the same rules,
based on the per-model capabilities Core reads from Ollama. Selected-model
inspection and name listing use a two-second request timeout by default. Listing
failures are reported separately from a successful listing with no installed
models. A selected model whose inspection fails cannot generate until a refresh
and successful inspection.
Ollama reports no fixed thinking
temperature, so the slider stays adjustable while thinking. For Ollama only,
a collapsed **Advanced Settings** section holds **Ollama Context Size**:
**Ollama default** (the default, which sends no `num_ctx`, so the server's
`OLLAMA_CONTEXT_LENGTH` or Modelfile applies) or 1,024, 4,096, 16,384, 65,536,
or 262,144 tokens. The choice is saved with the session, sent as Core's
`ollama_num_ctx`, and shown with the shared session settings above the cards. Larger
windows use more memory and can stop a model from loading. Core does not report
a model's maximum context, so Studio does not hide larger presets. If a batch
fails because the model ran out of context, lower or turn off thinking, choose
a model with a larger context, or pick a larger preset. Studio never retries
automatically.

## Batch workflow and accounting

1. Under **Loop Parameters**, choose a key and scale, enter a description,
   and set **Variations** from 2 to 8 (default 4). Under **Generation Parameters**,
   choose a provider, model, and the controls offered for that model. Then
   select **Generate Variations**.
2. Submit once. Studio first persists the complete queued manifest, then sends
   one request for the selected number of variations.
3. All cards share provider progress. Ordered MIDI processing may be shown,
   but no result reference or download is published until all requested items pass
   validation and are saved atomically.
4. Cost and available input, output, and total token counts are recorded once
   for the batch and displayed beneath its cards.
5. A provider, validation, or persistence error during generation fails the
   entire batch with one sanitized error. Start a new session to try generation
   again; Studio never repeats the provider request within an existing session.
6. Reopen completed batches from History without provider activity. Favorite
   individual variations from their cards once saved MIDI is available.
   Favorites presents one loop with a scrollable list on the right, ordered
   by newest generated session. Opening Favorites selects the top loop;
   starring and unstarring update the collection immediately. Use **Open
   source session** to see its original variations in History.
   Changing loops stops playback; audio never starts automatically. Missing
   files remain listed with a warning, and can still be unfavorited. After
   restoring a file, **Refresh media** rechecks the selected loop. **Retry
   audio** re-renders a failed or missing preview from saved MIDI, for example
   after installing FluidSynth or FFmpeg or after the MP3 was deleted; it never
   makes an LLM request.

Piano rolls in results and Favorites support zoom, pan, and note hover showing
pitch, MIDI number, velocity, bar/beat position, and duration. Pitch-axis labels
mark C notes only. The interactive view uses saved loop JSON; older sessions
without readable loop data display their saved PNG instead. Use Plotly's camera
button to download an image of the current view. Use Plotly zoom to inspect notes; the image component's
previous fullscreen button is no longer offered. Before a variant has a loop, its
piano roll shows an empty four-bar grid.

After successful MIDI publication, Studio derives loop JSON and piano-roll
images and may render one MP3 preview per variation. Those jobs are optional: a roll
or audio failure never invalidates MIDI. Audio-only retry uses the existing
contained MIDI and never makes an LLM request.

## Data, recovery, and deletion

The filesystem under `~/.conductor/studio/` is authoritative:

```text
~/.conductor/studio/
  sessions/
    YYYYMMDD-HHMMSS_shortuuid/
      session.json
      session.previous.json
      core/
        generations/          # Core child records, MIDI, and audio
          gen_<id>/
            loop.mid
            loop-<timestamp>.mp3
          variations/
      variants/01/ ... variants/08/  (up to the selected count)
        loop.json
        piano-roll.png
```

`CONDUCTOR_HOME` moves the suite root. Every manifest mutation is validated,
serialized, and atomically replaced; the preceding valid manifest is retained
as `session.previous.json`.

Four-variation sessions keep the original file format. Older versions of
Studio cannot open sessions with other counts. Back up the Studio folder
before downgrading.

Core keeps the provider conversation for each batch in
`core/generations/variations/batch_<id>.json`: the system prompt, your prompt,
the model's reasoning when the provider returns it, and its output. These
messages never contain credentials. Core records name their files relative to
the generation folder, so they hold no absolute local paths. Core also saves
each MP3 preview in the variation's generation folder.

At startup, a nonterminal batch is marked interrupted with a sanitized failure,
including any in-progress automatic audio. Studio does not inspect Core history,
reconstruct results, or automatically retry. A rare crash after Core completes
but before Studio publishes the batch can therefore leave unreferenced Core
records under that session; a later new session may incur another provider
charge.

**Delete session permanently** removes the complete session directory, including
all variants, favorites, manifests, backups, and Core records. It cannot
be undone. Deletion is refused while that session is generating or rendering
audio. A filesystem error can leave a partial directory; Studio reports the
failure.

## Security boundary

Gradio serves `sessions/` directly without cache copies. Anyone who can reach
Studio can fetch files in that directory, including prompts, model settings,
session manifests, Core metadata, and loop JSON. Credentials remain in process
memory and are never saved there. This is an intentional tradeoff for a private,
single-user app. Do not expose unauthenticated network mode to the public internet.

Core saves each audio render under a new filename and removes the previous
file after the new one is recorded. On Windows, a file another process still
holds open is removed on the next render instead. Deleting a session removes
its files, so
subsequent requests to its URLs are denied. File serving is limited to
`sessions/`; Gradio cache URLs are blocked.
Files already downloaded or loaded into a browser cannot be recalled.

## Developer checks

```powershell
uv sync --all-groups
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest -q
uv build
```

Tests are offline and deterministic. Keep Core behind
`conductor_studio.core_adapter`; Studio must not import provider SDKs directly.
Leave `plan.md`, `decisions.md`, and review/scratch notes uncommitted.

## Manual verification

- Launch on localhost and verify all three capability-driven control modes.
- Generate once and confirm shared request progress, ordered MIDI processing,
  atomic batch publication, and batch accounting.
- Force a batch failure and verify all cards fail together with one sanitized
  error; Generate should create a new session.
- Remove FluidSynth or FFmpeg and verify MIDI remains usable, then retry audio
  without provider activity.
- Terminate during generation, restart, and verify interruption without Core
  reconstruction or retry.
- Reopen History/Favorites, delete a terminal session, and confirm its directory
  is gone, its displayed cards clear, and copied media URLs are denied.
- Retry audio and confirm it has a new URL and plays the new render; the old
  audio URL should usually stop working (on Windows, an open file is removed on
  the next render).

Live OpenAI, Anthropic, Gemini, and Ollama checks are opt-in because they require
credentials and can incur cost. When not explicitly run, their status is
unverified rather than passed or failed.

## MVP limitations

Studio intentionally omits variable batch sizes, provider-generation retry,
automatic recovery, cancellation, in-app MIDI editing, user SoundFont
management, search/tags/import/export, Trash/restore, accounts,
authentication, public sessions, billing, and hosted multi-user isolation.
