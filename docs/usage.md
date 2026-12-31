# Usage guide

## Generate a batch

Under **Loop Parameters**, choose a key, scale, description and **2 to 8**
variations (default **4**). Under **Generation Parameters**, choose a provider
and model. Select **Generate Variations** once.

```mermaid
flowchart LR
    A[Save session settings] --> B[One Core batch request]
    B --> C{How many variations were saved?}
    C -->|All| D[Show MIDI downloads]
    C -->|Some| F[Show saved downloads and mark failed slots]
    C -->|None| E[Show one error with a next step]
```

Cards share progress. Downloads appear together, even if individual loops
finish processing earlier. Cost and available token counts below the cards
cover the whole batch. If a variation cannot be saved, or the model returns
fewer than you asked for, the affected cards show **Failed**.
Saved variations keep their original numbers and remain available for download
and audio rendering. Studio does not repeat the request.

If the whole batch fails, one error says what happened and what to do next. The
terminal running Studio has the full redacted error. Some errors offer a button:

| Button | What it does |
| --- | --- |
| **Open Settings** | Opens Settings and the API key fields |
| **Generate again** | Sends one new request with the current form settings |

If Studio could not save the session, its
[session folder](audio-and-data.md#session-files) may still contain MIDI files
you were charged for.

Each session keeps its original settings. Generating again creates a new
session and may incur another charge. Studio has no seed control for
reproducing a take.

## Adjust model controls

Core reports what each model supports. Switching models can change the controls.

| Control | How to use it |
| --- | --- |
| **Reasoning effort** | Choose a level. Select **none** to turn thinking off when available. The lowest named effort can still use reasoning. |
| **Extended thinking** | Switch thinking on or off for models that offer a toggle instead of levels. |
| **Temperature** | Adjust randomness from 0 to 1 (default 0.7). If thinking locks the slider, turning it off restores your choice. |

Models with mandatory thinking and no levels have no reasoning control.
Models without temperature support hide the slider.

### Ollama

Studio discovers models on page load. After installing a model or switching
hosts, use **Settings** > **Refresh models** to update the list and controls.
Models that report no completion support are filtered out.

In **Advanced Settings**, **Ollama Context Size** controls how many tokens
the model can work with. **Ollama default** leaves this to the server or
Modelfile. Larger presets use more memory and may exceed the model's limit.
See [troubleshooting](development.md#troubleshooting) if a model fails to load.

## Compare and revisit

- **Piano roll**. Zoom or pan to compare timing. Hover over a note for pitch,
  MIDI number, velocity, bar, beat and duration. The camera button saves the
  current view, always in dark colors. Older sessions may show a static image.
- **History**. Each saved session is a card with a small piano roll, model,
  key, date, stars and prompt. The roll shows the starred loop, or the first
  loop if none is starred. Narrow the cards with **Starred** or a model.
  Select a card to preview its loops and audio. **Open session** shows all its
  variations under **Generate**, without generating again.
- **Favorites**. Star a saved loop on its card. Favorites shows each
  one as a card with its own piano roll, newest session first. Changing loops
  stops playback. Select **Open session** to see a favorite beside its
  siblings in History.

A favorite points to the original session. [Download or back up the MIDI](audio-and-data.md#deletion)
before deleting that session.
