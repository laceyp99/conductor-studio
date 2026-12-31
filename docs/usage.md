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

If the whole batch fails, one error replaces the cards. It says what happened
and what to do next, with a button when one helps:

| Button | Shown for | What it does |
| --- | --- | --- |
| **Open Settings** | A missing or rejected key, an account that is out of credit or over its spending limit, an Ollama host that is unreachable or refuses access, or a model that is not ready | Opens Settings and the API key fields |
| **Generate again** | Timeouts, rate limits, lost connections and empty or unusable replies | Sends one new request with the current form settings, which may incur another charge |

If a model runs out of context or output tokens, the error names the settings
to change under **Generation Parameters** instead.

Studio never presses a button for you. Storage errors and errors without a
known cause have no button, because another request may not fix them. If a session
could not be saved, its [session folder](audio-and-data.md) may still contain
MIDI files you were charged for. Sessions opened from
History do not offer **Generate again**. The terminal running Studio has the
full redacted error.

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
  current view. Older sessions may show a static image.
- **History**. Choose a saved session and select **Open session** to revisit
  all its variations without generating again.
- **Favorites**. Star a saved loop on its card. Favorites lists loops by
  newest session. Changing loops stops playback. Select **Open source session**
  to compare a favorite with its siblings.

A favorite points to the original session. [Download or back up the MIDI](audio-and-data.md#deletion)
before deleting that session.
