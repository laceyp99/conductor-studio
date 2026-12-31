# Changelog

## Unreleased

### Added

- Generate 2 to 8 four-bar MIDI variations in one batch and compare their
  piano rolls, with optional MP3 previews.
- Revisit saved sessions in History and star individual loops in Favorites.
- Choose a model from OpenAI, Anthropic, Google Gemini, OpenRouter or Ollama.
  Reasoning and temperature controls adapt to the selected model.
- Piano rolls draw chord tones, including rolled chords, alongside individual
  notes.
- Retry missing or failed audio previews from saved MIDI without another
  provider request.
- Failed generations explain what went wrong and offer one button for the next
  step, such as opening Settings after a rejected key.
- Browse setup, usage, storage and development guides in [MkDocs](docs/index.md).

### Compatibility

- Existing four-variation sessions keep their original format. Earlier
  versions of Studio may reject sessions with other variation counts, or
  sessions with a generation or audio failure saved by this version.
