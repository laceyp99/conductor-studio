# Changelog

## Unreleased

### Added

- Generate 2 to 8 four-bar MIDI variations in one batch and compare their
  piano rolls, with optional MP3 previews.
- Browse saved sessions in History as piano roll cards, filter them by star or
  model, and preview their loops before opening one. Star individual loops in
  Favorites.
- Choose a model from OpenAI, Anthropic, Google Gemini, OpenRouter or Ollama.
  Reasoning and temperature controls adapt to the selected model.
- Light mode covers piano rolls, variation cards, selections and error messages.
- Piano rolls draw chord tones, including rolled chords, alongside individual
  notes.
- Retry missing or failed audio previews from saved MIDI without another
  provider request.
- Failed generations explain what went wrong and what to do next, with a button
  to open Settings or generate again when it helps.
- Browse setup, usage, storage and development guides in [MkDocs](docs/index.md).

### Compatibility

- Existing four-variation sessions keep their original format. Earlier
  versions of Studio may reject sessions with other variation counts, or
  sessions whose generation failed in this version.
