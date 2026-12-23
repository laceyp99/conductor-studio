# Audio and data management

## MP3 previews

Install FluidSynth and FFmpeg and make both available on `PATH`. Restart
Studio and check **Settings** > **Audio previews**. You can download MIDI
even when audio or the piano roll fails.

```mermaid
flowchart TD
    A[Saved MIDI] --> B[Download MIDI]
    A --> C[Render MP3]
    C -->|Success| D[Play preview]
    C -->|Unavailable or failed| E[Check audio tools]
    E --> F[Retry audio]
    F --> C
```

**Retry audio** uses saved MIDI without contacting the model. Each successful
render gets a new filename. Core removes the previous preview, sometimes
on the next render if Windows still has the file open.

If you restore a missing file, select **Refresh media** in Favorites.
You can still unfavorite a loop whose files are missing.

## Session files

Studio stores sessions under `~/.conductor/studio/sessions/`. Set
`CONDUCTOR_HOME` before launch to change the suite root. Studio appends
`studio/sessions/` to that path.

```text
<session>/
  session.json
  session.previous.json
  core/generations/
    variations/batch_<id>.json
    gen_<id>/
      loop.mid
      loop-<timestamp>.mp3
  variants/01/
    loop.json
    piano-roll.png
```

The current `session.json` tracks the batch and its variations. Studio keeps
the preceding valid version as `session.previous.json`. Each saved variation has
its own generation folder and numbered folder for piano-roll data.

**Treat the whole folder as private.** The batch record includes the system
prompt, your prompt, model output and any returned reasoning. Studio serves
session files directly to connected clients. Provider keys stay in memory.

## Recovery

On restart, Studio marks unfinished work as interrupted. It does not repeat
the request or rebuild sessions from Core records. If Studio stopped after
the provider finished, the request may have been billed even when no results
appear. Check **History** before generating again.

Back up the Studio folder before downgrading. Older versions can read
complete four-variation sessions but may reject partial batches or other batch sizes.

## Deletion

Use **Download MIDI** for loops you want to keep. In **History**, **Delete
session permanently** removes the session, its favorites, provider records,
backups and media. There is no undo. Wait for generation and audio rendering
to finish first.

If deletion reports a filesystem error, some files may remain. Deletion
cannot recall copies already downloaded or loaded by a browser.
