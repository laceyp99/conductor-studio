# Getting started

## Run locally

Install Git, Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) 0.12.6
or newer on Windows, macOS or Linux.

```powershell
git clone https://github.com/laceyp99/conductor-studio.git
cd conductor-studio
uv sync --locked
uv run --locked conductor-studio
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). To use another port,
append `--port 7861` to the launch command.

## Connect one provider

In **Settings**, enter a key and select **Save keys in memory**. For Ollama,
start the service with a model installed, check **Ollama host** and select
**Refresh models**. Use **Save host** if you change the address.

You can also set an environment variable before starting Studio.

| Provider | Environment variable |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Ollama | `OLLAMA_API_HOST_ADDRESS` |

Settings override the environment for the running process. **Clear session
overrides** or restart Studio to return to the environment values.

## Make your first comparison

1. Open **Generate** and choose **A** and **Minor** under **Loop Parameters**.
2. Enter *Sparse piano chords with a syncopated bass line. Leave beat four empty.*
3. Leave **Variations** at **4** and select your provider and model.
4. Select **Generate Variations** once. A hosted provider may charge for the batch.
5. Compare the gaps at the end of each bar. Select **Favorite** to keep a
   loop handy or **Download MIDI** to open it in your music software.

For playback in Studio, set up [MP3 previews](audio-and-data.md#mp3-previews).

## Private access

Studio listens on this computer by default. Gradio sharing is disabled.
For a trusted private preview, use the server's Tailscale IP in place of
`<tailscale-ip>` in `uv run --locked conductor-studio --host <tailscale-ip> --allow-network`.

**There is no authentication.** Anyone who can reach Studio can use it and
read [session files](audio-and-data.md#session-files), including provider
messages. Keep it off the public internet.
