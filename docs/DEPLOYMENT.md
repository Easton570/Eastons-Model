# Easton Deployment

The current inference backend runs on Apple Silicon with macOS 15 or newer. It uses MLX and cannot run in a standard Linux Docker container or on GitHub Pages. Repository hosting distributes code and weights; the local Mac performs inference.

Follow the root README to install the separate MLX environment, download the GitHub release weights, and launch `start-easton.command`. Open http://127.0.0.1:8000. `start-web.command` is an alias for the same default Easton launcher. Stop the recorded server with `stop-easton.command`.

Startup uses local files only. The launch script prevents a second model load when the port is already occupied. Use one worker without reload mode on an 8GB Mac.

Optional settings:

```bash
PORT=8001 ./start-easton.command
QWEN_CONTEXT_LENGTH=2048 ./start-easton.command
QWEN_KEEP_RESIDENT=0 ./start-easton.command
QWEN_MODEL_PATH=/absolute/path/to/model ./start-easton.command
EASTON_FACT_MODE=off ./start-easton.command
```

The local chat default is 4,096 tokens on the 8GB Mac. File storage and iCloud capacity do not increase unified memory. The model files must be available locally during inference.

The `legacy/Dockerfile.gpt2` file is preserved historical material. It is not a supported Easton image and its old checkpoint assumptions do not describe the modern experimental GPT branch.

The default launch uses the portable `persona/grounded-release-v1` fact bundle.
Health metadata reports `fact_mode: grounded`, the bundle version, and
`adapter_active: false`. Do not carry an old `QWEN_ADAPTER_PATH` or
`QWEN_SYSTEM_PROMPT_PATH` override into this mode: startup rejects those settings.
Stop the server before switching modes; `EASTON_FACT_MODE=off` serves general chat
without the fact layer. Both modes use the same model files and generation defaults.
See [experimental release limitations](GROUNDED_PERSONA.md).
