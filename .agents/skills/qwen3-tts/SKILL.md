---
name: qwen3-tts
description: |
  The Qwen3-TTS speech service candy and pod: the OpenAI-compatible speech API
  (POST /v1/audio/speech, GET /v1/audio/voices) that Open WebUI's `openai` TTS engine calls,
  served over the upstream qwen-tts python API by a charly-owned shim that starts an on-demand
  worker, gates it on free VRAM, and releases it when idle.
  MUST be invoked before building, deploying, configuring, or troubleshooting the qwen3-tts
  layer or pod.
---

# qwen3-tts

## What this is

A supervised HTTP speech service on **port 8000** that serves real Qwen3-TTS synthesis to any
OpenAI-compatible client, and `env_provide`s the three values a consumer needs to find it.

It exists because the upstream `QwenLM/Qwen3-TTS` repo ships **no HTTP server** — only a Gradio
demo, a CLI and a python API — and because the vLLM-Omni route (the officially endorsed
OpenAI-compatible server) needs a 10 GB base image that would not import on this host. The shim is
the charly-owned server the candy ships: the same two routes, over the same upstream API.

**Two processes, on purpose.** The public shim (`qwen3-tts-server.py`) never imports torch and
holds no CUDA context, so at rest the pod uses **no VRAM at all**. A synthesis request starts an
on-demand worker (`qwen3-tts-worker.py`, torch + `qwen-tts`), which loads the checkpoint and serves
over a Unix socket the shim proxies to. After `QWEN3_TTS_IDLE_UNLOAD_S` without a synthesis the
shim **kills the worker** — process exit releases the weights, the cached blocks and the CUDA
context together. The next request reloads.

## Properties

| Property | Value |
|---|---|
| Service | `qwen3-tts` (`%(ENV_HOME)s/.local/bin/qwen3-tts-server.py`, `restart: always`, `stop_timeout: 30`) |
| Port | `8000` (the worker listens on a Unix socket, never a published port) |
| Volume | `models` at `~/.cache/huggingface` — LAYER-declared `sharing: shared` (D-VOL-1): one store per image box. The deploy places only the backing and the host (D-VOL-2); see "Model cache" below |
| Requires | `layer-python` (pixi builder + env), `layer-supervisord` (the init) |
| Packages | `gcc`, `gcc-c++` — torch/triton JIT-compile at synthesis time |
| Python env | `pixi.toml`: torch cu130 from the pytorch index + `opencharly/Qwen3-TTS` at its CalVer tag + fastapi/uvicorn/httpx/soundfile |
| Files | `qwen3-tts-server.py` (shim, 0755), `qwen3-tts-worker.py` (worker, 0755), `qwen3_tts_common.py` (shared tables, 0644) |
| `env_provide` | `QWEN3_TTS_HOST` (`http://{{.ContainerName}}:8000/v1`), `QWEN3_TTS_SERVED_MODEL`, `QWEN3_TTS_VOICE` |

## The contract the consumer sees

Open WebUI's `_tts_openai` does exactly one thing: `POST {base}/audio/speech` with
`{input, model, voice, …params}` and reads raw audio bytes back. So:

- **`QWEN3_TTS_HOST` must end in `/v1`** — the consumer uses the base URL verbatim.
- **The served model id travels with the provide** (`QWEN3_TTS_SERVED_MODEL`): Open WebUI forces a
  `model` into every request, so the consumer must be able to name the model this server serves.
  The server CHECKS it: a `model` that is not the served checkpoint is a `400 model_not_served`
  naming the checkpoint, never a silent serve.
- **`GET /v1/audio/voices`** feeds the consumer's voice picker; without it the picker offers
  OpenAI's names (`alloy`, `ash`, …) that this server does not have. The list is the checkpoint's
  OWN speaker list (`model.get_supported_speakers()`) once the worker serves. The hardcoded
  nine-name preset list is served while the model is unloaded or after a failed start, and the
  response says which one it is (`"source": "model"` or `"source": "fallback"`).
- **`response_format` is honoured, not ignored.** The server encodes `wav` (default), `pcm`
  (headerless 16-bit LE), `flac` and `mp3` — the set it MEASURES as writable by the installed
  `libsndfile` at import — and answers with the matching `Content-Type`. Anything else (`opus`,
  `aac`, …) is a `400 unsupported_response_format` naming the supported set.
- **`GET /health` is the readiness signal, not decoration**: `200 {"status":"ok"}` only once the
  worker can synthesize; `503` otherwise, with a machine-readable `status`:
  `unloaded` (the normal idle state), `waiting_for_vram`, `loading`, `unloading`, or `error`.
  The body carries `worker_pid`, `vram_free_mib`, `load_attempts` and a `detail` reason.
  `/v1/models` keeps answering `200` throughout, including while unloaded.

## Configuration — every knob is an env var

Defaults live in the candy's `env:` and in the scripts, so a standalone run works and any deploy,
box or bed can override any value.

| Variable | Default | Effect |
|---|---|---|
| `QWEN3_TTS_MODEL` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | checkpoint; one per server |
| `QWEN3_TTS_DEVICE` | `cuda:0` | `cuda:0` or `cpu` (`cpu` also disables the gate) |
| `QWEN3_TTS_VOICE` | `vivian` | default preset voice when the request omits one |
| `QWEN3_TTS_PORT` | `8000` | public listen port |
| `QWEN3_TTS_LANGUAGE` | unset | language hint passed to the model |
| `QWEN3_TTS_INSTRUCT` | unset | deployment-wide style instruction |
| `QWEN3_TTS_IDLE_UNLOAD_S` | `600` | idle seconds before the worker is killed (`0` = never) |
| `QWEN3_TTS_GPU_MIN_FREE_MIB` | `4096` | free-VRAM floor before a spawn (`0` = gate disabled) |
| `QWEN3_TTS_GPU_WAIT_SECONDS` | `600` | the bounded wait for that floor (then 503) |
| `QWEN3_TTS_GPU_INDEX` | `0` | the GPU index queried |
| `QWEN3_TTS_GPU_POLL_S` | `5` | sampling interval inside the deadline |
| `QWEN3_TTS_NVML_LIB` | `libnvidia-ml.so.1` | the NVML library the gate reads free VRAM through |
| `QWEN3_TTS_GPU_FREE_MIB` | unset | DIAGNOSTIC override of the reading, in MiB (`unset` in every deployment) |
| `QWEN3_TTS_LOAD_TIMEOUT_S` | `1800` | spawn→ready deadline (covers a cold download) |
| `QWEN3_TTS_SYNTH_TIMEOUT_S` | `600` | proxy timeout for one synthesis |
| `QWEN3_TTS_WORKER` | sibling `qwen3-tts-worker.py` | worker script path |
| `QWEN3_TTS_WORKER_SOCKET` | `/tmp/qwen3-tts-worker.sock` | internal Unix socket |
| `QWEN3_TTS_WORKER_STOP_S` | `15` | SIGTERM→SIGKILL grace on release |
| `QWEN3_TTS_LOG_LEVEL` | `info` | uvicorn log level |

The fallback preset voices are `vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `ryan`, `aiden`,
`ono_anna`, `sohee`.

## Loading, the VRAM gate, and idle release

- **Nothing loads at service start.** `/health` is `503 unloaded` and the pod holds no VRAM.
- On a synthesis request the shim validates the request first, then — if no worker runs — polls
  `nvidia-smi --query-gpu=memory.free` until at least `QWEN3_TTS_GPU_MIN_FREE_MIB` is free, up to
  `QWEN3_TTS_GPU_WAIT_SECONDS`. The deadline is the guard; a missed deadline is
  `503 gpu_memory_unavailable` naming the last reading (mirrors pod-ollama's `wait_for_gpu`).
- Concurrent requests wait on ONE spawn (single-flight). A failed start is **not sticky**: the next
  request retries it, so a transient OOM heals when memory frees.
- The worker writes `ready` to a pipe only after uvicorn is listening AND the checkpoint is loaded.
  It arms `PR_SET_PDEATHSIG`, so a crashed shim cannot leave an orphan holding the card.
- After `QWEN3_TTS_IDLE_UNLOAD_S` with no synthesis (and no request in flight) the shim SIGTERMs
  the worker, escalating to SIGKILL after `QWEN3_TTS_WORKER_STOP_S`. The next request reloads.
- The checkpoint downloads into the `models` volume on the first load, so the first start on a
  fresh volume still takes minutes; `QWEN3_TTS_LOAD_TIMEOUT_S` bounds that wait.

## Model cache — ONE shared store, in the XDG data root

The checkpoint is Hugging Face **cache** data and belongs in the charly data root the resolver
owns (`spec/storeroot.Dir(DataRoot)`, DESIGN D-STORE-1 / D-STORE-11 / D-STORE-12), under
`models/huggingface`. With the default XDG roots that is `~/.local/share/charly/models/huggingface`;
`XDG_DATA_HOME` / `CHARLY_DATA_HOME` move it with the resolver, never with a hardcoded home path.

The candy declares `models` with `sharing: shared` (D-VOL-1), so its realized default is already
one store per image box (`charly-shared-<box>-models`). Bind it to the XDG data root in **every**
deployment and every check bed, so the checkpoint sits in the operator-managed store and is read by
every qwen3-tts pod:

```bash
# default XDG data root; with XDG_DATA_HOME/CHARLY_DATA_HOME set, use <data root>/models/huggingface
charly config qwen3-tts --bind models="$HOME/.local/share/charly/models/huggingface"
```

The container path stays `${HOME}/.cache/huggingface` and `HF_HOME` points at it; the shim and the
on-demand worker inherit that env, so a worker downloads into — and loads from — the SAME shared
store. The named default is box-wide (`charly-shared-qwen3-tts-models`, not a per-deploy volume),
but a bind to the XDG data root is still preferred: it puts the checkpoint where the operator's
host backups already look.

The live deployment and the `check-qwen3-tts-pod` bed both bind this path today.

## Deployment

```bash
charly config qwen3-tts
charly start qwen3-tts
charly status qwen3-tts           # Ports: <host>:8000
```

GPU access is automatic: charly emits `AddDevice=nvidia.com/gpu=all` on a host with a GPU and CDI,
and torch's cu130 wheels carry the CUDA runtime, so the plain base is enough. **Do not base
on `nvidia` today** — that base's `layer-cuda` pin predates the `cuda-cccl-fix` and fails to
build (opencharly/distro-fedora#110).

**The gate reads NVML, not a CLI, and the image ships no NVIDIA tooling.** `libnvidia-ml.so.1`
is what the container runtime injects into a GPU pod (measured: the library and `/dev/nvidia0`
present, `/usr/bin/nvidia-smi` absent in one deployment), so the gate uses the library and works
either way. Baking `nvidia-utils` into a pod image is forbidden by the pod/driver contract
(`pod-cdi`/`layer-cdi` fail such a build). An image that bakes no NVIDIA tooling is correct; a
deploy that receives no device answers `503 gpu_unavailable`.

The composing image is `distro-cachyos/box/qwen3-tts`; its disposable bed
`check-qwen3-tts-pod` is the live witness (lazy start, synthesis, gate refusal, idle release,
reload).

## Verification

```bash
# unloaded at start is the LAZY contract, not a failure
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:${HOST_PORT}/health   # 503 unloaded
curl -s http://127.0.0.1:${HOST_PORT}/health                                    # {"status":"unloaded",...}
curl -s http://127.0.0.1:${HOST_PORT}/v1/audio/voices
# the request triggers the gate + the worker, and returns real audio
curl -s -X POST -H 'Content-Type: application/json' \
     -d '{"input":"hello","voice":"vivian"}' \
     -o /tmp/x.wav -w '%{http_code} %{content_type}\n' \
     http://127.0.0.1:${HOST_PORT}/v1/audio/speech
head -c 4 /tmp/x.wav            # RIFF
curl -s http://127.0.0.1:${HOST_PORT}/health   # 200 ok, worker_pid, vram_free_mib
# after the idle TTL: status unloaded, the worker pid gone, free VRAM back to the baseline
```

The baked `check:` steps run `tests/test_surface.py` (a stub worker drives lazy start,
single-flight, the UDS proxy, the gate in both directions, the idle kill and the reload),
`tests/test_common.py` (encoding/voice/readiness/state-machine contracts),
`tests/test_torch_free.py` (the shim imports neither torch nor `qwen_tts` — the guard that keeps
the idle release total) and `tests/test_nvml_gate.py` (the free-VRAM gate answers through NVML, and
its diagnostic override refuses a non-numeric value). They are build-scope, so `charly check box`
runs them against the image.

**Every `tests/…` path below is relative to a checkout of THIS repo** — run it from the repo root.
The published copy of this skill lives in the marketplace corpus, where no `tests/` tree sits beside
it, so those commands are developer checks, not something to run from wherever you happen to be.

The **real worker boundary** — the actual `qwen3-tts-worker.py` loading torch + the checkpoint,
serving uvicorn over a Unix socket, writing the ready pipe, dying with its parent, and being killed
on idle — is proven by `tests/test_real_worker.py` on **CPU** with the candy's own pixi env and a
populated `HF_HOME`:

```bash
# from the repo root — `tests/` ships with this repo, not with the corpus copy
HF_HOME=~/.local/share/charly/models/huggingface \
  pixi run python tests/test_real_worker.py
```

Without the checkpoint it skips visibly (it never mocks the model). It is not a baked plan step
because the image carries no checkpoint.

## Related

- `/charly-openwebui:openwebui` — the consumer side: `env_accept`, the `AUDIO_TTS_*` projection, ffmpeg
- `/charly-ollama:ollama` — the org's existing bounded free-VRAM gate (`OLLAMA_GPU_MIN_FREE_MIB`)
- `/charly-image:layer` — candy authoring (`env_provide`, `service:`, `volume:`)
- `/charly-check:check` — the check/ADE surface
- `/charly-internals:disposable` — why the release target is `disposable: true`

## Style instruction (`instruct`)

The CustomVoice path accepts a free-text delivery description — emotion, pace,
character — through the model's own `instruct` kwarg:

- `QWEN3_TTS_INSTRUCT` sets a deployment-wide default;
- a request's `instruct` field overrides it for that call.

```
curl -sS http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello","voice":"vivian","instruct":"warm, unhurried, smiling"}'
```

An unset instruction is the model's own default and costs nothing.
