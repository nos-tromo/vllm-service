# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Data confidentiality — hard rule

**NEVER expose actual production or testing data in any file committed or
pushed to git.** This covers not only file contents but also metadata that
references real data: filenames, file descriptions, social-media account
names or handles, user identifications, sample records, log excerpts, and
screenshots. It applies everywhere git sees — source code, tests, fixtures,
docs, examples, configs, commit messages, and CI files. Use fully synthetic,
invented placeholders instead.

**Likewise, NEVER expose local filepaths from development machines** —
absolute paths or home directories such as `/Users/<name>/...`,
`/home/<name>/...`, or `C:\Users\...` — anywhere git sees. The only
permitted paths are relative project paths starting from the project's
root (e.g. `docker/compose.yaml`).

## Planning

For any non-trivial change (>1 file or any root-cause fix), present a plan and wait for approval BEFORE editing code. Do not start with Edit/Write on a fresh investigation.

## What this repo is

A pure infrastructure repo: a Docker Compose stack that fronts several vLLM
backends with a single LiteLLM Proxy router. The Docker assets live under
`docker/` (`docker/compose.yaml`, `docker/compose.override.yaml`,
`docker/compose.gliner-only.yaml`, `docker/compose.rerank-only.yaml`,
`docker/compose.clip-only.yaml`, `docker/compose.embed-only.yaml`,
`docker/compose.diarize-only.yaml`,
`docker/compose.asr-only.yaml`, `docker/compose.vad-only.yaml`,
`docker/compose.topics-only.yaml`, `docker/compose.faces-only.yaml`,
`docker/Dockerfile.vllm`,
`docker/Dockerfile.gliner.cuda`, `docker/Dockerfile.gliner.cpu`,
`docker/Dockerfile.rerank.cpu`, `docker/Dockerfile.clip.cuda`,
`docker/Dockerfile.clip.cpu`, `docker/Dockerfile.embed.cpu`,
`docker/Dockerfile.diarize.cuda`,
`docker/Dockerfile.diarize.cpu`, `docker/Dockerfile.asr.cpu`,
`docker/Dockerfile.vad.cpu`, `docker/Dockerfile.topics.cpu`, `docker/topics/`,
`docker/Dockerfile.faces.cpu`, `docker/faces/`, `docker/diarize/`,
`docker/litellm.config.yaml`, and `docker/router/` — the router's audit and
prefix-cache salt callbacks, mounted into the pinned LiteLLM image, see "Audit log"
and "Prefix-cache isolation" below) plus `.env`
and `.dockerignore` at the repo root. Besides `docker/router/router_audit.py`
(and its vendored `audit_event.py` / `audit_runtime.py`, which are never
edited) and `docker/router/cache_salt.py`, the only Python sources are
`src/rerank_server.py`, `src/clip_server.py`, `src/embed_server.py`,
`src/diarize_server.py` (and its `src/diarize_audio.py`,
`src/diarize_pipeline.py`, `src/diarize_compat.py`, and
`src/diarize_gate.py` helpers),
`src/asr_server.py`, `src/vad_server.py`, `src/topics_server.py`
(and its `src/topics_fit.py`), and `src/faces_server.py` (and its
`src/faces_cluster.py`) —
small FastAPI wrappers around Hugging Face models that ship because there
is no off-the-shelf server that speaks the Jina-shape `/rerank`, `/clip`,
`/pooling`/`/tokenize`, `/diarize`, `/vad`, `/topics/fit`, or
`/faces/detect`/`/faces/group` contracts the full stack exposes. (`asr_server.py` is
the exception — it speaks the standard OpenAI `/v1/audio/transcriptions`
contract, but exists to serve Whisper on CPU via openai-whisper where the
full stack uses vLLM.) (`diarize_compat.py`
holds the two pyannote-vs-base-image compat shims, applied before
pyannote is imported: it restores the handful of `torchaudio` symbols
that torchaudio 2.9+ removed (each stub is `hasattr`-guarded, so it's a
no-op where pyannote no longer needs them — the server decodes audio via
ffmpeg and never uses torchaudio's file I/O) — and it
allowlists the trusted checkpoint globals (`TRUSTED_CHECKPOINT_GLOBALS`)
so PyTorch 2.6+'s `weights_only=True` `torch.load` can load the gated
weights. Both diarize Dockerfiles' build smoke tests round-trip those
globals so a base-image bump that breaks either shim fails the build.)

## Container hardening (deploy ADR 0001)

Every first-party image runs as the non-root `app` user (uid `10001`,
`HOME=/home/app`); the router uses upstream's `litellm-non_root` image
variant. The shared `huggingface-cache` volume is therefore mounted at
**`/home/app/.cache/huggingface/hub`** (was `/root/...`) — `HF_HUB_CACHE`
is baked into every image and set in `x-vllm-env` as belt-and-braces, and
`ASR_DOWNLOAD_ROOT`/`PYANNOTE_CACHE` follow the same path. Compose applies
`no-new-privileges` + `cap_drop: ALL` everywhere; most services also run
`read_only`. Two shapes of writable `/tmp`: `embed`, `embed-sparse`, `rerank`,
`clip` and `faces` get a 64m tmpfs (`faces` reads its JSON bodies, ≤ 32 MiB,
into memory), while the five services that receive whole
uploads (`router`, `asr`, `diarize`, `vad`, `topics`) share the disk-backed
`media-tmp` volume instead — starlette spools multipart bodies to `/tmp`, and
Nextext allows multi-GB files, which a RAM tmpfs would have to hold. (The
router's audit lock sits on a 1m tmpfs of its own at `/run/audit`, because
`media-tmp` is reachable from the other four.) The `read_only`
vLLM backends additionally carry a 256m tmpfs at `~/.cache/vllm`, which vLLM
0.26 writes to even on pooling runners. Two documented deferrals keep a
writable rootfs: `chat` (vLLM's torch-compile cache under `~/.cache/vllm`)
and `gliner` (Ray session dirs under `/tmp/ray`).

**Ownership is self-healing:** the `volume-permissions` one-shot present in
every compose shape but `topics-only` (the other nine) chowns any
wrong-owner entries under the huggingface-cache mountpoint to `10001:10001`
before any backend starts, at every `up` — so a fresh, root-owned volume and
an already-owned multi-GB cache both boot cleanly with no separate migration
step. Cautious operators on airgapped hosts may still want to snapshot the
hf-cache mountpoint manually before the first hardened start (runbook:
`docs/hardening-migration.md` in the `deploy` repo). The same uid is shared
with docint's mounts of this volume, so the fix applies uniformly there too.

## Deployment shapes

Ten independent compose projects, picked per host:

- **Full stack** (`docker/compose.yaml`, CUDA-required) — chat, embed,
  embed-sparse, rerank, clip, asr, diarize, vad, faces, gliner, topics, router,
  plus the one-shot `volume-permissions` init job. The original shape; reached
  as `http://vllm-router:4000/...` on `inference-net`. GLiNER is routed via the
  router's `/gliner` pass-through, diarization via `/diarize`, voice activity
  detection via `/vad`, topic-model fits via `/topics/fit`, face detection and
  grouping via `/faces/detect` and `/faces/group`. (`vad` and `faces` are small
  CPU services even in the full stack — neither gains from CUDA.)

  The gliner container is supervised by `scripts/gliner_watchdog.sh` (installed as
  `/usr/local/bin/gliner-watchdog`): it probes `POST /gliner` and self-exits after
  `NER_WATCHDOG_FAILURES` consecutive failures so `restart: unless-stopped` recreates
  the container, recovering from the Ray Serve rank-consistency wedge
  (ray-project/ray#63862). The Docker healthcheck uses the same functional probe;
  set `NER_WATCHDOG_ENABLED=false` to disable. Knobs: `NER_WATCHDOG_*` in `.env.example`.
  The wedge is fixed upstream in Ray >= 2.57.0 (ray-project/ray#64636; both gliner
  Dockerfiles floor `ray[serve]>=2.57`), but the watchdog stays as defense-in-depth:
  Ray's memory monitor can still kill the ServeController/replica under host RAM
  pressure and leave gliner unresponsive (see `NER_RAY_MEMORY_THRESHOLD`).
- **NER-only** (`docker/compose.gliner-only.yaml`, CPU OK) — a single
  `gliner-only` container on `inference-net`, no router, no GPU requirement.
  Intended for hosts that run Ollama (or another non-vLLM provider) for
  chat/embeddings but still want NER out of the consuming app. Reached
  directly as `http://gliner-only:8000/gliner` on `inference-net`; there is
  no Bearer auth (trust `inference-net` the way `data-net` is trusted for
  Qdrant). Uses the CPU-only `Dockerfile.gliner.cpu` (non-CUDA PyTorch
  base, multi-arch) and defaults `NER_MODEL` to `gliner_medium-v2.5`.
- **Rerank-only** (`docker/compose.rerank-only.yaml`, CPU OK) — a single
  `rerank-only` container on `inference-net`, no router, no GPU. Same
  audience as NER-only; pairs with it so an Ollama-on-CPU host can offer
  both `/gliner` and `/rerank` without the full CUDA stack. Reached as
  `http://rerank-only:8000/rerank` on `inference-net`. Speaks the same
  Jina-shape `{model, query, documents, top_n}` → `{results: [{index,
  relevance_score}]}` contract as the full-stack vLLM `rerank` service,
  so consumers (docint's `VLLMRerankPostprocessor`) target either
  backend by changing the base URL alone. Uses `Dockerfile.rerank.cpu`
  (uv-managed Python 3.11, CPU torch, transformers) and ships a tiny
  FastAPI server at `src/rerank_server.py` that drives the cross-
  encoder directly (tokenize → forward → sigmoid).
- **CLIP-only** (`docker/compose.clip-only.yaml`, CPU OK) — a single
  `clip-only` container on `inference-net`, no router, no GPU. Same
  audience as NER-only / Rerank-only; co-deployable so a non-CUDA host
  can offer `/gliner`, `/rerank`, and `/clip/embed_{image,text}` at
  once. Reached as `http://clip-only:8000/clip/*`. Speaks the same
  contract the full-stack `clip` service exposes (also a FastAPI app
  on the same Python file), so docint's image-ingestion path
  (`docint/utils/clip_client.py`) targets either backend by changing
  the base URL alone. Uses `Dockerfile.clip.cpu` (uv-managed
  Python 3.11, CPU torch, transformers, Pillow) and ships
  `src/clip_server.py`.
- **Embed-only** (`docker/compose.embed-only.yaml`, CPU OK) — a single
  `embed-only` container on `inference-net`, no router, no GPU. Same
  audience as NER-only / Rerank-only / CLIP-only; co-deployable so a
  non-CUDA host can offer `/gliner`, `/rerank`, `/clip/*`, and
  dense + sparse embeddings at once. Reached as `http://embed-only:8000`.
  Serves **all three** of the full stack's `embed`-backend contracts from
  one loaded `BAAI/bge-m3`: `POST /v1/embeddings` (OpenAI-compatible dense
  embeddings), `POST /pooling` (`task: "token_classify"`, the learned
  sparse/lexical weights), and `POST /tokenize` — so consumers (docint's
  dense and sparse encoders) target either backend by changing the base
  URL alone, and both a consumer's embedding base and its sparse base can
  point at this same container. Uses `Dockerfile.embed.cpu` (uv-managed
  Python 3.11, CPU torch, transformers) and ships `src/embed_server.py`,
  which drives `BAAI/bge-m3` directly rather than through `FlagEmbedding`
  (same aarch64-build rationale as `rerank-only`). On a dev host this
  replaces Ollama's `bge-m3` outright rather than sitting alongside it —
  Ollama then serves chat only, and the model is loaded once instead of
  twice.
- **Diarize-only** (`docker/compose.diarize-only.yaml`, CPU OK) — a single
  `diarize-only` container on `inference-net`, no router, no GPU. Same
  audience as NER-only / Rerank-only / CLIP-only / Embed-only;
  co-deployable so a non-CUDA host can offer `/gliner`, `/rerank`,
  `/clip/*`, `/v1/embeddings`+`/pooling`+`/tokenize`, and `/diarize` at
  once. Reached as
  `http://diarize-only:8000/diarize`. Runs the same
  `src/diarize_server.py` the full-stack `diarize` service does, so it
  speaks the identical multipart `/diarize` contract; consumers (Nextext)
  target either backend by changing the base URL alone. Uses
  `Dockerfile.diarize.cpu` (uv-managed Python 3.11, `ffmpeg`; CPU torch +
  torchaudio + torchcodec pinned in the Dockerfile, `pyannote.audio` and
  the rest installed from the locked closure in `docker/diarize/`). The pyannote
  weights are gated
  on the HF Hub (see "Diarization backend" below for the one-time
  pre-download), so unlike the other CPU shapes its cache cannot be
  populated anonymously.
- **ASR-only** (`docker/compose.asr-only.yaml`, CPU OK) — a single `asr-only`
  container on `inference-net`, no router, no GPU. Same audience as the other
  CPU shapes. The full-stack `asr` runs Whisper on vLLM (CUDA-only), so this
  shape instead ships `src/asr_server.py` around **openai-whisper** but
  exposes the identical OpenAI `/v1/audio/transcriptions` contract, so
  consumers (Nextext) target either backend by changing the base URL alone.
  Reached as `http://asr-only:8000/v1/audio/transcriptions`. Uses
  `Dockerfile.asr.cpu` (uv-managed Python 3.11, CPU torch, `openai-whisper`,
  `ffmpeg`); `WHISPER_MODEL` defaults to `openai/whisper-large-v3` (mapped to
  the openai-whisper name `large-v3`). Whisper weights are public — no gated
  download.
- **VAD-only** (`docker/compose.vad-only.yaml`, CPU OK) — a single `vad-only`
  container on `inference-net`, no router, no GPU. Runs the same
  `src/vad_server.py` the full-stack `vad` service does (Silero VAD), so it
  speaks the identical multipart `/vad` contract; consumers (Nextext) target
  either backend by changing the base URL alone. Reached as
  `http://vad-only:8000/vad`. Uses `Dockerfile.vad.cpu` (uv-managed
  Python 3.11, CPU torch + torchaudio, `silero-vad`, `ffmpeg`). The
  `silero-vad` package bundles its weights, so — unlike diarize-only —
  nothing is downloaded; airgap-clean out of the box.
- **Topics-only** (`docker/compose.topics-only.yaml`, CPU OK) — a single
  `topics-only` container on `inference-net`, no router, no GPU. Runs the same
  `src/topics_server.py` the full-stack `topics` service does (a BERTopic fit
  over caller-supplied vectors), so it speaks the identical multipart
  `/topics/fit` contract. Reached as `http://topics-only:8000/topics/fit`.
  Uses `Dockerfile.topics.cpu` (Python 3.11, installed from the locked closure
  in `docker/topics/`).
- **Faces-only** (`docker/compose.faces-only.yaml`, CPU OK) — a single
  `faces-only` container on `inference-net`, no router, no GPU. Runs the same
  `src/faces_server.py` the full-stack `faces` service does (YuNet detection +
  SFace grouping through OpenCV), so it speaks the identical JSON
  `/faces/detect` and `/faces/group` contracts. Reached as
  `http://faces-only:8000/faces/{detect,group}`, dev port `FACES_HOST_PORT`
  (8009). Uses `Dockerfile.faces.cpu` (Python 3.11, installed from the locked
  closure in `docker/faces/`; no torch). Its two ONNX files come from the
  `huggingface-cache` volume — see "Faces backend" below.

The shapes are **not profiles of one compose file** — they have different
images, different topologies, and (gliner-only, rerank-only, clip-only,
embed-only, diarize-only, asr-only, vad-only, topics-only, faces-only) no
router. Pick one per host. They reuse the same external `inference-net` network and
`huggingface-cache` volume, so the one-time `make network` / `make volumes`
prerequisites apply to all of them. The nine CPU-only shapes can coexist on a
single host because they target different network aliases and host ports.

## Common commands

The `Makefile` is the entry point — it points Compose at `docker/compose.yaml`,
since a bare `docker compose` from the repo root no longer finds the compose
file. It builds and runs the full stack (chat, embed, embed-sparse, rerank,
clip, asr, diarize, vad, faces, gliner, topics, router) — there are no optional
profiles.

Prerequisites (one-time per host):

```bash
make network           # create the external inference-net
make volumes           # create the huggingface-cache Docker volume
cp .env.example .env   # then edit model IDs / API key / GPU placement
```

Bring the stack up:

```bash
make build                 # build images for the full stack
make up                    # detached, no build; production shape (no host ports)
make up-dev                # detached, no build; with host ports published (dev)
make dev                   # build, then up-dev (dev convenience)
```

`make up` and `make up-dev` are detached and never build (`up -d --no-build`) —
build first with `make build`, or use `make dev` (build + up-dev). `make up`
runs the base `docker/compose.yaml` alone (production shape — no host ports);
`make up-dev` layers `docker/compose.override.yaml` so the router is published
on the host for dev.

Or, for the NER-only shape (no CUDA, no router — pairs with Ollama):

```bash
make build-gliner-only    # builds vllm-service-gliner-cpu
make up-gliner-only       # one gliner-only container on inference-net (no host port)
make up-dev-gliner-only   # like 'up-gliner-only', but publishes the GLiNER port on the host
make stop-gliner-only
make bundle-gliner-only   # versioned .tar.gz of the gliner-cpu image
```

Or, for the Rerank-only shape (no CUDA, no router — pairs with Ollama,
typically co-deployed with NER-only):

```bash
make build-rerank-only    # builds vllm-service-rerank-only
make up-rerank-only       # one rerank-only container on inference-net (no host port)
make up-dev-rerank-only   # like 'up-rerank-only', but publishes the rerank port on the host
make stop-rerank-only
make bundle-rerank-only   # versioned .tar.gz of the rerank-only image
```

Or, for the CLIP-only shape (no CUDA, no router — pairs with Ollama,
typically co-deployed with NER-only and Rerank-only):

```bash
make build-clip-only      # builds vllm-service-clip-cpu
make up-clip-only         # one clip-only container on inference-net (no host port)
make up-dev-clip-only     # like 'up-clip-only', but publishes the CLIP port on the host
make stop-clip-only
make bundle-clip-only     # versioned .tar.gz of the clip-cpu image
```

Or, for the Embed-only shape (no CUDA, no router; on a dev host this
replaces Ollama's `bge-m3` rather than pairing with it — Ollama then
serves chat only, and the model loads once instead of twice — typically
co-deployed with NER-only, Rerank-only, and CLIP-only):

```bash
make build-embed-only    # builds vllm-service-embed-only
make up-embed-only       # one embed-only container on inference-net (no host port)
make up-dev-embed-only   # like 'up-embed-only', but publishes the embed port on the host
make stop-embed-only
make bundle-embed-only   # versioned .tar.gz of the embed-only image
```

Or, for the Diarize-only shape (no CUDA, no router — pairs with Ollama,
typically co-deployed with NER-only, Rerank-only, CLIP-only, and
Embed-only):

```bash
make build-diarize-only   # builds vllm-service-diarize-cpu
make up-diarize-only      # one diarize-only container on inference-net (no host port)
make up-dev-diarize-only  # like 'up-diarize-only', but publishes the diarize port on the host
make stop-diarize-only
make bundle-diarize-only  # versioned .tar.gz of the diarize-cpu image
```

Or, for the ASR-only shape (no CUDA, no router — CPU openai-whisper; pairs
with Ollama):

```bash
make build-asr-only       # builds vllm-service-asr-cpu
make up-asr-only          # one asr-only container on inference-net (no host port)
make up-dev-asr-only      # like 'up-asr-only', but publishes the ASR port on the host
make stop-asr-only
make bundle-asr-only      # versioned .tar.gz of the asr-cpu image
```

Or, for the VAD-only shape (no CUDA, no router — Silero VAD; pairs with
Ollama):

```bash
make build-vad-only       # builds vllm-service-vad-cpu
make up-vad-only          # one vad-only container on inference-net (no host port)
make up-dev-vad-only      # like 'up-vad-only', but publishes the VAD port on the host
make stop-vad-only
make bundle-vad-only      # versioned .tar.gz of the vad-cpu image
```

Or, for the Topics-only shape (no CUDA, no router — topic-model fit):

```bash
make build-topics-only    # builds vllm-service-topics-cpu
make up-topics-only       # one topics-only container on inference-net (no host port)
make up-dev-topics-only   # like 'up-topics-only', but publishes the topics port on the host
make stop-topics-only
make bundle-topics-only   # versioned .tar.gz of the topics-cpu image
```

Or, for the Faces-only shape (no CUDA, no router — face detection and
grouping):

```bash
make build-faces-only     # builds vllm-service-faces-cpu
make up-faces-only        # one faces-only container on inference-net (no host port)
make up-dev-faces-only    # like 'up-faces-only', but publishes the faces port on the host
make stop-faces-only
make bundle-faces-only    # versioned .tar.gz of the faces-cpu image
```

Other useful operations use the raw compose form, pointed at the compose file:

```bash
docker compose --env-file .env -f docker/compose.yaml logs -f router    # follow LiteLLM proxy logs
docker compose --env-file .env -f docker/compose.yaml logs -f chat      # follow a single backend
docker compose --env-file .env -f docker/compose.yaml up -d chat        # recreate one backend to apply .env changes (restart does not re-read env)
docker compose --env-file .env -f docker/compose.yaml ps                # health status of each service
make stop                                                               # stop the active service set
```

Build and bundle commands:

```bash
make build               # build images for the full stack
make bundle              # versioned .tar.gz pair from the latest annotated release tag (production)
make bundle-dev          # .tar.gz pair of the current working tree (dev/soak)
```

CI runs no tests, but the Python sources in `src/`, `docker/router/` and
`eval/` are linted with the
org-wide strict regime — ruff + pyrefly via `.pre-commit-config.yaml`, mirroring
`nos-tromo/.github`'s canonical `configs/python-strict/` (only `target-version`
differs → `py311`). CI enforces it in the `python-lint` job, which first runs
that repo's `validate_strict_config.py` to fail on any drift from the canonical
config. Run locally with `uv sync` then `uv run pre-commit run --all-files`
(`make verify`). Unit tests live in `eval/tests/` and stub their heavy
dependencies: `uv run --group eval pytest eval/tests/`; the router's audit
callback alone is `eval/tests/test_router_audit.py`. The
heavy ML backends (torch, transformers, openai-whisper, pyannote, silero,
bertopic, umap-learn, hdbscan, scikit-learn, opencv) are
not installed for linting — `pyrefly` treats them as `Any` (`ignore-missing-imports`);
only the light typed deps (`fastapi`, `pydantic`, `numpy`) are declared so
strict mode can check the first-party code.

The servers (`src/rerank_server.py`, `src/clip_server.py`,
`src/embed_server.py`, `src/diarize_server.py`, `src/asr_server.py`,
`src/vad_server.py`, `src/topics_server.py`, `src/faces_server.py`) are also
small enough to verify by curl — rerank, clip, embed, asr, vad, topics and
faces against their running standalone containers, diarize through the
full-stack router — see the Architecture / Rerank-only, CLIP-only, Embed-only,
Diarization, ASR-only, VAD and Faces sections below (topics:
`docs/api-reference.md`).

## Architecture

### Routing model

`router` (LiteLLM Proxy, port 4000 inside, published on
`${ROUTER_HOST_PORT:-9000}` on the host by `docker/compose.override.yaml`
when `make up-dev` is used) is the **only** entry point. Clients always send to
the router. OpenAI-compatible backends are selected by the `model` field in
the request body rather than by path; the backends with their own contracts
are reached by path pass-through instead (see below).
`docker/litellm.config.yaml` maps each
`model_name` (read from env vars at startup) to an upstream `api_base`
(`http://chat:8000/v1`, `http://embed:8000/v1`, etc.).

LiteLLM natively exposes `/v1/chat/completions`, `/v1/completions`,
`/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions`,
`/v1/audio/translations`, and `/v1/models`. `/v1/rerank` is deliberately NOT a
pass-through — LiteLLM's own rerank route takes precedence over
`pass_through_endpoints`, so `rerank` is a `model_list` entry (`hosted_vllm`
provider, `api_base` without the `/v1` suffix) selected by the `model` field
like `chat`, `embed` and `asr`.

The paths that ARE forwarded by `pass_through_endpoints` are `/pooling` and
`/tokenize` (to `embed-sparse`), GLiNER's `/gliner`, CLIP's `/clip/*`,
diarization's `/diarize`, VAD's `/vad`, the topic-model fit's
`/topics/fit`, and face detection and grouping's `/faces/detect` and
`/faces/group`. All but `/pooling` and `/tokenize` have upstreams that are *not*
vLLM containers — they go to the `gliner` (Ray Serve), `clip` (FastAPI),
`diarize` (FastAPI), `vad` (FastAPI), `topics` (FastAPI), and `faces`
(FastAPI) services.

Every pass-through entry carries `auth: true`, so the master key gates them
exactly like the OpenAI-shaped routes. LiteLLM made that the default in
v1.84.0 — it is written out per entry anyway, so the posture is read off the
config rather than inherited from the pinned release. The
`pass_through_request_timeout` setting (4h) likewise overrides the 600s default
introduced in v1.91.0, which would otherwise abort long `/diarize` uploads.
When adding a pass-through, copy both properties rather than relying on
defaults.

### Backends

Five of the eleven workers share the same `docker/Dockerfile.vllm` image,
launched with a different model and per-service env-driven flags:

- `chat` — general LLM (`TEXT_MODEL`)
- `embed` — dense embeddings, `--runner pooling --convert embed` (`EMBED_MODEL`)
- `embed-sparse` — the same image and the same `EMBED_MODEL` run a second time
  with `--pooler-config.task token_classify`, serving `/pooling` and
  `/tokenize`; vLLM binds one pooling task per server, so the sparse contract
  needs its own process
- `rerank` — reranker, `--runner pooling` (`RERANK_MODEL`)
- `asr` — Whisper (`WHISPER_MODEL`)

The other six do not run vLLM:

- `gliner` — GLiNER zero-shot NER via Ray Serve (`NER_MODEL`, default
  `gliner-community/gliner_large-v2.5` on CUDA; set `NER_DEVICE=cpu` with
  the `gliner_medium-v2.5` variant for CPU-only hosts). Uses
  **`docker/Dockerfile.gliner.cuda`** (pytorch base + `gliner[serve]`).
  GLiNER's span-matching head isn't a stock HF classification head and the
  DeBERTa-v2/v3 disentangled attention used by the v2.5 checkpoints isn't
  natively supported by vLLM, so vLLM-native serving is not viable. The
  endpoint is `POST /gliner` with body `{text, labels, threshold}`, reached
  via the router's `/gliner` pass-through (not `/v1/...`).
- `clip` — CLIP image+text embedding via FastAPI (`CLIP_MODEL`). Uses
  **`docker/Dockerfile.clip.cuda`** and runs `src/clip_server.py`;
  reached via the router's `/clip/*` pass-throughs.
- `diarize` — speaker diarization via FastAPI (`DIARIZE_MODEL`, default
  `pyannote/speaker-diarization-community-1`). Uses
  **`docker/Dockerfile.diarize.cuda`** and runs `src/diarize_server.py`.
  pyannote is a multi-model pipeline (PyanNet segmentation + WeSpeaker
  embedding + agglomerative clustering), none of which are vLLM-supported
  architectures, so vLLM-native serving is not viable. The endpoint is
  `POST /diarize` (multipart audio + optional speaker-count form fields),
  reached via the router's `/diarize` pass-through.
- `vad` — Silero voice activity detection via FastAPI (`VAD_MODEL`, default
  `silero_vad`). Uses **`docker/Dockerfile.vad.cpu`** and runs
  `src/vad_server.py`. Silero is a tiny JIT speech/non-speech classifier,
  not a vLLM-supported architecture; it is CPU-only (no GPU benefit), so it
  runs on CPU even in the full stack. The endpoint is `POST /vad` (multipart
  audio + optional tuning form fields), reached via the router's `/vad`
  pass-through.
- `topics` — topic-model fit via FastAPI: BERTopic over vectors the caller
  posts. Uses **`docker/Dockerfile.topics.cpu`** and runs `src/topics_server.py`
  (the fit itself is `src/topics_fit.py`); CPU-only. The endpoint is
  `POST /topics/fit` (multipart `meta`, `texts`, `vectors`), reached via the
  router's `/topics/fit` pass-through.
- `faces` — face detection (YuNet) and per-video face grouping (SFace) via
  FastAPI, two OpenCV Zoo ONNX models run through `opencv-python-headless`.
  Uses **`docker/Dockerfile.faces.cpu`** and runs `src/faces_server.py` (the
  clustering is pure NumPy in `src/faces_cluster.py`); CPU-only. Endpoints
  `POST /faces/detect` and `POST /faces/group` (JSON, base64 images), reached
  via the router's pass-throughs of the same paths. See "Faces backend" below.

Each buildable service in `docker/compose.yaml` carries
`image: vllm-service-<svc>:${VLLM_SERVICE_VERSION:-latest}`. A raw `docker
compose -f docker/compose.yaml build` produces `:latest` tags for dev
workflows; `make bundle` exports `VLLM_SERVICE_VERSION=<release-tag>` (the latest
annotated tag — `make bundle-dev` or an off-tag build falls back to
`<date>-<short-sha>`) so the same compose file also produces version-tagged
tarballs for offline shipping.

All backends listen on internal port 8000 and join both `vllm-net` and the
external `inference-net` — the latter so `obs-plane` can reach them by service
name; they are not an app-facing entry point. Only the vLLM backends serve
`/metrics`; the FastAPI wrappers (`clip`, `diarize`, `vad`, `topics`, `faces`)
expose their contract routes and `/health` and nothing else. Apps still reach the stack
exclusively through `router`, which keeps the `vllm-router` alias on
`inference-net` for cross-project consumers.

The router is scraped there too: `"prometheus"` in `litellm_settings.callbacks`
mounts its `/metrics` (without that callback the route does not exist and
returns 404), and `require_auth_for_metrics_endpoint: false` keeps it
unauthenticated like the backends' — the alternative would copy
`OPENAI_API_KEY` into obs-plane's Prometheus config. Router metrics cover the
routing layer specifically (per-model request counts, end-to-end latency
including routing, failures that never reached a backend), which is why they
are worth having alongside the per-engine vLLM metrics.

### Audit log (router callback)

The router writes the federation's data-protection audit log transfer record:
one `ai_call` event per model call (`docs/audit.md` is the reference — routes,
fields, fail-closed table, knobs). The code is `docker/router/router_audit.py`,
a LiteLLM `CustomLogger` mounted read-only at `/opt/router` with the vendored
`audit_event.py` / `audit_runtime.py` (byte-identical to `nos-tromo/.github`
`configs/audit/`; re-vendor, never edit) and the uvicorn log config.
`PYTHONPATH=/opt/router` makes it importable by name:
`LITELLM_WORKER_STARTUP_HOOKS=router_audit:start` opens each worker's chain
after any fork, and `litellm_settings.callbacks` registers
`router_audit.handler`. `/app` must not go on `PYTHONPATH` — the image keeps
LiteLLM's source tree there, which would shadow the installed package.

Design points that are load-bearing, all verified against the pinned
`litellm-non_root:v1.97.0` — re-check them when bumping the router image:

- **Per-request state lives in a `ContextVar`** set by `async_pre_call_hook`;
  the router's tasks inherit it. Not keyed by `litellm_call_id`: rerank and
  transcription get theirs only later, and pass-through bodies must not be
  touched (they are forwarded verbatim).
- **One event, written in the last hook before the result returns:** the proxy
  success hook (chat, text completion, embedding), the deployment success hook
  (rerank, transcription — their handlers run no later hook), the streaming
  iterator hook (the finish and usage chunks are held until the event is
  written), the response-headers hook (pass-through; LiteLLM swallows its
  exceptions, so this path is not fail-closed), the failure hook (errors).
- **Fail closed:** a failed write raises `AuditUnavailable` (503) where the hook
  can still fail the call; any failed write also closes a gate that both
  pre-call hooks enforce (so the router's retries are refused too) until an
  `admin`/`audit.recovered` event records the gap.
- **Facts are read defensively, the write is not:** every fact (headers,
  deployment details, response, stream chunks, pass-through targets
  and revisions) goes through `_read`, so whatever fails while reading it the event is still
  written, marked `incomplete`; any failure of the write itself counts as an
  unwritten event and fails closed.
- **Headers only from what the proxy records:** model-list calls read
  `proxy_server_request.headers`, which LiteLLM builds itself; pass-through
  calls read the response-headers hook's `request_headers` argument, or on
  failure only the Starlette `Headers` LiteLLM puts under
  `litellm_params.proxy_server_request` — a pass-through payload is the
  client's JSON body, which can carry header-shaped fields but never a
  `Headers` object.
- **Identity:** callers share the master key, so the actor is always
  `Actor(None, "service")`.
- **Recipient = deployment:** `model_info.id` in `docker/litellm.config.yaml`
  names the compose service (`chat`, `embed`, `rerank`, `asr`); pass-through
  routes resolve their backend host from `pass_through_endpoints`.
  `model_info.revision` comes from `<MODEL>_REVISION`, the variable the
  backend also loads by; a pass-through backend's revision comes from the
  variable `PASS_THROUGH_REVISIONS` names (`embed-sparse`, `clip`,
  `diarize`), or — checked first — the variable `PASS_THROUGH_ROUTE_REVISIONS`
  names for the route, for a backend that serves a model per route (`faces`:
  `/faces/detect` → `FACE_DETECT_MODEL_REVISION`, `/faces/group` →
  `FACE_EMBED_MODEL_REVISION`), read from the same environment (see "Revision
  pinning" below).
- **stdout is the audit stream:** uvicorn's access log goes to stderr
  (`--log_config`), `LITELLM_LOG` is pinned to `WARNING` (debug prints bodies),
  and the lock is on the router's own tmpfs, not on `media-tmp`.
- **Airgap transfer:** the host needs `docker/router/` beside
  `docker/litellm.config.yaml`; the bind mount refuses to start without it.

### Prefix-cache isolation (router callback)

`docker/router/cache_salt.py` (`cache_salt.handler`, registered after the audit
callback) sets vLLM's `cache_salt` on every `completion`/`text_completion` call,
so callers cannot time each other's cached prompt prefixes
(`docs/architecture.md#prefix-cache-isolation` is the reference;
`eval/tests/test_cache_salt.py` the tests). Load-bearing points, verified
against the pinned `litellm-non_root:v1.97.0`:

- **The partition:** an `X-Cache-Scope` of 64 lowercase hex (`scope:<value>`,
  the apps' per-user pseudonym), else `service`.
  The salt is `HMAC-SHA256(OPENAI_API_KEY, "vllm-cache-salt/v1\0" + partition)`
  as hex. A blank key stops the router at import.
- **Always overwrite:** the hook sets `data["cache_salt"]` and removes any
  `cache_salt` from `extra_body`, so no client chooses its own partition. It
  never logs the scope or writes it to the audit log.
- **The hook must be defined on the class itself:** LiteLLM calls a callback's
  `async_pre_call_hook` only if `vars(cls)` has it (`proxy/utils.py`). It uses
  a returned dict as the request data.
- **Delivery:** LiteLLM passes a body field outside the OpenAI parameters to
  `openai`/`hosted_vllm` deployments in `extra_body` (`utils.py`,
  `add_provider_specific_params_to_optional_params`), and `drop_params` does
  not remove it. Re-check this, and the hook dispatch above, when bumping the
  router image.
- **Only completions** are salted: vLLM does not cache prefixes for the
  encoder-only embed/rerank models or for Whisper, and pass-through bodies are
  forwarded verbatim.

### Dependency overlay

The vLLM base image (`vllm/vllm-openai:v0.30.0`, pinned by digest) ships with
plain vLLM and its full CUDA runtime preinstalled in the system Python prefix.
The Dockerfile adds vLLM's `[audio]` extras (`av`, `scipy`, `soundfile`,
`soxr`, `mistral_common[audio]`) so the `asr` (Whisper) service has what it needs,
plus `orjson` — vLLM picks it up opportunistically for
faster OpenAI-endpoint JSON serialization (falls back to stdlib `json` if
absent, so it's a perf bump rather than a hard requirement).

No lockfile, no `uv`, no `pyproject.toml` — the overlay is one line. If you
add another dependency later and want transitive pinning, that's the moment
to reintroduce a lockfile-driven workflow; for one extras specifier the
ergonomics aren't worth it. The topics, faces and diarize images are the
exceptions: each installs from its own lock (`docker/topics/uv.lock`,
`docker/faces/uv.lock`, `docker/diarize/uv.lock`). Topics needs exact pins for
a fixed-seed fit; diarize needs them because an unpinned `pyannote.audio` 4.x
moves under the image (4.1 removed an API the build smoke test used).

The CPU images that install torch (`asr`, `clip`, `diarize`, `embed`, `gliner`,
`rerank`, `vad`) pin `torch`, and `torchaudio` where they use it, to the torch of
the CUDA images' PyTorch base (2.11.0). Unpinned, a rebuild picked up torch 2.16,
which removed `torch.jit.script` and `torch.jit.load`, and broke the gliner build
and Silero's model load. Dependabot does not read these pins: move them by hand
with the base image. `eval/tests/test_cpu_torch_pins.py` fails when they differ.

### Service startup ordering

`depends_on … condition: service_healthy` chains the backends serially:
`chat → embed → embed-sparse → rerank → clip → asr → diarize → vad → gliner
→ router`. This
is intentional — backends compete for GPU memory at startup, so they are
brought up one at a time. `gliner` is deliberately **last**: it runs on Ray
Serve with `--target-memory-fraction` (a share of whatever GPU memory is still
free when it starts, not a fixed reservation like the vLLM backends'
`--gpu-memory-utilization`), so every other allocator — `asr` and the small
ad-hoc `diarize` footprint included — must be healthy before it comes up, or
it would claim the remaining memory and starve them. `vad` is a CPU service
(no GPU reservation), so its place in the chain is just ordering, not memory
contention. `faces` (CPU, no GPU reservation either) and `topics` sit outside
the chain: `faces` waits only for `volume-permissions`, and the router waits
only for `faces` and `topics` to *start* — a failed topics self-check, or a
cache missing either faces ONNX file (a host upgraded without fetching them),
takes down only that service's routes, never inference. Healthchecks hit `http://localhost:8000/health` (vLLM backends,
`clip`, `diarize`, `vad`, `faces`, and `topics`) and `/health/liveliness`
(router).
`gliner` has no `/health` route: its healthcheck is the same functional probe
the watchdog uses — `POST /gliner` with a one-word payload — so a wedged Ray
Serve deployment reads as unhealthy rather than merely unreachable.
`start_period` is 120s for the backends, 180s for `gliner` and `topics`, 60s
for the router.

Every GPU service runs `restart: unless-stopped`, and `x-cuda-deploy` carries
resources only (Compose v2's `deploy.restart_policy` would override `restart:`).
vLLM exits **0** after an `EngineDeadError` such as a runtime CUDA OOM, so an
`on-failure` policy left a dead `chat` down for good. An automatic restart only
passes vLLM's startup profiling if the card has room for that service's
budget. That is why `diarize` calls `torch.cuda.empty_cache()` after every request
instead of keeping its multi-GiB activation cache on the GPU it shares with `chat`.

### Configuration surface

All tuning is done via `.env` (see `.env.example`). Per-service env vars follow
the pattern `<SERVICE>_<KNOB>` (e.g. `CHAT_GPU_MEMORY_UTILIZATION`,
`EMBED_HF_OVERRIDES`, `NER_ENABLE_FLASHDEBERTA`). Every vLLM entrypoint
(`chat`, `embed`, `embed-sparse`, `rerank`, `asr`) and `gliner` use a shell
builder pattern (`set --
<cmd> …` then conditional `set -- "$@" --flag`) so optional flags are only
passed when the corresponding env var is set — when adding a new optional flag,
follow that same pattern rather than hard-coding it in `command:`. The `gliner`
shell builder invokes `python -m gliner.serve` instead of `vllm serve`, but the
structure is identical.

`CHAT_KV_CACHE_DTYPE` and `CHAT_SPECULATIVE_CONFIG` follow this pattern:
when set they append `--kv-cache-dtype` / `--speculative-config` to the
chat backend, enabling vLLM's FP8 quantized KV cache (~half the KV memory;
chat is the only backend where this matters — embed/rerank are pooling
runners and Whisper's decode is tiny) and speculative decoding (native MTP
drafting on MTP-native checkpoints). Unset means full-precision KV cache
and no speculation, the prior behavior. (K/V scales for fp8 load from the
checkpoint when present, else 1.0 — vLLM removed the startup calibration
flag `--calculate-kv-scales` upstream, so the repo no longer exposes it.)

`OPENAI_API_KEY` serves double duty: it is both the upstream API key passed to
each vLLM `--api-key` and the LiteLLM `master_key` that gates the router.
Compose checks it where it delivers it, in the router's
`environment: OPENAI_API_KEY: ${OPENAI_API_KEY:?…}`: with the key unset or
empty, nothing that loads `docker/compose.yaml` runs (`up`, `build`, `bundle`,
`down`); CI's `env-example` job checks both sides. Keep check and delivery in
one place: a check that reads another value than the router (a separate `x-`
field, say) passes on a shell export while the router boots with no master
key. The CPU-only shapes run no router and never read it.

`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are the default in every
service (compose for most, `docker/router/defaults.env` for the router, the
image for topics) — models are
expected to already be present in the shared `huggingface-cache` volume. To
download a new model, temporarily flip both to `0` (and set `HF_TOKEN` if the
model is gated).

The router reads its model names (`TEXT_MODEL`, `EMBED_MODEL`,
`RERANK_MODEL`, `WHISPER_MODEL`) and the HF flags from `env_file` only, as the
vLLM backends do: `docker/router/defaults.env` (the backends' defaults) first,
then `.env`, which wins. Never give the router one of these through
`environment:` interpolation: that reads the operator's shell before `.env`,
and a shell export would then point the router at a model the backends do not
serve. The master key is the one exception, interpolated for its check; a
differing shell export of it fails closed (401s from the backends) (`docs/configuration.md#shell-precedence` lists the settings
compose does interpolate). `docker/router/` ships to the airgap host as a whole
(deploy's `copy-bundles.sh`), and compose refuses to start without the
defaults file; `.gitignore` excepts it from `*.env*`.

### Switching models

Update the relevant `*_MODEL` variable in `.env` and restart the stack. **No
edits to `docker/litellm.config.yaml` are needed** — model names are resolved
via `os.environ/<VAR>` at startup. Clients must send the exact model ID string
in their request `model` field; `/v1/models` returns the active set. Update the
matching `<MODEL>_REVISION` (`TEXT_MODEL_REVISION`, `EMBED_MODEL_REVISION`,
`RERANK_MODEL_REVISION`, `WHISPER_MODEL_REVISION`) with it: the backend loads
that commit and the audit log reports it as the served revision. A revision
left over from the previous model stops the backend at startup.

`NER_MODEL`, `CLIP_MODEL`, `DIARIZE_MODEL`, `VAD_MODEL`, `FACE_DETECT_MODEL`
and `FACE_EMBED_MODEL` are the exceptions: their servers have no OpenAI-shaped
routes, so they are not declared in `model_list` and do not appear in
`/v1/models`. Clients hit `/gliner`, `/clip/*`, `/diarize`, `/vad`, and
`/faces/*` directly with service-native bodies and never use the `model` field.
Switching one of these vars (with `CLIP_MODEL_REVISION`,
`DIARIZE_MODEL_REVISION` or `FACE_*_MODEL_REVISION` for those that pin, and
`FACE_*_MODEL_FILE` for the faces models) and restarting the matching service
still works. (`VAD_MODEL` is informational —
the `silero-vad` package bundles a single model.)

### Revision pinning

Each launch that can be given a Hub revision loads the commit its
`<MODEL>_REVISION` names (`docs/configuration.md#model-revisions` is the
reference). Load-bearing points:

- **One variable, one source.** The vLLM launches append `--revision` and
  `--tokenizer-revision` from the same variable the router records:
  `model_info.revision` for the model-list deployments, `PASS_THROUGH_REVISIONS`
  in `router_audit.py` for the pinned pass-through backends (`embed-sparse`
  shares `EMBED_MODEL_REVISION`; `clip` and `diarize` have their own), and
  `PASS_THROUGH_ROUTE_REVISIONS` there for the routes of `faces`, one variable
  per model. Router
  and backends both get it from the shared `env_file` — not from
  `environment:` interpolation, which reads the operator's shell first and
  could hand the two different values. `eval/tests/test_revision_pinning.py`
  runs each rendered command under `sh` with a stub `vllm` and reads
  `PASS_THROUGH_REVISIONS` (and `PASS_THROUGH_ROUTE_REVISIONS`) from the
  router's source. It fails when a `vllm serve` service is in neither map, a
  pass-through backend is in neither router map nor in its list of unpinned
  backends, a route-map key is not a configured path, or `faces_server.py`
  loads a route's model by another variable than the route map names.
- **Offline resolution.** With `HF_HUB_OFFLINE=1`, vLLM (0.30) replaces the
  repo id by `snapshot_download(local_files_only=True, revision=…)`, i.e. the
  cache's `snapshots/<commit>`; a missing commit stops startup instead of
  falling back to `refs/main`. `--revision` means nothing for a model id that
  is a local path. In vLLM 0.30 the tokenizer revision follows `--revision`
  anyway; the explicit flag keeps the two together if that default changes.
- **First-party servers** pass `revision=` only when the variable is set
  (`CLIP_MODEL_REVISION`, `RERANK_MODEL_REVISION` in rerank-only,
  `EMBED_MODEL_REVISION` in embed-only incl. `sparse_linear.pt`,
  `DIARIZE_MODEL_REVISION` via `build_pipeline`, which applies it only to the
  env's `DIARIZE_MODEL` and puts it on the id as `<id>@<rev>` for pyannote 3.x;
  `FACE_DETECT_MODEL_REVISION` / `FACE_EMBED_MODEL_REVISION` as
  `hf_hub_download(revision=…)` for each model's one file, blank read as unset
  as the router does).
- **Not pinned:** `gliner` (`gliner.serve` has no revision option; the v2.5
  encoder config also comes from a second repo), `vad` (weights in the
  `silero-vad` wheel), `topics` (no weights), asr-only (openai-whisper
  checkpoints are checksum-pinned by the package, not Hub commits). The
  router's events for `gliner`, `vad` and `topics` carry no revision.

### Rerank-only shape (CPU)

The `rerank-only` compose project runs `src/rerank_server.py` — a small
FastAPI app that loads a Hugging Face cross-encoder
(`AutoModelForSequenceClassification`), tokenizes each (query, document)
pair, takes the seq-classification logit, and sigmoid-normalizes — the
same forward pass FlagEmbedding does internally for bge-reranker-style
models, just without the heavyweight FlagEmbedding dep tree
(`ir-datasets` → `zlib-state`, fails to build on aarch64). Exposes the
same Jina-shape `POST /rerank` contract as the full-stack vLLM `rerank`
service:

```
POST /rerank
{"model": "...", "query": "...", "documents": [...], "top_n": 5}
→
{"id": "rerank-...", "model": "...",
 "results": [{"index": 0, "relevance_score": 0.95}, ...]}
```

Model identity is fixed at container startup via `RERANK_MODEL`
(defaults to `BAAI/bge-reranker-v2-m3`, the same model the GPU stack
uses, so scores match). The request `model` field is accepted but not
enforced — the server always uses the model it loaded at boot.
`RERANK_USE_FP16=true` is honored on hosts that benefit (rare on CPU).

`GET /health` returns `{"status": "ok", "model": "..."}` and is the
healthcheck target. There is no `/-/healthz` (Ray Serve isn't used here).

Smoke-test:

```bash
curl -fsS -X POST http://localhost:${RERANK_HOST_PORT:-8002}/rerank \
  -H 'Content-Type: application/json' \
  -d '{"query": "what is RAG", "documents": ["retrieval augmented generation", "lunch menu"], "top_n": 2}'
```

### CLIP-only shape (CPU)

The `clip-only` compose project runs `src/clip_server.py` — a small
FastAPI app that loads a Hugging Face CLIP model (`CLIPModel` +
`AutoProcessor`), runs the image or text tower, and L2-normalizes the
output. Same forward pass the legacy in-process
`CLIPImageEmbeddingBackend` ran in docint, so existing `_images` Qdrant
collections stay compatible as long as `CLIP_MODEL` matches the
ingestion-time model. Endpoints:

```
POST /clip/embed_image      # multipart `file=<bytes>` OR JSON {"image_b64": ...}
  -> {"embedding": [float, ...], "dimension": int}

POST /clip/embed_text       # JSON {"text": "..."}
  -> {"embedding": [float, ...], "dimension": int}

GET  /clip/dimension        # one-shot fetch for collection compat checks
  -> {"dimension": int}
```

Model identity is fixed at container startup via `CLIP_MODEL` (default
`openai/clip-vit-base-patch32`). The full-stack `clip` service runs
the same file on the same FastAPI surface, and the LiteLLM router
exposes `/clip/embed_image` (multipart), `/clip/embed_text`, and
`/clip/dimension` as pass-throughs.

`GET /health` returns
`{"status": "ok", "model": "...", "dimension": N, "device": "..."}`
and is the healthcheck target.

Smoke-test:

```bash
# text tower
curl -fsS -X POST http://localhost:${CLIP_HOST_PORT:-8003}/clip/embed_text \
  -H 'Content-Type: application/json' \
  -d '{"text": "a photo of a cat"}'

# image tower (multipart)
curl -fsS -X POST http://localhost:${CLIP_HOST_PORT:-8003}/clip/embed_image \
  -F 'file=@/path/to/img.jpg'

# dimension probe
curl -fsS http://localhost:${CLIP_HOST_PORT:-8003}/clip/dimension
```

### Embed-only shape (CPU)

The `embed-only` compose project runs `src/embed_server.py` — a small
FastAPI app that loads `BAAI/bge-m3` with `transformers` directly (not
`FlagEmbedding`, whose `ir-datasets` → `zlib-state` dep tree fails to build
on aarch64) and serves **all three** of the full stack's `embed`-backend
contracts from that one loaded model: each route runs its own XLM-R
forward pass over the shared loaded model; dense takes CLS pooling + L2
normalization, sparse the model's own `sparse_linear.pt` head + ReLU,
with padding positions stripped via the attention mask for the sparse
route, then the BOS/EOS positions dropped the way vLLM's `BOSEOSFilter`
drops them (each sparse row has `len(/tokenize) - 2` entries; the
boundary weights do *not* ReLU to zero, so keeping them would diverge
from the CUDA backend). The win is one model load shared across routes, not one forward
pass — each route still runs its own full forward, and a consumer wanting
both makes two independent HTTP calls.

```
POST /v1/embeddings
{"input": "..." | ["...", ...]}
→
{"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.01, -0.02, ...]}, ...],
 "model": "...", "usage": {"prompt_tokens": int, "total_tokens": int}}

POST /pooling
{"task": "token_classify", "input": ["...", ...]}
→
{"model": "...", "data": [{"index": 0, "data": [0.0, 0.31, ...]}, ...]}

POST /tokenize
{"prompt": "..."}
→
{"count": int, "max_model_len": int, "tokens": [int, ...]}
```

`/v1/embeddings` is OpenAI-compatible dense embeddings (the request's
`model` field is ignored — the container serves exactly one model, and
echoes its configured name back). `/pooling`'s `task` must be
`token_classify` — any other value returns HTTP 400; this server
implements no other pooling task. Model identity is fixed at container
startup via `EMBED_MODEL` (defaults to `BAAI/bge-m3`, the same model and
pooling definition the GPU stack's `embed` backend uses under vLLM's
`BgeM3EmbeddingModel` architecture, so scores are equivalent up to dtype:
this server runs float32, while vLLM's `dtype="auto"` casts bge-m3's
float32 checkpoint to float16, diverging by roughly 1e-3. Parity against
the CUDA stack was verified side-by-side on 2026-08-04 — see
`docs/2026-08-04-embed-parity-checklist.md`, the golden fixtures in
`eval/fixtures/embed_parity/`, and `eval/tests/test_embed_parity.py`,
which re-runs the four comparisons against any live backend);
`EMBED_MAX_LENGTH` (default `8192`) truncates all three routes identically
so `/tokenize`, `/pooling`, and `/v1/embeddings` never disagree on
sequence length.

`EMBED_MAX_BATCH_TOKENS` (default `16384`) bounds one forward pass.
`_encode_batch` pads with `padding=True`, so a batch's real cost is
**rows × longest row**, not the sum of its rows — one 4k-token chunk
among 63 short ones pads all 64 to 4k (~262k tokens). Both batch routes
run their input through `_iter_batches`, the single bounding seam:
`plan_batches` greedily splits the per-text token counts (taken from
`tokenize_ids`, the same seam `/tokenize` reports) into contiguous spans
under that padded budget, and each encoder concatenates its sub-batch
results. Both routes share the one seam deliberately — two copies could
drift, and the symptom of drift is a timeout under load, not a wrong
answer. Order and arity are preserved (one entry per input, in input
order), and a text that alone exceeds the budget gets its own pass
rather than being dropped or split. When adding a fourth batch route,
route it through `_iter_batches` too rather than calling `_encode_batch`
directly.

`GET /health` returns `{"status": "ok", "model": "..."}` and is the
healthcheck target.

Because one container now serves both embedding kinds, a consumer points
its dense embedding base and its sparse base at the same
`http://embed-only:8000` — no separate deployment needed for each. On a
dev host this shape replaces Ollama's `bge-m3` outright: Ollama then
serves chat only, and the model is loaded once (here) instead of twice
(once in Ollama, once in this container).

Smoke-test:

```bash
curl -fsS -X POST http://localhost:${EMBED_HOST_PORT:-8007}/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input": "what is RAG?"}'

curl -fsS -X POST http://localhost:${EMBED_HOST_PORT:-8007}/pooling \
  -H 'Content-Type: application/json' \
  -d '{"task": "token_classify", "input": ["what is RAG?"]}'
```

### Diarization backend (full stack)

The `diarize` service runs `src/diarize_server.py` — a small FastAPI
app around a pyannote speaker-diarization pipeline (pyannote.audio 4.x;
default model `pyannote/speaker-diarization-community-1`). Decoding
lives in `src/diarize_audio.py`, pipeline construction in
`src/diarize_pipeline.py` (`build_pipeline` handles 4.x's renamed auth
kwarg `token=`; the server unwraps 4.x's `DiarizeOutput` via its
`.speaker_diarization` attribute, falling back to the bare `Annotation`
3.x returns). Uploaded
bytes are decoded to 16 kHz mono float32 by piping through `ffmpeg`
(any container ffmpeg can decode), then handed to the pipeline as a
pre-decoded waveform dict; torchaudio file decoding is never used (the
server stubs the backend-probing API torchaudio 2.9+ removed before
importing pyannote). Both Dockerfiles install `pyannote.audio` **4.0.7**
(the release the eval reports were measured on; 4.x is required by the
community-1 checkpoint, and it imports torchcodec instead of torchaudio for
decoding) and the rest of the closure from the lock in `docker/diarize/`
(`pyproject.toml` + `uv.lock`, the topics/faces pattern: `uv export --locked`,
then an install with `--no-deps --require-hashes`). The lock holds every
runtime dependency except the torch stack: `exclude-dependencies` drops torch,
torchaudio and torchcodec, and with them what only torch pulls in (the
`nvidia-*` wheels, triton). Each Dockerfile pins that stack itself, at the
torch of the CUDA base (2.11.0). The lock covers Python 3.11 (the CPU image)
and 3.12 (the CUDA image: the PyTorch base ships Ubuntu 24.04's Python), so a
base-image bump that changes the interpreter needs the lock's
`requires-python` checked. Moving to a newer `pyannote.audio` (4.1 removed
`Audio(mono=...)` and 4.1.x is unevaluated) is a deliberate change of
`docker/diarize/pyproject.toml`, re-evaluated on the labelled set, normally a
Dependabot PR; the build smoke test calls `Audio(sample_rate=16000)`, which
4.0.x and 4.1.x both accept, and `eval/tests/test_diarize_image.py` pins the
install shape.

The CPU image installs `torch==2.11.0`, `torchaudio==2.11.0` and
`torchcodec==0.13.0`, all from the PyTorch CPU index. The CPU image's torchcodec
is not the CUDA image's 0.11.1: the CPU index has no 0.11 or 0.12 wheel for
linux/arm64 (arm64 starts at 0.13, so a dev build on Apple Silicon needs it) and
PyPI's arm64 0.11.1 is a CUDA-13 build that cannot load without
`libnvrtc.so.13`; torchcodec's table lists 0.12 and later for torch >=2.11.
The CUDA image keeps torch from the base
and installs `torchaudio==2.11.0` from the cu128 index (a no-op where the base
ships it) and torchcodec as the `+cpu` build from the PyTorch index, *before*
the lock, which leaves torchcodec out so pyannote's own dependency is never
resolved to a broken wheel: the plain PyPI wheels (0.12+) are CUDA-13 builds
that dlopen `libnvrtc.so.13`, and the `+cu128` build dlopens `libnppicc.so.12`
(NPP) — neither library ships in the pytorch `-runtime` base image. The `+cpu`
build costs nothing: torchcodec's CUDA path is video-only NVDEC decoding, and
this service pre-decodes via ffmpeg, so torchcodec is an import-time formality;
torch itself stays the base image's cu128 build and inference runs on CUDA. 0.11
is the torch-2.11 row of torchcodec's compatibility table — re-pick the pins
when bumping the PyTorch base image (the build smoke test fails on a
mismatch). The old `huggingface_hub<1.0` cap is gone — it was only needed for
the `use_auth_token` alias pyannote 3.x passed (the lock pins `huggingface-hub`
0.36.2, the eval group's version).

Both Dockerfiles also set `ENV PYANNOTE_METRICS_ENABLED=false`. pyannote.audio
4.x sends OpenTelemetry usage spans (pipeline loads, each pipeline run with its
audio duration and speaker counts, model inits) to `otel.pyannote.ai` unless that
variable is false, and the package defaults it to true; the airgap rule (nothing
fetches data, models or telemetry at runtime) makes it off in the image, before
the build smoke test too (`eval/tests/test_diarize_image.py` checks it). After
the lock install the CPU image's build also runs `uv pip check`, so a bump of
the locked packages that needs another torch stack than the pinned one fails the
build instead of installing silently (`--no-deps` does not look). The CUDA image
has no such check: `pip check` covers every package and cannot be scoped to the
lock, and the PyTorch base ships dev tools (`spin` wants `click<8.4`, the lock
has 8.5.1) whose own pins conflict with it; its smoke test is the net there. The containers run `read_only`
with `/tmp` the one writable path, so `MPLCONFIGDIR` and `XDG_CACHE_HOME` point
into `/tmp` (matplotlib, which pyannote imports, and fontconfig otherwise log
"mkdir -p failed" and "No writable cache directories" at every start). Endpoints:

```
POST /diarize               # multipart `file=<bytes>` + optional integer
                            # form fields num_speakers OR min_speakers/
                            # max_speakers (combining both -> 400)
  -> {"segments": [{"start": <float sec>, "end": <float sec>,
      "speaker": "SPEAKER_00"}, ...], "speakers": [...]}

GET  /health
  -> {"status": "ok", "model": "...", "device": "..."}
```

Model identity is fixed at container startup via `DIARIZE_MODEL`
(default `pyannote/speaker-diarization-community-1`; the 3.1 pipeline
still loads on pyannote 4.x if configured). The checkpoints are gated
on the Hugging Face Hub: accept the conditions for the model repo —
for community-1 that's `pyannote/speaker-diarization-community-1` (its
exact gated dependency set is still being confirmed; the
`docs/deployment-shapes.md` runbook also documents the 3.1 procedure,
which needs both
`pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`) —
then run once with `HF_HUB_OFFLINE=0`, `TRANSFORMERS_OFFLINE=0`, and
`HF_TOKEN` set so the weights land in the shared `huggingface-cache`
volume — the compose env points `PYANNOTE_CACHE` there, since pyannote
would otherwise download to `~/.cache/torch/pyannote`, outside the
volume. Consumers (Nextext) do speaker-to-ASR-segment alignment
client-side by maximum overlap, so the service returns raw turns only.
When `DIARIZE_VAD_URL` is set (the full-stack compose default is
`http://vad:8000`; the diarize-only compose hardcodes `http://vad-only:8000`
so a shared `.env`'s full-stack value can't leak in — gating engages when
`vad-only` is co-deployed), the server VAD-gates its output first — turns are
cropped to the Silero `/vad` speech timeline (fail-open;
`DIARIZE_VAD_GATE=off` disables; tuned `DIARIZE_VAD_THRESHOLD=0.4` /
`DIARIZE_VAD_PAD_MS=100`), so music/noise false alarms are dropped
server-side for every consumer.

A `diarize-only` standalone CPU shape (`docker/compose.diarize-only.yaml`,
`make up-diarize-only`) runs the same `src/diarize_server.py` without the
router — built from `Dockerfile.diarize.cpu` (uv-managed Python 3.11, `ffmpeg`,
the pinned CPU torch stack, `pyannote.audio` from the lock), reached directly at
`http://diarize-only:8000/diarize` with no Bearer auth, same posture as the
other `-only` shapes. In the full stack, requests go through the router,
which gates with the master key. Smoke-test (full stack):

```bash
curl -fsS -X POST http://localhost:${ROUTER_HOST_PORT:-9000}/diarize \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -F 'file=@/path/to/recording.mp3' \
  -F 'max_speakers=4'
```

Smoke-test (diarize-only, no auth):

```bash
curl -fsS -X POST http://localhost:${DIARIZE_HOST_PORT:-8004}/diarize \
  -F 'file=@/path/to/recording.mp3' \
  -F 'max_speakers=4'
```

### ASR-only shape (CPU)

The full-stack `asr` service runs Whisper on vLLM (CUDA-only). The `asr-only`
compose project is its CPU counterpart: it runs `src/asr_server.py` — a
small FastAPI app around **openai-whisper** (the reference decoder Nextext also
runs in-process) — and exposes the same OpenAI `POST /v1/audio/transcriptions`
(and `/v1/audio/translations`) contract, so consumers swap backends by base URL
alone. This mirrors how `rerank_server.py` reimplements the forward pass rather
than running vLLM.

`WHISPER_MODEL` (default `openai/whisper-large-v3`) is mapped to the
openai-whisper checkpoint name by stripping the `openai/whisper-` prefix
(→ `large-v3`). `ASR_DEVICE` defaults to `cpu`. Weights are public and download from openai-whisper's CDN
into a subdirectory of the shared `huggingface-cache` volume (not the HF Hub,
so no token). `verbose_json` responses carry per-segment `no_speech_prob` and
the detected `language` — the fields Nextext filters on. The request `model`
field is accepted but ignored (the server uses the model it loaded at boot).
`GET /health` returns `{"status": "ok", "model": "...", "device": "..."}`.

Built from `Dockerfile.asr.cpu` (uv-managed Python 3.11, CPU torch,
`openai-whisper`, `ffmpeg`). Reached at
`http://asr-only:8000/v1/audio/transcriptions` with no Bearer auth. Smoke-test
(use a small model — `large-v3` on CPU is slow):

```bash
curl -fsS -X POST http://localhost:${ASR_HOST_PORT:-8005}/v1/audio/transcriptions \
  -F 'file=@/path/to/recording.mp3' \
  -F 'response_format=verbose_json'
```

### VAD backend (full stack + vad-only)

The `vad` service runs `src/vad_server.py` — a small FastAPI app around
**Silero VAD** (`silero-vad` pip package). It is a CPU service in **both** the
full stack and the standalone `vad-only` shape (Silero gains nothing from
CUDA), so a single `Dockerfile.vad.cpu` (uv-managed Python 3.11, CPU torch +
torchaudio, `silero-vad`, `ffmpeg`) builds both. The `silero-vad` package
bundles its weights, so nothing is downloaded at runtime — airgap-clean out of
the box, unlike the gated diarize weights. Endpoint:

```
POST /vad                   # multipart `file=<bytes>` + optional float/int form
                            # fields threshold, min_speech_duration_ms,
                            # min_silence_duration_ms, speech_pad_ms,
                            # max_speech_duration_s
  -> {"segments": [{"start": <float sec>, "end": <float sec>}, ...],
      "has_speech": <bool>, "sampling_rate": 16000}

GET  /health
  -> {"status": "ok", "model": "...", "device": "..."}
```

Like `/diarize`, the service returns raw speech turns; consumers reduce them
(e.g. to a speech/no-speech gate) client-side. `VAD_MODEL` (default
`silero_vad`) is informational; `VAD_USE_ONNX=true` runs the bundled ONNX graph
instead of the Torch JIT model. In the full stack, requests go through the
router's `/vad` pass-through (master-key gated); the `vad-only` shape is reached
directly at `http://vad-only:8000/vad` with no Bearer auth. Smoke-test (full
stack):

```bash
curl -fsS -X POST http://localhost:${ROUTER_HOST_PORT:-9000}/vad \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -F 'file=@/path/to/recording.mp3'
```

Smoke-test (vad-only, no auth):

```bash
curl -fsS -X POST http://localhost:${VAD_HOST_PORT:-8006}/vad \
  -F 'file=@/path/to/recording.mp3'
```

### Faces backend (full stack + faces-only)

The `faces` service runs `src/faces_server.py` — a small FastAPI app around two
OpenCV Zoo ONNX models run through `opencv-python-headless`: **YuNet**
(`opencv/face_detection_yunet`, file `face_detection_yunet_2023mar.onnx`, MIT)
for detection and **SFace** (`opencv/face_recognition_sface`, file
`face_recognition_sface_2021dec.onnx`, Apache-2.0) for the features that drive
grouping. CPU in **both** the full stack and `faces-only`, so one
`Dockerfile.faces.cpu` (installed from the hash-locked `docker/faces/uv.lock`)
builds both. InsightFace is deliberately not used (non-commercial weights),
nor YOLO-face (AGPL). Endpoints:

```
POST /faces/detect   # JSON {"images": [<base64>, ... at most 8], "min_score": 0.7}
  -> {"results": [{"faces": [{"box": [x, y, w, h], "score", "landmarks": [[x, y] x5]}]}
                  | {"error": "undecodable"}, ...]}     # fractions of the image
POST /faces/group    # JSON {"tracks": [{"samples": [int], "faces": [{"image", "landmarks"}] x<=3}] x<=500}
  -> {"labels": [int, ...]}                             # -1 = no decodable face
GET  /health
  -> {"status": "ok", "detect_model": "...", "embed_model": "..."}
```

Load-bearing points:

- **Embeddings never leave the process.** `/faces/group` returns labels only;
  features are computed, clustered and dropped inside the request, never
  logged, stored or returned, and the server logs counts only. Error messages
  name a field and a rule, never a value (`include_input=False`).
- **JSON, not multipart**, because LiteLLM rebuilds a multipart body from a dict
  keyed by part name (repeated `images` parts would collapse). LiteLLM pops body
  keys named like its own parameters (`all_litellm_params`: `metadata`, `tags`,
  `id`, `timeout`, `headers`, …) and streams on `stream`, so the top-level keys
  are exactly `images`, `min_score`, `tracks`, and the request models use
  `extra="ignore"` (verified against the pinned v1.97.0).
- **Grouping** (`src/faces_cluster.py`, pure NumPy): per track, drop faces
  whose cosine to the track's medoid is < 0.3, average and renormalize; then
  exact average-linkage clustering with cannot-link constraints (tracks that
  share a sample index were on screen together and never merge), merging while
  the best pair is ≥ `FACE_GROUP_THRESHOLD` (0.42; stricter than OpenCV's 0.363
  pair threshold — merging two people is worse than splitting one). Only
  anchors (`"anchor": true`) are clustered; a cluster seen in ≥ 2 samples is a
  person. Weak tracks and anchor clusters seen once then join the person whose
  three closest anchors they match by a mean cosine ≥ `FACE_JOIN_THRESHOLD`
  (0.25), leading the next person by ≥ 0.1, never on screen together; they
  never found or link people, and people never merge at this step. On
  hand-held, hard-cut video every track is one sample long, so blurred and
  profile faces only reach their person this way (SFace scores them well
  below 0.42 against it, but far lower against everyone else).
- **Limits:** ≤ 8 images, ≤ 500 tracks, ≤ 3 faces per track, ≤ 3600 samples
  per track and ≤ 100,000 per request (400); body ≤ 32 MiB by
  `Content-Length` and as read (413); no image decodes (422). A decoded image
  over 3840 × 2160 px or a group crop over 512 px a side is undecodable —
  `OPENCV_IO_MAX_IMAGE_PIXELS` is set in the image and by the server *before*
  `import cv2` (OpenCV reads it once, at load), so OpenCV refuses the canvas
  before allocating it, and the server checks again. Decoding and validation
  run outside `_model_lock`; the lock is held only for the detector and
  recognizer calls, each wait ≤ 30 s. At most `MAX_IN_FLIGHT` (4) `/faces/*`
  requests are admitted at once (`_admission`, taken before the body is read
  and held until the response is built), so a fifth gets 503 unread and at
  most three calls ever wait for the lock. The body read under a slot is timed
  (`_BODY_TIMEOUT_S` 30 s in all, `_RECEIVE_STALL_S` 10 s per read → 408 +
  `Connection: close`), so slow clients cannot hold the slots; a per-request
  120 s deadline is checked in the work loops. Each gives 503 + `Retry-After: 5`. `health` is
  `async def`, so a busy threadpool cannot starve the probe; an OpenCV error
  after decoding costs only that image (`undecodable`) or face (skipped). Images are
  downscaled to ≤ 1280 px, detected at 1× and 0.5×, merged by NMS at IoU 0.4.
  The cannot-link matrix is built from a sample → tracks index, so its cost
  follows the samples sent, not track pairs × set sizes.
- **Weights:** both files from `huggingface-cache`, offline, at
  `FACE_DETECT_MODEL_REVISION` / `FACE_EMBED_MODEL_REVISION` when set; loaded at
  import, so a missing file or commit stops startup. Both Hub repos also hold
  `example_outputs/` with photos of people — transfer only the `.onnx` file and
  `LICENSE` of each (deploy's `fetch-model.sh --file <name> --file LICENSE
  <repo>`, which prints the `Revision:` for `FACE_*_MODEL_REVISION`). A first start with `HF_HUB_OFFLINE=0` does not populate the
  cache: hf-xet writes under `~/.cache/huggingface/xet` on the read-only rootfs.
  **Upgrading a host to this release** needs the two files in `huggingface-cache`
  first; without them only `faces` is down (the router waits only for it to
  start, `docker/compose.yaml`), and `/faces/*` fails.

Unit tests: `eval/tests/test_faces_server.py` (stubbed `cv2` and
`huggingface_hub`, synthetic arrays only) and `eval/tests/test_faces_cluster.py`.
In the full stack, requests go through the router's `/faces/*` pass-throughs
(master-key gated); `faces-only` is reached directly with no Bearer auth.
Smoke-test (faces-only, no auth; any image without faces returns no faces):

```bash
curl -fsS http://localhost:${FACES_HOST_PORT:-8009}/health
curl -fsS -X POST http://localhost:${FACES_HOST_PORT:-8009}/faces/detect \
  -H 'content-type: application/json' \
  -d "{\"images\": [\"$(base64 < /path/to/image.png | tr -d '\n')\"]}"
```
## Environment example

`.env.example` follows deploy's shared format (deploy `docs/runbooks/env-sync.md`, For member authors); check with `python3 -B ../deploy/scripts/check_env_examples.py .`.

## Git & PR Workflow

- Never commit directly to `main`; always branch (`feat/`, `fix/`) and open a PR.
- Never create a NEW PR when an existing PR for the work is open — push additional commits to that branch.
- Release order is strict: bump `version` in `pyproject.toml` -> commit -> tag. Never tag before the version bump.
- Use single, non-compound shell commands for `gh` operations (no `&&` chains); if `gh pr merge` is blocked, fall back to the GitHub MCP merge tool.

## Verification

Before claiming a check is green, run the actual command and paste the output. `git ls-files` does not cover untracked files — use `pre-commit run --all-files`. After opening a PR, confirm CI actually triggered on the latest push before declaring done.

## Communication Style

Keep changes minimal and scoped. Do not add explanatory code comments for trivial or self-evident changes. Do not overwrite existing test files with Write — use Edit to append or modify tests.
