# Connections Agent Replay (local web app)

A private local tool to browse the saved puzzles and watch the LLM agent solve
them, either replaying a run already saved in `reports/`, or running the agent
live against a puzzle you pick.

![The app after a finished solve: all four groups revealed in their NYT colours, the guess log on the right, and the agent's reasoning for the last guess below the board](../docs/assets/app.png)

It has two parts:

- **`server.py`**: a dependency-free Python HTTP API (standard library only)
  that reads puzzles from `data/puzzles/nyt/`, stored solves from `reports/`,
  and can run `connections_rl.llm_solver` on demand.
- **`frontend/`**: a Vite + React + TypeScript single-page app that draws the
  board, animates each guess, and lets you scrub through the solve.

## Run it

Two terminals, both from the repository root.

**1. API** (uses the project venv):

```sh
.venv/bin/python -m webapp.server --port 8000
```

**2. Frontend** (first time installs deps):

```sh
cd webapp/frontend
npm install
npm run dev
```

Open the URL Vite prints (http://localhost:5173). The dev server proxies
`/api` to the Python server on port 8000, so both run as one origin in the
browser.

## Using it

- **Refresh puzzle** picks a random saved puzzle; the dropdown jumps to a
  specific date. The app starts on a random puzzle that has a stored solve.
- **Stored solves** lists every saved run for that puzzle found in `reports/`
  (there are solves for the 141 validation-split puzzles). Click one to load
  its replay.
- **Play / scrub / speed** step through the guesses. Highlighted tiles are the
  current guess; the banner shows Correct / One away / Incorrect; solved groups
  drop in with their real colour and category.
- **Run the agent live** plays the chosen puzzle through the real solver. This
  calls the model API and costs tokens, so it needs the provider's key:
  `ANTHROPIC_API_KEY` or `DEEPSEEK_API_KEY`, in your environment or the repo's
  `.env` (same as the CLI). Only one live run happens at a time.
- **Time limit**: a live run gets 10 minutes, the same time the UI waits.
  After that the run makes no new model calls, its job shows
  `"status": "error"` with `"timed_out": true`, and a new run can start. A
  model call already in flight cannot be cancelled, so it may still finish.

## Who can use the API

The API answers only this machine:

- Every request must have a `Host` header of `localhost`, `127.0.0.1` or
  `[::1]`, on any port. Any other host gets `403`. This blocks DNS rebinding
  (a trick where a website points its own domain name at your machine).
- A POST with an `Origin` header must come from one of those hosts, over http
  or https, for example `http://localhost:5173`. Any other origin, `null`
  included, gets `403`. A POST without an `Origin` header (curl and other
  local tools) is allowed.
- The API sends no CORS headers, and `OPTIONS` gets `405`. Other websites
  cannot read its responses or start a run.
- The server only listens on a loopback address (`--host` defaults to
  `127.0.0.1`). It refuses to start with any other `--host`, because other
  machines could send a fake `Host` header.

The Vite proxy forwards requests with `Host: 127.0.0.1:8000` and the page's
own `Origin`, so the app passes both checks.

## API endpoints

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/api/puzzles` | catalogue (date, NYT #, stored-solve count) |
| GET | `/api/puzzles/{id}` | board (seeded word order) + answer key |
| GET | `/api/puzzles/{id}/solves` | stored solves for that puzzle |
| POST | `/api/puzzles/{id}/run` | start a live run: `202` with a `job_id` to poll |
| GET | `/api/runs/{job_id}` | the run's `status` (`running`, `done` or `error`), its `progress`, and the `result` and `meta` when done |

`{id}` must be a puzzle id from `data/puzzles/nyt/manifest.json`, such as
`nyt-2023-06-12`. Anything else gets `404`.

The board word order reproduces `ConnectionsEnv.reset(seed=7)`, so the grid
matches what the agent saw.

### Run options

The POST body is a JSON object sent with `Content-Type: application/json`.
Leave a key out to use its default. Send `{}` to use every default. An unknown
key gets `400`.

| Key | Allowed values | Default |
| --- | --- | --- |
| `provider` | `deepseek` or `anthropic` | `deepseek` |
| `model` | a model of that provider in the solver's price table, for example `deepseek-chat` or `deepseek-reasoner` | the provider's default model |
| `effort` | `low`, `medium`, `high`, `xhigh` or `max` (DeepSeek ignores it) | `medium` |
| `temperature` | a number from 0 to 1 | the API's default |
| `one_away_hint` | `true` or `false` (a JSON boolean, not a string) | `true` |
| `max_tokens` | a whole number from 1 to 16384 | `2048` |
| `seed` | only `7`, the seed the board uses | `7` |

### Errors

Every error from the routes above is JSON with an `error` message.

| Status | When |
| --- | --- |
| `400` | a missing, repeated or non-numeric `Content-Length`; a body that is not a UTF-8 JSON object; or a bad option (the message names it) |
| `403` | a `Host` that is not a loopback host, or a POST from another website's `Origin` |
| `404` | an unknown path, a puzzle id that is not in the manifest, or an unknown run |
| `405` | an `OPTIONS` request |
| `408` | the body stopped arriving for 10 seconds |
| `409` | a live run is already going. The body also holds that run's id: `{"error": "an agent run is already in progress", "job_id": "..."}` |
| `413` | a body over 16 KB (16384 bytes) |
| `415` | a POST without `Content-Type: application/json` |
| `500` | an unexpected server error. The body says only `internal server error`. The server log has the error type and stack trace, but not the error message |

A live run that fails shows `"status": "error"` on its job. A missing API key
adds `"needs_api_key": true`. Any other failure gives a short message; the
server log has the details.
