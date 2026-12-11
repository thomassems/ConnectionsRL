"""A small dependency-free HTTP API for the Connections replay web app.

It serves three things to the React frontend:

* the catalogue of saved puzzles (from ``data/puzzles/nyt/manifest.json``),
* a single puzzle's board and answer key (this is a private local tool, so
  exposing the key is fine; the frontend needs it to colour solved groups), and
* the agent's attempts: any *stored* solves found in ``reports/*.json`` and,
  on demand, a *live* run of the LLM solver against a chosen puzzle.

The server uses only the standard library so it adds no project dependencies.
A live run additionally needs the optional ``anthropic`` package and an API
key (``ANTHROPIC_API_KEY`` or ``DEEPSEEK_API_KEY``, read from the environment
or a local ``.env`` file); stored solves and browsing work without either.

Only this machine can use the API. Every request must name ``localhost``,
``127.0.0.1`` or ``[::1]`` in its Host header, which blocks DNS rebinding. A
POST that carries an Origin header must come from one of those hosts too, so
other websites cannot start a paid run. There are no CORS headers.

Run it from the repository root so ``connections_rl`` imports resolve::

    .venv/bin/python -m webapp.server --port 8000

Then start the Vite dev server in ``webapp/frontend`` (``npm run dev``); its
proxy forwards ``/api`` here.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import random
import re
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from email.message import Message
from functools import lru_cache, partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypeGuard
from urllib.parse import urlsplit

from connections_rl.llm_solver import (
    _MODEL_PRICES,
    PROVIDERS,
    AnthropicChat,
    ChatModel,
    Completion,
    LLMSolver,
    estimate_cost,
    load_env_file,
    play_puzzle,
)
from connections_rl.puzzle import load_puzzle

REPO_ROOT = Path(__file__).resolve().parent.parent
PUZZLE_DIR = REPO_ROOT / "data" / "puzzles" / "nyt"
MANIFEST = PUZZLE_DIR / "manifest.json"
REPORTS_DIR = REPO_ROOT / "reports"
# Live runs triggered from the UI are saved here so they persist and show up
# in a puzzle's stored-solve list, kept apart from the curated benchmark reports.
LIVE_DIR = REPORTS_DIR / "live"
ENV_FILE = REPO_ROOT / ".env"
# The board view always uses this seed, so live runs use it too.
DEFAULT_SEED = 7

MAX_BODY_BYTES = 16 * 1024
# The UI gives up polling after 10 minutes; the server stops the run then too.
RUN_TIME_LIMIT_SECONDS = 10 * 60
MAX_JOBS = 50


# --------------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Response:
    """An HTTP status and JSON payload, ready to send."""

    status: int
    payload: Mapping[str, object]
    headers: tuple[tuple[str, str], ...] = ()


def error_response(status: int, message: str) -> Response:
    return Response(status, {"error": message})


NOT_FOUND = error_response(404, "not found")
PUZZLE_NOT_FOUND = error_response(404, "puzzle not found")
HOST_REFUSED = error_response(403, "this API only answers requests addressed to localhost")
ORIGIN_REFUSED = error_response(403, "requests from other websites are not allowed")
METHOD_NOT_ALLOWED = Response(405, {"error": "method not allowed"}, (("Allow", "GET, POST"),))
INTERNAL_ERROR = error_response(500, "internal server error")


# --------------------------------------------------------------------------- #
# Request checks
# --------------------------------------------------------------------------- #
# A loopback host name with an optional port, as in a Host header.
_LOOPBACK_AUTHORITY = re.compile(
    r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", re.IGNORECASE
)


def is_allowed_host(host: str | None) -> bool:
    """True if a Host header names a loopback host, on any port."""
    return host is not None and _LOOPBACK_AUTHORITY.fullmatch(host) is not None


def is_allowed_origin(origin: str | None) -> bool:
    """True for no Origin (curl and other local tools) or a loopback http(s) Origin."""
    if origin is None:
        return True
    scheme, separator, authority = origin.partition("://")
    return (
        separator == "://"
        and scheme.lower() in ("http", "https")
        and is_allowed_host(authority)
    )


def is_json_content_type(value: str | None) -> bool:
    """True for application/json, with or without parameters such as charset."""
    return value is not None and value.split(";", 1)[0].strip().lower() == "application/json"


def header_value(headers: Message, name: str) -> str | None:
    """Return a header, with repeats joined the way HTTP combines them.

    A repeated Host or Origin then fails its check instead of letting the
    first copy win.
    """
    values = headers.get_all(name)
    return None if values is None else ", ".join(values)


def check_post_headers(headers: Message) -> Response | None:
    """Refuse a POST from another website or without a JSON body."""
    if not is_allowed_origin(header_value(headers, "Origin")):
        return ORIGIN_REFUSED
    if not is_json_content_type(header_value(headers, "Content-Type")):
        return error_response(415, "send the options as Content-Type: application/json")
    return None


def parse_content_length(values: list[str]) -> int | Response:
    """Read the body size from the request's Content-Length header values."""
    if len(values) != 1:
        return error_response(400, "send exactly one Content-Length header")
    value = values[0]
    if not (value.isascii() and value.isdigit()):
        return error_response(400, "Content-Length must be a whole number of bytes")
    too_large = error_response(413, f"the body must be at most {MAX_BODY_BYTES} bytes")
    try:
        length = int(value)
    except ValueError:  # more digits than int() converts: far over the limit
        return too_large
    return too_large if length > MAX_BODY_BYTES else length


def parse_json_object(raw: bytes) -> dict[str, object] | Response:
    try:
        data = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return error_response(400, "the body must be UTF-8")
    except (ValueError, RecursionError):
        return error_response(400, "the body must be valid JSON")
    if not isinstance(data, dict):
        return error_response(400, "the body must be a JSON object")
    return data


def read_json_body(headers: Message, read: Callable[[int], bytes]) -> dict[str, object] | Response:
    """Read and check a request body; ``read`` takes a byte count."""
    length = parse_content_length(headers.get_all("Content-Length") or [])
    if isinstance(length, Response):
        return length
    try:
        raw = read(length)
    except TimeoutError:
        return error_response(408, "the body did not arrive in time")
    if len(raw) != length:
        return error_response(400, "the body is shorter than its Content-Length")
    return parse_json_object(raw)


# --------------------------------------------------------------------------- #
# Live-run options
# --------------------------------------------------------------------------- #
DEFAULT_PROVIDER = "deepseek"
DEFAULT_EFFORT = "medium"
DEFAULT_MAX_TOKENS = 2048
MAX_TOKENS_LIMIT = 16384
# The CLI's --effort choices in connections_rl/llm_solver.py.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


def _models_for(provider: str) -> frozenset[str]:
    """The provider's default model plus the priced models of its family.

    A model's family is the part of its name before the first "-", such as
    "claude" or "deepseek". The prices come from the solver's price table.
    """
    default = str(PROVIDERS[provider]["default_model"])
    family = default.split("-", 1)[0]
    priced = {model for model in _MODEL_PRICES if model.split("-", 1)[0] == family}
    return frozenset({default, *priced})


MODELS_BY_PROVIDER = {provider: _models_for(provider) for provider in PROVIDERS}


@dataclass(frozen=True)
class RunOptions:
    """The checked settings for one live run; they mirror the CLI flags."""

    provider: str
    model: str
    effort: str | None
    temperature: float | None
    one_away_hint: bool
    max_tokens: int
    seed: int


RUN_OPTION_KEYS = frozenset(option.name for option in fields(RunOptions))


@dataclass(frozen=True)
class OptionsError:
    message: str


def parse_run_options(raw: Mapping[str, object]) -> RunOptions | OptionsError:
    """Check a run request's options. Leave a key out to use its default."""
    unknown = sorted(set(raw) - RUN_OPTION_KEYS)
    if unknown:
        allowed = ", ".join(sorted(RUN_OPTION_KEYS))
        return OptionsError(f"unknown option {unknown[0]!r}; allowed options: {allowed}")
    provider = _parse_provider(raw)
    if isinstance(provider, OptionsError):
        return provider
    model = _parse_model(raw, provider)
    if isinstance(model, OptionsError):
        return model
    effort = _parse_effort(raw, provider)
    if isinstance(effort, OptionsError):
        return effort
    temperature = _parse_temperature(raw)
    if isinstance(temperature, OptionsError):
        return temperature
    one_away_hint = _parse_one_away_hint(raw)
    if isinstance(one_away_hint, OptionsError):
        return one_away_hint
    max_tokens = _parse_max_tokens(raw)
    if isinstance(max_tokens, OptionsError):
        return max_tokens
    seed = _parse_seed(raw)
    if isinstance(seed, OptionsError):
        return seed
    return RunOptions(provider, model, effort, temperature, one_away_hint, max_tokens, seed)


def _is_int(value: object) -> TypeGuard[int]:
    """True for a JSON integer. Python counts bool as int, so exclude it."""
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_provider(raw: Mapping[str, object]) -> str | OptionsError:
    value = raw.get("provider", DEFAULT_PROVIDER)
    if isinstance(value, str) and value in PROVIDERS:
        return value
    return OptionsError(f"provider must be one of: {', '.join(sorted(PROVIDERS))}")


def _parse_model(raw: Mapping[str, object], provider: str) -> str | OptionsError:
    allowed = MODELS_BY_PROVIDER[provider]
    value = raw.get("model", PROVIDERS[provider]["default_model"])
    if isinstance(value, str) and value in allowed:
        return value
    return OptionsError(f"model for {provider} must be one of: {', '.join(sorted(allowed))}")


def _parse_effort(raw: Mapping[str, object], provider: str) -> str | None | OptionsError:
    value = raw.get("effort", DEFAULT_EFFORT)
    if not (isinstance(value, str) and value in EFFORT_LEVELS):
        return OptionsError(f"effort must be one of: {', '.join(EFFORT_LEVELS)}")
    # Like the CLI, a provider without effort support ignores it.
    return value if PROVIDERS[provider]["supports_effort"] else None


def _parse_temperature(raw: Mapping[str, object]) -> float | None | OptionsError:
    if "temperature" not in raw:
        return None  # use the API's default
    value = raw["temperature"]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1:
        return float(value)
    return OptionsError("temperature must be a number from 0 to 1")


def _parse_one_away_hint(raw: Mapping[str, object]) -> bool | OptionsError:
    value = raw.get("one_away_hint", True)
    if isinstance(value, bool):
        return value
    return OptionsError("one_away_hint must be true or false")


def _parse_max_tokens(raw: Mapping[str, object]) -> int | OptionsError:
    value = raw.get("max_tokens", DEFAULT_MAX_TOKENS)
    if _is_int(value) and 1 <= value <= MAX_TOKENS_LIMIT:
        return value
    return OptionsError(f"max_tokens must be a whole number from 1 to {MAX_TOKENS_LIMIT}")


def _parse_seed(raw: Mapping[str, object]) -> int | OptionsError:
    value = raw.get("seed", DEFAULT_SEED)
    if _is_int(value) and value == DEFAULT_SEED:
        return value
    return OptionsError(f"seed must be {DEFAULT_SEED}, the seed the board uses")


# --------------------------------------------------------------------------- #
# Puzzle catalogue and boards
# --------------------------------------------------------------------------- #
def board_order(puzzle, seed: int) -> list[str]:
    """Return the 16 words in the same shuffled order the environment uses.

    ``ConnectionsEnv.reset`` seeds ``random.Random(seed)`` and shuffles the
    flattened word list, so reproducing it here lines the displayed grid up
    with what the agent saw for that seed.
    """
    words = [word for group in puzzle.groups for word in group.words]
    random.Random(seed).shuffle(words)
    return words


def puzzle_payload(puzzle_id: str, path: Path, seed: int) -> dict:
    puzzle = load_puzzle(path)
    entry = _manifest_index().get(puzzle_id, {})
    return {
        "puzzle_id": puzzle.puzzle_id,
        "date": entry.get("date"),
        "nyt_id": entry.get("nyt_id"),
        "seed": seed,
        "board": board_order(puzzle, seed),
        "groups": [
            {"title": group.title, "color": group.color, "words": list(group.words)}
            for group in puzzle.groups
        ],
    }


@lru_cache(maxsize=1)
def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _manifest_index() -> dict[str, dict]:
    index: dict[str, dict] = {}
    for entry in _manifest().get("puzzles", []):
        puzzle_id = f"nyt-{entry['date']}"
        index[puzzle_id] = {**entry, "puzzle_id": puzzle_id}
    return index


def is_known_puzzle(puzzle_id: str) -> bool:
    """True only for ids listed in the manifest."""
    return puzzle_id in _manifest_index()


def known_puzzle_file(puzzle_id: str) -> Path | None:
    """Return the puzzle file for a manifest id, or None if there is none.

    Only manifest ids ever become a file path, so a request cannot point the
    server at another file.
    """
    if not is_known_puzzle(puzzle_id):
        return None
    path = PUZZLE_DIR / f"{puzzle_id}.json"
    return path if path.exists() else None


def catalogue() -> list[dict]:
    """Every saved puzzle, newest first, flagged if a stored solve exists."""
    stored = _stored_index()
    items = []
    for puzzle_id, entry in _manifest_index().items():
        if known_puzzle_file(puzzle_id) is None:
            continue
        items.append({
            "puzzle_id": puzzle_id,
            "date": entry.get("date"),
            "nyt_id": entry.get("nyt_id"),
            "stored_solves": len(stored.get(puzzle_id, [])),
        })
    items.sort(key=lambda item: item["date"] or "", reverse=True)
    return items


# --------------------------------------------------------------------------- #
# Stored solves from reports/
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StoredSolve:
    source: str
    provider: str | None
    model: str | None
    effort: str | None
    one_away_hint: bool | None
    seed: int | None
    result: dict
    temperature: float | None = None
    live: bool = False

    def meta(self, index: int) -> dict:
        label = self.model or self.source
        if self.live:
            label += " · live"
        if self.temperature is not None:
            label += f" · temp {self.temperature:g}"
        if self.one_away_hint is not None:
            label += " · hint on" if self.one_away_hint else " · hint off"
        return {
            "id": f"{self.source}#{index}",
            "label": label,
            "source": self.source,
            "provider": self.provider,
            "model": self.model,
            "effort": self.effort,
            "temperature": self.temperature,
            "one_away_hint": self.one_away_hint,
            "seed": self.seed,
            "live": self.live,
            "status": self.result.get("status"),
            "groups_solved": self.result.get("groups_solved"),
            "mistakes": self.result.get("mistakes"),
            "turns": self.result.get("turns"),
        }


def _report_paths() -> list[Path]:
    """Curated reports first, then saved live runs."""
    paths = sorted(REPORTS_DIR.glob("*.json")) if REPORTS_DIR.exists() else []
    if LIVE_DIR.exists():
        paths += sorted(LIVE_DIR.glob("*.json"))
    return paths


@lru_cache(maxsize=1)
def _stored_index() -> dict[str, list[StoredSolve]]:
    """Map each puzzle_id to the solves found across all LLM reports."""
    index: dict[str, list[StoredSolve]] = {}
    for path in _report_paths():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(report, dict) or report.get("agent") != "llm":
            continue
        results = report.get("results")
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, dict) or "puzzle_id" not in result:
                continue
            solve = StoredSolve(
                source=path.stem,
                provider=report.get("provider"),
                model=report.get("model"),
                effort=report.get("effort"),
                one_away_hint=report.get("one_away_hint"),
                seed=report.get("seed"),
                temperature=report.get("temperature"),
                live=report.get("source_kind") == "live",
                result=result,
            )
            index.setdefault(result["puzzle_id"], []).append(solve)
    return index


def stored_solves(puzzle_id: str) -> list[dict]:
    solves = _stored_index().get(puzzle_id, [])
    return [
        {**solve.meta(index), "result": solve.result}
        for index, solve in enumerate(solves)
    ]


# --------------------------------------------------------------------------- #
# Live-run jobs
# --------------------------------------------------------------------------- #
# Live runs execute in a background thread so the HTTP request returns at once;
# the UI polls the job for the result. This avoids a minutes-long request being
# dropped by the dev proxy before the (slow) reasoner finishes.
RUN_FAILED: Mapping[str, object] = {
    "status": "error", "error": "the run failed; see the server log",
}


@dataclass(frozen=True)
class Started:
    job_id: str


@dataclass(frozen=True)
class Busy:
    job_id: str  # the run already in progress


class RunRegistry:
    """Live-run jobs: one run at a time, each with a time limit.

    Running the solver takes minutes and costs money, so only one run may be
    active. A run that passes its time limit is marked timed out the next time
    anything uses the registry. That frees the slot even when the run's model
    call hangs. Only the newest ``max_jobs`` jobs are kept.
    """

    def __init__(
        self,
        time_limit: float,
        clock: Callable[[], float] = time.monotonic,
        max_jobs: int = MAX_JOBS,
    ) -> None:
        self._time_limit = time_limit
        self._clock = clock
        self._max_jobs = max_jobs
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, object]] = {}
        self._active: str | None = None
        self._deadline = 0.0

    def claim(self) -> Started | Busy:
        """Start a job if no run is active."""
        with self._lock:
            self._expire_overdue()
            if self._active is not None:
                return Busy(self._active)
            self._evict_oldest()
            job_id = uuid.uuid4().hex
            self._jobs[job_id] = {"status": "running", "progress": {"guesses": 0, "solved": 0}}
            self._active = job_id
            self._deadline = self._clock() + self._time_limit
            return Started(job_id)

    def is_running(self, job_id: str) -> bool:
        """True while the job is active and inside its time limit."""
        with self._lock:
            self._expire_overdue()
            return job_id == self._active

    def record_progress(self, job_id: str, guesses: int, solved: int) -> None:
        with self._lock:
            if job_id == self._active:
                self._jobs[job_id]["progress"] = {"guesses": guesses, "solved": solved}

    def finish(self, job_id: str, outcome: Mapping[str, object]) -> None:
        """Record how the active run ended and free the slot.

        A run that already timed out keeps that status.
        """
        with self._lock:
            if job_id != self._active:
                return
            self._jobs[job_id].update(outcome)
            self._active = None

    def view(self, job_id: str) -> dict[str, object] | None:
        with self._lock:
            self._expire_overdue()
            job = self._jobs.get(job_id)
            return None if job is None else dict(job)

    def _expire_overdue(self) -> None:
        if self._active is not None and self._clock() >= self._deadline:
            self._jobs[self._active].update({
                "status": "error",
                "timed_out": True,
                "error": f"the run passed the {self._time_limit:g} second time limit "
                         "and was stopped",
            })
            self._active = None

    def _evict_oldest(self) -> None:
        # Runs only while no job is active, so every stored job is finished.
        while self._jobs and len(self._jobs) >= self._max_jobs:
            del self._jobs[next(iter(self._jobs))]


_runs = RunRegistry(RUN_TIME_LIMIT_SECONDS)


class RunStopped(Exception):
    """Raised instead of a model call once a run must stop."""


@dataclass(frozen=True)
class StoppableChat:
    """A chat model that makes no new call once its run must stop.

    A call already in flight cannot be cancelled, so it may still finish.
    """

    chat: ChatModel
    keep_going: Callable[[], bool]

    def complete(self, system: str, messages: list[dict]) -> Completion:
        if not self.keep_going():
            raise RunStopped
        return self.chat.complete(system, messages)


def start_live_run(
    registry: RunRegistry, puzzle_id: str, puzzle_path: Path, options: RunOptions
) -> Started | Busy:
    """Claim the run slot and play the puzzle in a background thread."""
    claim = registry.claim()
    if isinstance(claim, Busy):
        return claim
    worker = threading.Thread(
        target=_run_job,
        args=(registry, claim.job_id, puzzle_id, puzzle_path, options),
        name=f"live-run-{claim.job_id}",
        daemon=True,
    )
    try:
        worker.start()
    except BaseException:
        registry.finish(claim.job_id, RUN_FAILED)
        raise
    return claim


def _run_job(
    registry: RunRegistry, job_id: str, puzzle_id: str, puzzle_path: Path, options: RunOptions
) -> None:
    """Play one live run and record how it ended. Runs in a worker thread."""
    outcome = RUN_FAILED
    try:
        outcome = _live_run_outcome(registry, job_id, puzzle_id, puzzle_path, options)
    except RunStopped:
        pass  # the registry has already marked the job timed out
    except Exception as exc:
        log_internal_error("live run", exc)
    finally:
        registry.finish(job_id, outcome)


def _live_run_outcome(
    registry: RunRegistry, job_id: str, puzzle_id: str, puzzle_path: Path, options: RunOptions
) -> Mapping[str, object]:
    api_key = read_api_key(options.provider)
    if api_key is None:
        env_name = PROVIDERS[options.provider]["api_key_env"]
        return {
            "status": "error",
            "needs_api_key": True,
            "error": f"set {env_name} (in the environment or .env) "
                     f"to run the {options.provider} agent",
        }
    chat = StoppableChat(build_chat(options, api_key), partial(registry.is_running, job_id))
    on_progress = partial(registry.record_progress, job_id)
    solve = run_live(puzzle_id, puzzle_path, options, chat, job_id, on_progress)
    return {"status": "done", **solve}


def log_internal_error(context: str, exc: BaseException) -> None:
    """Log an internal error's type and stack trace, but not its message.

    A message can carry a provider's response body or other secrets.
    """
    stack = "".join(traceback.format_tb(exc.__traceback__))
    print(f"[api] internal error in {context}: {type(exc).__name__}\n{stack}",
          end="", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Playing a live run
# --------------------------------------------------------------------------- #
def read_api_key(provider: str) -> str | None:
    """Return the provider's API key from the environment or ENV_FILE."""
    load_env_file(ENV_FILE)
    return os.environ.get(str(PROVIDERS[provider]["api_key_env"])) or None


def build_chat(options: RunOptions, api_key: str) -> ChatModel:
    """Build the real model client. Tests replace this function."""
    base_url = PROVIDERS[options.provider]["base_url"]
    return AnthropicChat(
        model=options.model,
        max_tokens=options.max_tokens,
        effort=options.effort,
        temperature=options.temperature,
        base_url=base_url if isinstance(base_url, str) else None,
        api_key=api_key,
    )


def run_live(
    puzzle_id: str,
    puzzle_path: Path,
    options: RunOptions,
    chat: ChatModel,
    run_id: str,
    on_progress: Callable[[int, int], None],
) -> dict:
    """Play one puzzle with the LLM solver, save it, and return the solve.

    The finished run is saved so it joins the puzzle's stored solves; the
    return value matches a ``stored_solves`` entry (so the UI can select it
    from the refreshed list).
    """
    solver = LLMSolver(chat, one_away_hint=options.one_away_hint)
    result = play_puzzle(puzzle_path, solver, options.seed, on_guess=on_progress)
    report = live_report(options, solver, result)
    stem = save_live_run(puzzle_id, run_id, report)
    _stored_index.cache_clear()  # so the new run appears in stored solves
    return _saved_solve(puzzle_id, stem, report, result)


def live_report(options: RunOptions, solver: LLMSolver, result: dict) -> dict:
    """Shape a live run like the curated reports so ``_stored_index`` reads it."""
    return {
        "agent": "llm",
        "provider": options.provider,
        "model": options.model,
        "effort": options.effort,
        "temperature": options.temperature,
        "one_away_hint": options.one_away_hint,
        "seed": options.seed,
        "source_kind": "live",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_tokens": solver.input_tokens,
        "output_tokens": solver.output_tokens,
        "estimated_cost_usd": estimate_cost(
            options.model, solver.input_tokens, solver.output_tokens
        ),
        "results": [result],
    }


def save_live_run(puzzle_id: str, run_id: str, report: dict) -> str:
    """Write one live run as its own report and return its file stem.

    The name holds a microsecond timestamp and the start of the run id, and
    the file is created exclusively, so a save never overwrites another run.
    """
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{puzzle_id}-live-{datetime.now():%Y%m%d-%H%M%S-%f}-{run_id[:8]}"
    with (LIVE_DIR / f"{stem}.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    return stem


def _saved_solve(puzzle_id: str, stem: str, report: dict, result: dict) -> dict:
    """Return the saved run as a stored solve, with cost and token extras."""
    for entry in stored_solves(puzzle_id):
        if entry["source"] == stem:
            saved_result = entry.pop("result")
            entry.update({
                "input_tokens": report["input_tokens"],
                "output_tokens": report["output_tokens"],
                "estimated_cost_usd": report["estimated_cost_usd"],
            })
            return {"result": saved_result, "meta": entry}
    # Fallback: should not happen, but never fail the request over it.
    return {"result": result, "meta": {"id": f"{stem}#0", "label": f"{report['model']} · live"}}


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
_PUZZLE_ROUTE = re.compile(r"/api/puzzles/(?P<puzzle_id>[^/]+)")
_SOLVES_ROUTE = re.compile(r"/api/puzzles/(?P<puzzle_id>[^/]+)/solves")
_RUN_ROUTE = re.compile(r"/api/puzzles/(?P<puzzle_id>[^/]+)/run")
_JOB_ROUTE = re.compile(r"/api/runs/(?P<job_id>[^/]+)")


def get_response(path: str) -> Response:
    if path == "/api/health":
        return Response(200, {"ok": True})
    if path == "/api/puzzles":
        return Response(200, {"puzzles": catalogue()})
    if match := _JOB_ROUTE.fullmatch(path):
        view = _runs.view(match["job_id"])
        return error_response(404, "unknown run") if view is None else Response(200, view)
    if match := _SOLVES_ROUTE.fullmatch(path):
        if not is_known_puzzle(match["puzzle_id"]):
            return PUZZLE_NOT_FOUND
        return Response(200, {"solves": stored_solves(match["puzzle_id"])})
    if match := _PUZZLE_ROUTE.fullmatch(path):
        puzzle_path = known_puzzle_file(match["puzzle_id"])
        if puzzle_path is None:
            return PUZZLE_NOT_FOUND
        return Response(200, puzzle_payload(match["puzzle_id"], puzzle_path, DEFAULT_SEED))
    return NOT_FOUND


def post_response(path: str, headers: Message, read: Callable[[int], bytes]) -> Response:
    """Check a run request in order; ``read`` reads that many body bytes."""
    match = _RUN_ROUTE.fullmatch(path)
    if match is None:
        return NOT_FOUND
    rejection = check_post_headers(headers)
    if rejection is not None:
        return rejection
    body = read_json_body(headers, read)
    if isinstance(body, Response):
        return body
    return run_response(match["puzzle_id"], body)


def run_response(puzzle_id: str, body: Mapping[str, object]) -> Response:
    """Start a live run once the puzzle and options are valid."""
    puzzle_path = known_puzzle_file(puzzle_id)
    if puzzle_path is None:
        return PUZZLE_NOT_FOUND
    options = parse_run_options(body)
    if isinstance(options, OptionsError):
        return error_response(400, options.message)
    claim = start_live_run(_runs, puzzle_id, puzzle_path, options)
    if isinstance(claim, Busy):
        return Response(409, {"error": "an agent run is already in progress",
                              "job_id": claim.job_id})
    # 202 Accepted: the run is underway; poll GET /api/runs/{job_id}.
    return Response(202, {"job_id": claim.job_id, "status": "running"})


# --------------------------------------------------------------------------- #
# HTTP plumbing
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "ConnectionsReplay/1.0"
    # Seconds to wait on a slow client, so a stalled request cannot hold a thread.
    timeout = 10

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._respond(get_response)

    def do_POST(self) -> None:  # noqa: N802
        self._respond(lambda path: post_response(path, self.headers, self.rfile.read))

    def do_OPTIONS(self) -> None:  # noqa: N802
        # No CORS: refuse preflights so a browser never allows a cross-site call.
        self._respond(lambda path: METHOD_NOT_ALLOWED)

    def _respond(self, route: Callable[[str], Response]) -> None:
        """Check the Host, run the route, and send its response.

        An unexpected error becomes a generic 500; its details stay in the log.
        """
        try:
            if is_allowed_host(header_value(self.headers, "Host")):
                response = route(urlsplit(self.path).path)
            else:
                response = HOST_REFUSED
        except Exception as exc:
            log_internal_error(self.command, exc)
            response = INTERNAL_ERROR
        self._send(response)

    def _send(self, response: Response) -> None:
        body = json.dumps(response.payload).encode("utf-8")
        self.send_response(response.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in response.headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        # Quieter than the default; one concise line per request.
        print(f"[api] {self.address_string()} {fmt % args}")


def is_loopback_address(host: str) -> bool:
    """True for a bind address that only this machine can reach."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    # The Host and Origin checks stop browsers, not other machines, so never
    # listen where other machines can connect.
    if not is_loopback_address(args.host):
        parser.error(f"--host must be a loopback address such as 127.0.0.1, not {args.host!r}")

    # Fail fast with a clear message if run from the wrong directory.
    if not MANIFEST.exists():
        parser.error(f"manifest not found at {MANIFEST}; run from the repo root")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    stored = sum(len(v) for v in _stored_index().values())
    print(
        f"Connections replay API on http://{args.host}:{args.port}\n"
        f"  {len(catalogue())} puzzles, {stored} stored solves indexed\n"
        f"  frontend: cd webapp/frontend && npm install && npm run dev"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
