"""Tests for the replay web app's HTTP API (webapp/server.py).

Every test runs against temporary puzzle, report and live-run folders, never
the real data or reports. Live runs use fake chat models: the environment is
cleared to a fake key, the .env path points at a missing file, and the real
client class is replaced by a mock that fails the test if it is ever built.
"""

from __future__ import annotations

import contextlib
import email.message
import http.client
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from connections_rl.llm_solver import Completion
from webapp import server

FIXTURE_DATE = "2030-01-01"
FIXTURE_ID = f"nyt-{FIXTURE_DATE}"
MISSING_FILE_ID = "nyt-2030-01-02"  # in the manifest, but no puzzle file
OFF_MANIFEST_ID = "nyt-2030-01-03"  # puzzle file on disk, not in the manifest
FIXTURE_GROUPS = [
    {"title": "FRUIT", "color": "yellow", "words": ["APPLE", "PEAR", "PLUM", "FIG"]},
    {"title": "TOOLS", "color": "green", "words": ["HAMMER", "SAW", "DRILL", "WRENCH"]},
    {"title": "COLOURS", "color": "blue", "words": ["RED", "TEAL", "CYAN", "NAVY"]},
    {"title": "PLANETS", "color": "purple", "words": ["MARS", "VENUS", "EARTH", "SATURN"]},
]
FAKE_KEY = "test-key-not-real"
SECRET = "provider-body sk-ant-secret-should-never-leak"
VITE_ORIGIN = "http://localhost:5173"

# The exact bodies webapp/frontend/src/components/SolvePanel.tsx sends.
FRONTEND_CHAT_BODY = {
    "provider": "deepseek", "model": "deepseek-chat",
    "one_away_hint": True, "seed": 7, "temperature": 1,
}
FRONTEND_REASONER_BODY = {
    "provider": "deepseek", "model": "deepseek-reasoner",
    "one_away_hint": True, "seed": 7,
}
FRONTEND_MODELS = {
    "deepseek": ["deepseek-chat", "deepseek-reasoner"],
    "anthropic": ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
}


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
def _guess_reply(group: dict) -> Completion:
    reply = json.dumps({"reason": group["title"], "words": group["words"]})
    return Completion(reply, input_tokens=10, output_tokens=5)


class ScriptedChat:
    """Guess the fixture's groups in order, so every run wins in four turns."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, messages: list[dict]) -> Completion:
        reply = _guess_reply(FIXTURE_GROUPS[self.calls % 4])
        self.calls += 1
        return reply


class BlockingChat(ScriptedChat):
    """Wait inside one model call until the test releases it.

    ``invalid_replies`` makes every reply an illegal guess, so the solver retries.
    """

    def __init__(self, block_on_call: int = 1, invalid_replies: bool = False) -> None:
        super().__init__()
        self.block_on_call = block_on_call
        self.invalid_replies = invalid_replies
        self.entered = threading.Event()
        self.release = threading.Event()

    def complete(self, system: str, messages: list[dict]) -> Completion:
        if self.calls + 1 == self.block_on_call:
            self.entered.set()
            self.release.wait(timeout=10)
        if self.invalid_replies:
            self.calls += 1
            return Completion("no guess here", input_tokens=10, output_tokens=5)
        return super().complete(system, messages)


class FailingChat:
    """Fail the way a provider error would, with a sensitive message."""

    def complete(self, system: str, messages: list[dict]) -> Completion:
        raise RuntimeError(SECRET)


class FakeChats:
    """Stand-in for server.build_chat: records calls, hands out queued chats."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, str]] = []
        self.queue: list[object] = []
        self.built: list[object] = []

    def __call__(self, options: object, api_key: str) -> object:
        self.calls.append((options, api_key))
        chat = self.queue.pop(0) if self.queue else ScriptedChat()
        self.built.append(chat)
        return chat

    def release_all(self) -> None:
        for chat in self.built + self.queue:
            if isinstance(chat, BlockingChat):
                chat.release.set()


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class Reply:
    status: int
    headers: http.client.HTTPMessage
    body: bytes

    def json(self) -> dict:
        return json.loads(self.body.decode("utf-8"))


# --------------------------------------------------------------------------- #
# Fixture files
# --------------------------------------------------------------------------- #
def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _puzzle(puzzle_id: str) -> dict:
    return {"puzzle_id": puzzle_id, "groups": FIXTURE_GROUPS}


def build_fixture_tree(root: Path) -> dict[str, Path]:
    """Lay out a tiny copy of the repo's data and reports folders."""
    puzzle_dir = root / "data" / "puzzles" / "nyt"
    reports_dir = root / "reports"
    _write_json(puzzle_dir / "manifest.json", {"puzzles": [
        {"date": FIXTURE_DATE, "nyt_id": 1},
        {"date": "2030-01-02", "nyt_id": 2},
    ]})
    _write_json(puzzle_dir / f"{FIXTURE_ID}.json", _puzzle(FIXTURE_ID))
    _write_json(puzzle_dir / f"{OFF_MANIFEST_ID}.json", _puzzle(OFF_MANIFEST_ID))
    # A puzzle-shaped file outside the puzzle folder: a path traversal from
    # the puzzle folder would reach it as ../../../reports/x.
    _write_json(reports_dir / "x.json", _puzzle("x"))
    _write_json(reports_dir / "fixture_run.json", {
        "agent": "llm", "provider": "deepseek", "model": "deepseek-chat",
        "results": [{"puzzle_id": FIXTURE_ID, "status": "won", "groups_solved": 4,
                     "mistakes": 0, "turns": 4, "guesses": []}],
    })
    return {
        "puzzle_dir": puzzle_dir,
        "manifest": puzzle_dir / "manifest.json",
        "reports_dir": reports_dir,
        "live_dir": reports_dir / "live",
        "env_file": root / "missing.env",
    }


def clear_server_caches() -> None:
    server._manifest.cache_clear()
    server._manifest_index.cache_clear()
    server._stored_index.cache_clear()


def assert_response_status(case: unittest.TestCase, result: object, status: int) -> None:
    """Check that a request check returned a Response with this status."""
    case.assertIsInstance(result, server.Response)
    assert isinstance(result, server.Response)
    case.assertEqual(result.status, status)


def join_live_run_threads() -> None:
    for thread in threading.enumerate():
        if thread.name.startswith("live-run-"):
            thread.join(timeout=10)


# --------------------------------------------------------------------------- #
# HTTP harness
# --------------------------------------------------------------------------- #
class ServerTestCase(unittest.TestCase):
    """Start the real handler on a free port against temporary folders."""

    TIME_LIMIT = 60.0

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = build_fixture_tree(Path(tmp.name))
        clear_server_caches()
        self.addCleanup(clear_server_caches)

        self.chats = FakeChats()
        self.clock = FakeClock()
        self.registry = server.RunRegistry(time_limit=self.TIME_LIMIT, clock=self.clock)
        self.real_client = mock.Mock(side_effect=AssertionError("built a real client"))
        for patcher in (
            mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": FAKE_KEY}, clear=True),
            mock.patch.object(server, "PUZZLE_DIR", self.paths["puzzle_dir"]),
            mock.patch.object(server, "MANIFEST", self.paths["manifest"]),
            mock.patch.object(server, "REPORTS_DIR", self.paths["reports_dir"]),
            mock.patch.object(server, "LIVE_DIR", self.paths["live_dir"]),
            mock.patch.object(server, "ENV_FILE", self.paths["env_file"]),
            mock.patch.object(server, "AnthropicChat", self.real_client),
            mock.patch.object(server, "build_chat", self.chats),
            mock.patch.object(server, "_runs", self.registry),
            mock.patch.object(server.Handler, "log_message", lambda *args: None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.real_client.assert_not_called)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.httpd.server_address[1]
        serve = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        serve.start()
        self.addCleanup(serve.join, 10)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(join_live_run_threads)
        self.addCleanup(self.chats.release_all)

    # -- requests ---------------------------------------------------------- #
    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str | None] | None = None,
        repeated: tuple[tuple[str, str], ...] = (),
    ) -> Reply:
        """Send one request. A header set to None is left out.

        ``repeated`` adds header lines after the others, to send a header twice.
        """
        merged: dict[str, str | None] = {"Host": f"127.0.0.1:{self.port}"}
        if body is not None:
            merged["Content-Length"] = str(len(body))
        merged.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for name, value in merged.items():
                if value is not None:
                    conn.putheader(name, value)
            for name, value in repeated:
                conn.putheader(name, value)
            conn.endheaders(body)
            response = conn.getresponse()
            return Reply(response.status, response.headers, response.read())
        finally:
            conn.close()

    def post_run(
        self,
        options: object = None,
        puzzle_id: str = FIXTURE_ID,
        headers: dict[str, str | None] | None = None,
        body: bytes | None = None,
        repeated: tuple[tuple[str, str], ...] = (),
    ) -> Reply:
        if body is None:
            body = json.dumps(FRONTEND_CHAT_BODY if options is None else options).encode()
        merged: dict[str, str | None] = {
            "Content-Type": "application/json", "Origin": VITE_ORIGIN,
        }
        merged.update(headers or {})
        return self.request("POST", f"/api/puzzles/{puzzle_id}/run", body, merged, repeated)

    def get(self, path: str, headers: dict[str, str | None] | None = None) -> Reply:
        return self.request("GET", path, headers=headers)

    def wait_for_job(self, job_id: str) -> dict:
        """Poll a job until it leaves the running state."""
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            view = self.get(f"/api/runs/{job_id}").json()
            if view["status"] != "running":
                return view
            time.sleep(0.01)
        self.fail(f"job {job_id} never finished")

    def run_to_completion(self, options: object = None) -> dict:
        reply = self.post_run(options)
        self.assertEqual(reply.status, 202, reply.body)
        return self.wait_for_job(reply.json()["job_id"])

    def assert_no_run_started(self) -> None:
        """No chat was built, and the single run slot is still free."""
        self.assertEqual(self.chats.calls, [])
        self.assertEqual(self.post_run().status, 202)

    def assert_rejected(self, reply: Reply, status: int) -> None:
        self.assertEqual(reply.status, status, reply.body)
        self.assertIn("error", reply.json())
        self.assert_no_run_started()


# --------------------------------------------------------------------------- #
# Host, Origin and Content-Type checks over HTTP
# --------------------------------------------------------------------------- #
class HostCheckTests(ServerTestCase):
    def test_get_with_foreign_host_returns_403(self) -> None:
        reply = self.get("/api/puzzles", headers={"Host": "attacker.example"})
        self.assertEqual(reply.status, 403)

    def test_post_with_foreign_host_returns_403_and_starts_no_run(self) -> None:
        reply = self.post_run(headers={"Host": "attacker.example"})
        self.assert_rejected(reply, 403)

    def test_loopback_hosts_on_any_port_are_allowed(self) -> None:
        for host in ("localhost:5173", "127.0.0.1:8000", "[::1]:8000", "localhost"):
            with self.subTest(host=host):
                self.assertEqual(self.get("/api/puzzles", headers={"Host": host}).status, 200)

    def test_missing_host_returns_403(self) -> None:
        self.assertEqual(self.get("/api/puzzles", headers={"Host": None}).status, 403)

    def test_repeated_host_header_returns_403(self) -> None:
        reply = self.request("GET", "/api/puzzles", headers={"Host": "localhost:5173"},
                             repeated=(("Host", "attacker.example"),))
        self.assertEqual(reply.status, 403)

    def test_options_with_foreign_host_returns_403(self) -> None:
        reply = self.request("OPTIONS", "/api/puzzles", headers={"Host": "attacker.example"})
        self.assertEqual(reply.status, 403)


class OriginCheckTests(ServerTestCase):
    def test_post_with_foreign_origin_returns_403_and_starts_no_run(self) -> None:
        reply = self.post_run(headers={"Origin": "https://evil.example"})
        self.assert_rejected(reply, 403)

    def test_post_with_null_origin_returns_403(self) -> None:
        self.assert_rejected(self.post_run(headers={"Origin": "null"}), 403)

    def test_post_with_lookalike_origin_returns_403(self) -> None:
        reply = self.post_run(headers={"Origin": "http://localhost.evil.example"})
        self.assert_rejected(reply, 403)

    def test_repeated_origin_header_returns_403(self) -> None:
        reply = self.post_run(repeated=(("Origin", "https://evil.example"),))
        self.assert_rejected(reply, 403)

    def test_post_with_vite_origin_is_accepted(self) -> None:
        self.assertEqual(self.post_run(headers={"Origin": VITE_ORIGIN}).status, 202)

    def test_post_without_origin_is_accepted(self) -> None:
        self.assertEqual(self.post_run(headers={"Origin": None}).status, 202)


class ContentTypeTests(ServerTestCase):
    def test_post_with_text_plain_returns_415_and_starts_no_run(self) -> None:
        reply = self.post_run(headers={"Content-Type": "text/plain"})
        self.assert_rejected(reply, 415)

    def test_post_without_content_type_returns_415(self) -> None:
        self.assert_rejected(self.post_run(headers={"Content-Type": None}), 415)

    def test_post_with_form_content_type_returns_415(self) -> None:
        reply = self.post_run(headers={"Content-Type": "application/x-www-form-urlencoded"})
        self.assert_rejected(reply, 415)

    def test_post_with_json_charset_is_accepted(self) -> None:
        reply = self.post_run(headers={"Content-Type": "application/json; charset=utf-8"})
        self.assertEqual(reply.status, 202)


class CorsTests(ServerTestCase):
    def test_options_returns_405(self) -> None:
        reply = self.request("OPTIONS", f"/api/puzzles/{FIXTURE_ID}/run", headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(reply.status, 405)

    def test_no_response_carries_cors_headers(self) -> None:
        replies = {
            "GET 200": self.get("/api/puzzles"),
            "GET 404": self.get("/api/nothing"),
            "POST 403": self.post_run(headers={"Origin": "https://evil.example"}),
            "OPTIONS 405": self.request("OPTIONS", "/api/puzzles"),
            "POST 202": self.post_run(),
        }
        for name, reply in replies.items():
            with self.subTest(response=name):
                cors = [key for key in reply.headers if key.lower().startswith("access-control-")]
                self.assertEqual(cors, [])


# --------------------------------------------------------------------------- #
# Puzzle ids
# --------------------------------------------------------------------------- #
class PuzzleIdTests(ServerTestCase):
    def assert_unknown_on_every_puzzle_route(self, puzzle_id: str) -> None:
        for method, path in (
            ("GET", f"/api/puzzles/{puzzle_id}"),
            ("GET", f"/api/puzzles/{puzzle_id}/solves"),
            ("POST", f"/api/puzzles/{puzzle_id}/run"),
        ):
            with self.subTest(method=method, path=path):
                if method == "GET":
                    reply = self.get(path)
                else:
                    reply = self.post_run(puzzle_id=puzzle_id)
                self.assertEqual(reply.status, 404, reply.body)
        self.assert_no_run_started()

    def test_known_puzzle_returns_board_and_groups(self) -> None:
        reply = self.get(f"/api/puzzles/{FIXTURE_ID}")
        self.assertEqual(reply.status, 200)
        payload = reply.json()
        self.assertEqual(payload["puzzle_id"], FIXTURE_ID)
        self.assertEqual(payload["seed"], 7)
        self.assertEqual(len(payload["board"]), 16)

    def test_known_puzzle_returns_its_stored_solves(self) -> None:
        reply = self.get(f"/api/puzzles/{FIXTURE_ID}/solves")
        self.assertEqual(reply.status, 200)
        self.assertEqual([s["source"] for s in reply.json()["solves"]], ["fixture_run"])

    def test_catalogue_lists_only_manifest_puzzles_with_files(self) -> None:
        ids = [item["puzzle_id"] for item in self.get("/api/puzzles").json()["puzzles"]]
        self.assertEqual(ids, [FIXTURE_ID])

    def test_traversal_to_a_puzzle_shaped_report_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route("../../../reports/x")

    def test_relative_traversal_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route("../../reports/x")

    def test_encoded_slash_traversal_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route("..%2f..%2f..%2freports%2fx")

    def test_encoded_dot_traversal_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route("%2e%2e%2f%2e%2e%2f%2e%2e%2freports%2fx")

    def test_double_slash_path_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route("//etc/hosts")

    def test_absolute_path_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route(str(self.paths["puzzle_dir"] / FIXTURE_ID))

    def test_empty_id_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route("")

    def test_id_not_in_manifest_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route("nyt-1999-01-01")

    def test_puzzle_file_missing_from_manifest_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route(OFF_MANIFEST_ID)

    def test_id_with_other_case_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route(FIXTURE_ID.upper())

    def test_id_with_file_suffix_returns_404(self) -> None:
        self.assert_unknown_on_every_puzzle_route(f"{FIXTURE_ID}.json")

    def test_manifest_puzzle_without_file_returns_404_for_board_and_run(self) -> None:
        self.assertEqual(self.get(f"/api/puzzles/{MISSING_FILE_ID}").status, 404)
        self.assert_rejected(self.post_run(puzzle_id=MISSING_FILE_ID), 404)

    def test_unknown_api_path_returns_404(self) -> None:
        self.assertEqual(self.get("/api/nothing").status, 404)
        self.assertEqual(
            self.request("POST", "/api/nothing", b"{}", {"Content-Type": "application/json"}).status,
            404,
        )


# --------------------------------------------------------------------------- #
# Request bodies over HTTP
# --------------------------------------------------------------------------- #
class RequestBodyTests(ServerTestCase):
    def test_bad_json_returns_400(self) -> None:
        self.assert_rejected(self.post_run(body=b"{not json"), 400)

    def test_json_array_returns_400(self) -> None:
        self.assert_rejected(self.post_run(body=b"[]"), 400)

    def test_json_string_returns_400(self) -> None:
        self.assert_rejected(self.post_run(body=b'"run"'), 400)

    def test_empty_body_returns_400(self) -> None:
        self.assert_rejected(self.post_run(body=b""), 400)

    def test_non_numeric_content_length_returns_400(self) -> None:
        self.assert_rejected(self.post_run(headers={"Content-Length": "abc"}), 400)

    def test_negative_content_length_returns_400(self) -> None:
        self.assert_rejected(self.post_run(headers={"Content-Length": "-1"}), 400)

    def test_missing_content_length_returns_400(self) -> None:
        self.assert_rejected(self.post_run(headers={"Content-Length": None}), 400)

    def test_oversized_content_length_returns_413(self) -> None:
        self.assert_rejected(self.post_run(headers={"Content-Length": "100000"}), 413)

    def test_body_one_byte_over_the_limit_returns_413(self) -> None:
        body = json.dumps(FRONTEND_CHAT_BODY).encode().ljust(server.MAX_BODY_BYTES + 1)
        self.assert_rejected(self.post_run(body=body), 413)

    def test_body_exactly_at_the_limit_is_accepted(self) -> None:
        body = json.dumps(FRONTEND_CHAT_BODY).encode().ljust(server.MAX_BODY_BYTES)
        self.assertEqual(self.post_run(body=body).status, 202)

    def test_non_utf8_body_returns_400(self) -> None:
        self.assert_rejected(self.post_run(body=b'{"provider": "\xff\xfe"}'), 400)

    def test_deeply_nested_json_under_the_limit_returns_400(self) -> None:
        self.assert_rejected(self.post_run(body=b"[" * 8000 + b"]" * 8000), 400)

    def test_body_that_stops_arriving_returns_408(self) -> None:
        head = (
            f"POST /api/puzzles/{FIXTURE_ID}/run HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 50\r\n\r\n"
        )
        with mock.patch.object(server.Handler, "timeout", 0.2), \
                socket.create_connection(("127.0.0.1", self.port), timeout=10) as sock:
            sock.sendall(head.encode() + b'{"seed"')
            status_line = sock.makefile("rb").readline()
        self.assertIn(b" 408 ", status_line)
        self.assert_no_run_started()


# --------------------------------------------------------------------------- #
# Run options over HTTP
# --------------------------------------------------------------------------- #
class RunOptionsHttpTests(ServerTestCase):
    def test_frontend_chat_body_returns_202(self) -> None:
        reply = self.post_run(FRONTEND_CHAT_BODY)
        self.assertEqual(reply.status, 202, reply.body)

    def test_frontend_reasoner_body_returns_202(self) -> None:
        reply = self.post_run(FRONTEND_REASONER_BODY)
        self.assertEqual(reply.status, 202, reply.body)

    def test_string_boolean_returns_400(self) -> None:
        reply = self.post_run({**FRONTEND_CHAT_BODY, "one_away_hint": "false"})
        self.assert_rejected(reply, 400)

    def test_real_booleans_are_accepted(self) -> None:
        for hint in (True, False):
            with self.subTest(one_away_hint=hint):
                view = self.run_to_completion({**FRONTEND_CHAT_BODY, "one_away_hint": hint})
                self.assertEqual(view["status"], "done")
                self.assertIs(view["meta"]["one_away_hint"], hint)

    def test_unknown_model_returns_400(self) -> None:
        self.assert_rejected(self.post_run({**FRONTEND_CHAT_BODY, "model": "gpt-4o"}), 400)

    def test_bad_temperature_returns_400(self) -> None:
        for value in ("0.5", 1.5, -0.1):
            with self.subTest(temperature=value):
                reply = self.post_run({**FRONTEND_CHAT_BODY, "temperature": value})
                self.assertEqual(reply.status, 400)
        self.assert_no_run_started()

    def test_bad_max_tokens_returns_400(self) -> None:
        for value in (0, -1, 10**9, 2048.0):
            with self.subTest(max_tokens=value):
                reply = self.post_run({**FRONTEND_CHAT_BODY, "max_tokens": value})
                self.assertEqual(reply.status, 400)
        self.assert_no_run_started()

    def test_seed_other_than_7_returns_400(self) -> None:
        self.assert_rejected(self.post_run({**FRONTEND_CHAT_BODY, "seed": 8}), 400)

    def test_unknown_key_returns_400_and_names_it(self) -> None:
        reply = self.post_run({**FRONTEND_CHAT_BODY, "max_invalid_retries": 9})
        self.assertIn("max_invalid_retries", reply.json()["error"])
        self.assert_rejected(reply, 400)


# --------------------------------------------------------------------------- #
# Live runs over HTTP
# --------------------------------------------------------------------------- #
class LiveRunTests(ServerTestCase):
    def test_valid_post_returns_202_with_job_id(self) -> None:
        reply = self.post_run()
        self.assertEqual(reply.status, 202)
        payload = reply.json()
        self.assertEqual(payload["status"], "running")
        self.assertRegex(payload["job_id"], r"^[0-9a-f]{32}$")

    def test_run_reaches_done_with_result_and_meta(self) -> None:
        view = self.run_to_completion()
        self.assertEqual(view["status"], "done")
        self.assertEqual(view["result"]["status"], "won")
        self.assertEqual(view["progress"], {"guesses": 4, "solved": 4})
        self.assertTrue(view["meta"]["live"])
        self.assertEqual(view["meta"]["model"], "deepseek-chat")

    def test_chat_gets_parsed_options_and_key_from_environment(self) -> None:
        self.run_to_completion(FRONTEND_CHAT_BODY)
        [(options, api_key)] = self.chats.calls
        self.assertEqual(api_key, FAKE_KEY)
        self.assertEqual(options, server.RunOptions(
            provider="deepseek", model="deepseek-chat", effort=None, temperature=1.0,
            one_away_hint=True, max_tokens=2048, seed=7,
        ))

    def test_finished_runs_are_saved_under_unique_names(self) -> None:
        first = self.run_to_completion()
        second = self.run_to_completion()
        files = sorted(self.paths["live_dir"].glob("*.json"))
        self.assertEqual(len(files), 2)
        self.assertEqual(
            {path.stem for path in files},
            {first["meta"]["source"], second["meta"]["source"]},
        )
        for path in files:
            self.assertTrue(path.stem.startswith(f"{FIXTURE_ID}-live-"))
            self.assertEqual(json.loads(path.read_text())["source_kind"], "live")

    def test_finished_run_appears_in_stored_solves(self) -> None:
        view = self.run_to_completion()
        solves = self.get(f"/api/puzzles/{FIXTURE_ID}/solves").json()["solves"]
        self.assertIn(view["meta"]["source"], [solve["source"] for solve in solves])

    def test_second_post_during_a_run_returns_409_with_running_job_id(self) -> None:
        blocking = BlockingChat()
        self.chats.queue.append(blocking)
        first = self.post_run().json()["job_id"]
        self.assertTrue(blocking.entered.wait(timeout=5))
        reply = self.post_run()
        self.assertEqual(reply.status, 409)
        self.assertEqual(reply.json()["job_id"], first)
        self.assertIn("error", reply.json())

    def test_solver_error_marks_job_error_with_generic_message(self) -> None:
        self.chats.queue.append(FailingChat())
        with contextlib.redirect_stderr(io.StringIO()):
            reply = self.post_run()
            view = self.wait_for_job(reply.json()["job_id"])
        self.assertEqual(view["status"], "error")
        self.assertNotIn(SECRET, json.dumps(view))
        self.assertNotIn("needs_api_key", view)

    def test_solver_error_frees_the_run_slot(self) -> None:
        self.chats.queue.append(FailingChat())
        with contextlib.redirect_stderr(io.StringIO()):
            self.run_to_completion()
        self.assertEqual(self.post_run().status, 202)

    def test_solver_error_is_logged_without_its_message(self) -> None:
        self.chats.queue.append(FailingChat())
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            self.run_to_completion()
        self.assertIn("RuntimeError", log.getvalue())
        self.assertNotIn(SECRET, log.getvalue())

    def test_missing_api_key_marks_job_error_and_builds_no_chat(self) -> None:
        del os.environ["DEEPSEEK_API_KEY"]
        view = self.run_to_completion()
        self.assertEqual(view["status"], "error")
        self.assertTrue(view["needs_api_key"])
        self.assertIn("DEEPSEEK_API_KEY", view["error"])
        self.assertEqual(self.chats.calls, [])

    def test_unknown_run_returns_404(self) -> None:
        self.assertEqual(self.get("/api/runs/unknown").status, 404)


class RunTimeLimitTests(ServerTestCase):
    TIME_LIMIT = 30.0

    def start_blocked_run(self, blocking: BlockingChat | None = None) -> tuple[str, BlockingChat]:
        blocking = blocking or BlockingChat()
        self.chats.queue.append(blocking)
        reply = self.post_run()
        self.assertEqual(reply.status, 202)
        self.assertTrue(blocking.entered.wait(timeout=5))
        return reply.json()["job_id"], blocking

    def test_run_is_still_running_just_before_the_limit(self) -> None:
        job_id, _ = self.start_blocked_run()
        self.clock.advance(self.TIME_LIMIT - 0.5)
        self.assertEqual(self.get(f"/api/runs/{job_id}").json()["status"], "running")
        self.assertEqual(self.post_run().status, 409)

    def test_time_limit_marks_job_timed_out_and_frees_the_slot(self) -> None:
        job_id, _ = self.start_blocked_run()
        self.clock.advance(self.TIME_LIMIT)
        view = self.get(f"/api/runs/{job_id}").json()
        self.assertEqual(view["status"], "error")
        self.assertTrue(view["timed_out"])
        self.assertEqual(self.post_run().status, 202)

    def test_late_finish_of_timed_out_run_keeps_its_status_and_the_new_run(self) -> None:
        old_id, old_chat = self.start_blocked_run()
        self.clock.advance(self.TIME_LIMIT + 1)
        new_id, _ = self.start_blocked_run()
        old_chat.release.set()
        self.wait_for_thread(old_id)
        self.assertTrue(self.get(f"/api/runs/{old_id}").json()["timed_out"])
        self.assertEqual(self.get(f"/api/runs/{new_id}").json()["status"], "running")
        busy = self.post_run()
        self.assertEqual(busy.status, 409)
        self.assertEqual(busy.json()["job_id"], new_id)

    def test_run_stops_calling_the_model_after_the_limit(self) -> None:
        job_id, chat = self.start_blocked_run()
        self.clock.advance(self.TIME_LIMIT + 1)
        chat.release.set()
        self.wait_for_thread(job_id)
        self.assertEqual(chat.calls, 1)
        self.assertEqual(list(self.paths["live_dir"].glob("*.json")), [])
        self.assertTrue(self.get(f"/api/runs/{job_id}").json()["timed_out"])

    def test_run_makes_no_retry_call_after_the_limit(self) -> None:
        job_id, chat = self.start_blocked_run(BlockingChat(invalid_replies=True))
        self.clock.advance(self.TIME_LIMIT + 1)
        chat.release.set()
        self.wait_for_thread(job_id)
        self.assertEqual(chat.calls, 1)
        self.assertTrue(self.get(f"/api/runs/{job_id}").json()["timed_out"])

    def test_last_guess_arriving_after_the_limit_is_saved(self) -> None:
        job_id, chat = self.start_blocked_run(BlockingChat(block_on_call=4))
        self.clock.advance(self.TIME_LIMIT + 1)
        chat.release.set()
        self.wait_for_thread(job_id)
        view = self.get(f"/api/runs/{job_id}").json()
        self.assertEqual(view["status"], "done")
        self.assertEqual(len(list(self.paths["live_dir"].glob("*.json"))), 1)

    def wait_for_thread(self, job_id: str) -> None:
        for thread in threading.enumerate():
            if thread.name == f"live-run-{job_id}":
                thread.join(timeout=10)
                self.assertFalse(thread.is_alive())


# --------------------------------------------------------------------------- #
# Internal errors over HTTP
# --------------------------------------------------------------------------- #
class InternalErrorTests(ServerTestCase):
    def test_get_internal_error_returns_generic_500(self) -> None:
        with mock.patch.object(server, "catalogue", side_effect=RuntimeError(SECRET)), \
                contextlib.redirect_stderr(io.StringIO()):
            reply = self.get("/api/puzzles")
        self.assertEqual(reply.status, 500)
        self.assertNotIn(SECRET.encode(), reply.body)
        self.assertEqual(reply.json(), {"error": "internal server error"})

    def test_post_internal_error_returns_generic_500(self) -> None:
        with mock.patch.object(server, "start_live_run", side_effect=RuntimeError(SECRET)), \
                contextlib.redirect_stderr(io.StringIO()):
            reply = self.post_run()
        self.assertEqual(reply.status, 500)
        self.assertNotIn(SECRET.encode(), reply.body)
        self.assertEqual(reply.json(), {"error": "internal server error"})

    def test_internal_error_log_names_the_type_but_not_the_message(self) -> None:
        log = io.StringIO()
        with mock.patch.object(server, "catalogue", side_effect=RuntimeError(SECRET)), \
                contextlib.redirect_stderr(log):
            self.get("/api/puzzles")
        self.assertIn("RuntimeError", log.getvalue())
        self.assertNotIn(SECRET, log.getvalue())


# --------------------------------------------------------------------------- #
# Pure request checks
# --------------------------------------------------------------------------- #
class HostRuleTests(unittest.TestCase):
    def test_loopback_hosts_are_allowed(self) -> None:
        for host in ("localhost", "localhost:5173", "LOCALHOST:5173", "127.0.0.1",
                     "127.0.0.1:8000", "[::1]", "[::1]:8000"):
            with self.subTest(host=host):
                self.assertTrue(server.is_allowed_host(host))

    def test_other_hosts_are_refused(self) -> None:
        for host in (None, "", "attacker.example", "attacker.example:8000",
                     "localhost.attacker.example", "localhost:5173@attacker.example",
                     "127.0.0.1.nip.io", "127.0.0.2", "0.0.0.0:8000", "[::2]:8000",
                     "::1", "localhost:", "localhost:abc", "localhost/evil",
                     " localhost", "localhost:5173 "):
            with self.subTest(host=host):
                self.assertFalse(server.is_allowed_host(host))


class OriginRuleTests(unittest.TestCase):
    def test_missing_origin_is_allowed(self) -> None:
        self.assertTrue(server.is_allowed_origin(None))

    def test_loopback_origins_are_allowed(self) -> None:
        for origin in ("http://localhost:5173", "http://127.0.0.1:8000",
                       "https://localhost", "http://[::1]:5173", "HTTP://LOCALHOST:5173"):
            with self.subTest(origin=origin):
                self.assertTrue(server.is_allowed_origin(origin))

    def test_other_origins_are_refused(self) -> None:
        for origin in ("", "null", "https://evil.example", "http://localhost.evil.example",
                       "http://localhost:5173.evil.example", "file://", "ftp://localhost",
                       "http://localhost:5173/path", "http://user@localhost:5173",
                       "localhost:5173", "http://127.0.0.1.nip.io"):
            with self.subTest(origin=origin):
                self.assertFalse(server.is_allowed_origin(origin))


class ContentTypeRuleTests(unittest.TestCase):
    def test_json_content_types_are_accepted(self) -> None:
        for value in ("application/json", "application/json; charset=utf-8",
                      "Application/JSON", "application/json;charset=UTF-8"):
            with self.subTest(value=value):
                self.assertTrue(server.is_json_content_type(value))

    def test_other_content_types_are_refused(self) -> None:
        for value in (None, "", "text/plain", "application/jsonx",
                      "application/json-patch+json", "multipart/form-data",
                      "application/x-www-form-urlencoded"):
            with self.subTest(value=value):
                self.assertFalse(server.is_json_content_type(value))


class ContentLengthRuleTests(unittest.TestCase):
    def assert_status(self, values: list[str], status: int) -> None:
        assert_response_status(self, server.parse_content_length(values), status)

    def test_plain_number_is_read(self) -> None:
        self.assertEqual(server.parse_content_length(["12"]), 12)

    def test_zero_is_read(self) -> None:
        self.assertEqual(server.parse_content_length(["0"]), 0)

    def test_limit_is_allowed(self) -> None:
        limit = str(server.MAX_BODY_BYTES)
        self.assertEqual(server.parse_content_length([limit]), server.MAX_BODY_BYTES)

    def test_missing_header_returns_400(self) -> None:
        self.assert_status([], 400)

    def test_repeated_header_returns_400(self) -> None:
        self.assert_status(["5", "5"], 400)

    def test_malformed_values_return_400(self) -> None:
        for value in ("", "abc", "-1", "+5", "1.5", " 5", "5 ", "0x10", "٣"):
            with self.subTest(value=value):
                self.assert_status([value], 400)

    def test_one_over_the_limit_returns_413(self) -> None:
        self.assert_status([str(server.MAX_BODY_BYTES + 1)], 413)

    def test_huge_number_returns_413(self) -> None:
        self.assert_status(["9" * 5000], 413)


class JsonBodyRuleTests(unittest.TestCase):
    def read(self, body: bytes, length: int | None = None) -> object:
        headers = email.message.Message()
        headers["Content-Length"] = str(len(body) if length is None else length)
        return server.read_json_body(headers, io.BytesIO(body).read)

    def assert_status(self, result: object, status: int) -> None:
        assert_response_status(self, result, status)

    def test_json_object_is_returned(self) -> None:
        self.assertEqual(self.read(b'{"seed": 7}'), {"seed": 7})

    def test_non_objects_return_400(self) -> None:
        for body in (b"[]", b'"x"', b"1", b"null", b"true"):
            with self.subTest(body=body):
                self.assert_status(self.read(body), 400)

    def test_bad_json_returns_400(self) -> None:
        for body in (b"", b"{", b"{'a': 1}", b"\xef\xbb\xbf{}"):
            with self.subTest(body=body):
                self.assert_status(self.read(body), 400)

    def test_non_utf8_returns_400(self) -> None:
        self.assert_status(self.read(b'{"a": "\xff"}'), 400)

    def test_parser_recursion_error_returns_400(self) -> None:
        # Python 3.11 raises RecursionError at about 1000 levels of nesting.
        with mock.patch.object(server.json, "loads", side_effect=RecursionError):
            self.assert_status(self.read(b"[[]]"), 400)

    def test_read_timeout_returns_408(self) -> None:
        headers = email.message.Message()
        headers["Content-Length"] = "10"
        result = server.read_json_body(headers, mock.Mock(side_effect=TimeoutError))
        self.assert_status(result, 408)

    def test_body_shorter_than_content_length_returns_400(self) -> None:
        self.assert_status(self.read(b'{"seed": 7}', length=50), 400)


# --------------------------------------------------------------------------- #
# Run options
# --------------------------------------------------------------------------- #
class BindAddressTests(unittest.TestCase):
    def test_loopback_addresses_are_allowed(self) -> None:
        for host in ("127.0.0.1", "::1", "localhost"):
            with self.subTest(host=host):
                self.assertTrue(server.is_loopback_address(host))

    def test_other_addresses_are_refused(self) -> None:
        for host in ("0.0.0.0", "::", "192.168.1.5", "", "example.com"):
            with self.subTest(host=host):
                self.assertFalse(server.is_loopback_address(host))

    def test_main_refuses_a_non_loopback_host_before_binding(self) -> None:
        with mock.patch.object(server, "ThreadingHTTPServer") as http_server, \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            server.main(["--host", "0.0.0.0"])
        http_server.assert_not_called()


class ParseRunOptionsTests(unittest.TestCase):
    def parse(self, **raw: object) -> object:
        return server.parse_run_options(raw)

    def assert_error(self, result: object) -> None:
        self.assertIsInstance(result, server.OptionsError)
        assert isinstance(result, server.OptionsError)
        self.assertTrue(result.message)

    def test_empty_options_use_the_defaults(self) -> None:
        self.assertEqual(self.parse(), server.RunOptions(
            provider="deepseek", model="deepseek-chat", effort=None, temperature=None,
            one_away_hint=True, max_tokens=2048, seed=7,
        ))

    def test_frontend_bodies_parse(self) -> None:
        for body in (FRONTEND_CHAT_BODY, FRONTEND_REASONER_BODY):
            with self.subTest(body=body):
                self.assertIsInstance(server.parse_run_options(body), server.RunOptions)

    def test_every_frontend_model_is_allowed_for_its_provider(self) -> None:
        for provider, models in FRONTEND_MODELS.items():
            for model in models:
                with self.subTest(model=model):
                    result = self.parse(provider=provider, model=model)
                    self.assertIsInstance(result, server.RunOptions)

    def test_provider_default_model_is_used_when_model_is_left_out(self) -> None:
        result = self.parse(provider="anthropic")
        assert isinstance(result, server.RunOptions)
        self.assertEqual(result.model, "claude-opus-5-5")

    def test_unknown_provider_is_refused(self) -> None:
        for value in ("openai", "", 1, None):
            with self.subTest(provider=value):
                self.assert_error(self.parse(provider=value))

    def test_unknown_model_is_refused(self) -> None:
        for value in ("gpt-4o", "", "DEEPSEEK-CHAT", 3, None):
            with self.subTest(model=value):
                self.assert_error(self.parse(model=value))

    def test_model_from_another_provider_is_refused(self) -> None:
        self.assert_error(self.parse(provider="deepseek", model="claude-opus-5-5"))
        self.assert_error(self.parse(provider="anthropic", model="deepseek-chat"))

    def test_effort_is_kept_for_providers_that_support_it(self) -> None:
        result = self.parse(provider="anthropic", effort="high")
        assert isinstance(result, server.RunOptions)
        self.assertEqual(result.effort, "high")

    def test_effort_defaults_to_medium_for_providers_that_support_it(self) -> None:
        result = self.parse(provider="anthropic")
        assert isinstance(result, server.RunOptions)
        self.assertEqual(result.effort, "medium")

    def test_valid_effort_is_dropped_for_providers_without_it(self) -> None:
        result = self.parse(provider="deepseek", effort="high")
        assert isinstance(result, server.RunOptions)
        self.assertIsNone(result.effort)

    def test_unknown_effort_is_refused(self) -> None:
        for value in ("extreme", "", "HIGH", 5, None):
            with self.subTest(effort=value):
                self.assert_error(self.parse(provider="anthropic", effort=value))
        self.assert_error(self.parse(provider="deepseek", effort="extreme"))

    def test_temperature_range_ends_are_allowed(self) -> None:
        for value, expected in ((0, 0.0), (1, 1.0), (0.7, 0.7)):
            with self.subTest(temperature=value):
                result = self.parse(temperature=value)
                assert isinstance(result, server.RunOptions)
                self.assertEqual(result.temperature, expected)
                self.assertIsInstance(result.temperature, float)

    def test_bad_temperature_is_refused(self) -> None:
        for value in ("0.5", -0.1, 1.01, True, float("nan"), float("inf"), None, [0.5]):
            with self.subTest(temperature=value):
                self.assert_error(self.parse(temperature=value))

    def test_max_tokens_range_ends_are_allowed(self) -> None:
        for value in (1, server.MAX_TOKENS_LIMIT):
            with self.subTest(max_tokens=value):
                result = self.parse(max_tokens=value)
                assert isinstance(result, server.RunOptions)
                self.assertEqual(result.max_tokens, value)

    def test_bad_max_tokens_are_refused(self) -> None:
        for value in (0, -1, server.MAX_TOKENS_LIMIT + 1, 10**9, 2048.0, True, "2048", None):
            with self.subTest(max_tokens=value):
                self.assert_error(self.parse(max_tokens=value))

    def test_one_away_hint_accepts_real_booleans(self) -> None:
        for value in (True, False):
            with self.subTest(one_away_hint=value):
                result = self.parse(one_away_hint=value)
                assert isinstance(result, server.RunOptions)
                self.assertIs(result.one_away_hint, value)

    def test_one_away_hint_refuses_other_values(self) -> None:
        for value in ("false", "true", 0, 1, None):
            with self.subTest(one_away_hint=value):
                self.assert_error(self.parse(one_away_hint=value))

    def test_seed_7_is_allowed(self) -> None:
        result = self.parse(seed=7)
        assert isinstance(result, server.RunOptions)
        self.assertEqual(result.seed, 7)

    def test_other_seeds_are_refused(self) -> None:
        for value in (8, 0, -7, 7.0, "7", True, None):
            with self.subTest(seed=value):
                self.assert_error(self.parse(seed=value))

    def test_unknown_key_is_refused_by_name(self) -> None:
        result = self.parse(seed=7, colour="blue")
        self.assert_error(result)
        assert isinstance(result, server.OptionsError)
        self.assertIn("colour", result.message)


class BuildChatTests(unittest.TestCase):
    def test_builds_the_client_from_options_and_provider(self) -> None:
        options = server.RunOptions(
            provider="deepseek", model="deepseek-chat", effort=None, temperature=0.5,
            one_away_hint=True, max_tokens=1024, seed=7,
        )
        with mock.patch.object(server, "AnthropicChat") as client_class:
            server.build_chat(options, FAKE_KEY)
        client_class.assert_called_once_with(
            model="deepseek-chat", max_tokens=1024, effort=None, temperature=0.5,
            base_url="https://api.deepseek.com/anthropic", api_key=FAKE_KEY,
        )


# --------------------------------------------------------------------------- #
# Run registry and run lifecycle
# --------------------------------------------------------------------------- #
class RunRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.registry = server.RunRegistry(time_limit=10.0, clock=self.clock, max_jobs=3)

    def claim(self) -> str:
        claim = self.registry.claim()
        self.assertIsInstance(claim, server.Started)
        return claim.job_id

    def test_first_claim_starts_a_running_job(self) -> None:
        job_id = self.claim()
        self.assertEqual(self.registry.view(job_id), {
            "status": "running", "progress": {"guesses": 0, "solved": 0},
        })

    def test_claim_while_running_returns_busy_with_the_running_job(self) -> None:
        job_id = self.claim()
        self.assertEqual(self.registry.claim(), server.Busy(job_id))

    def test_finish_frees_the_slot(self) -> None:
        job_id = self.claim()
        self.registry.finish(job_id, {"status": "done", "result": {}, "meta": {}})
        self.assertEqual(self.registry.view(job_id)["status"], "done")
        self.claim()

    def test_finishing_an_old_job_does_not_free_the_current_one(self) -> None:
        old = self.claim()
        self.registry.finish(old, {"status": "done"})
        current = self.claim()
        self.registry.finish(old, {"status": "error", "error": "late"})
        self.assertEqual(self.registry.view(old)["status"], "done")
        self.assertEqual(self.registry.claim(), server.Busy(current))

    def test_progress_is_recorded_while_running(self) -> None:
        job_id = self.claim()
        self.registry.record_progress(job_id, 2, 1)
        self.assertTrue(self.registry.is_running(job_id))
        self.assertEqual(self.registry.view(job_id)["progress"], {"guesses": 2, "solved": 1})

    def test_job_times_out_at_the_limit(self) -> None:
        job_id = self.claim()
        self.clock.advance(10.0)
        view = self.registry.view(job_id)
        self.assertEqual(view["status"], "error")
        self.assertTrue(view["timed_out"])

    def test_run_must_stop_after_the_limit(self) -> None:
        job_id = self.claim()
        self.clock.advance(10.0)
        self.assertFalse(self.registry.is_running(job_id))
        self.assertTrue(self.registry.view(job_id)["timed_out"])

    def test_progress_of_a_timed_out_job_is_ignored(self) -> None:
        job_id = self.claim()
        self.clock.advance(10.0)
        self.assertFalse(self.registry.is_running(job_id))  # marks it timed out
        self.registry.record_progress(job_id, 3, 2)
        self.assertEqual(self.registry.view(job_id)["progress"], {"guesses": 0, "solved": 0})

    def test_finished_job_is_not_running(self) -> None:
        job_id = self.claim()
        self.registry.finish(job_id, {"status": "done"})
        self.assertFalse(self.registry.is_running(job_id))

    def test_claim_after_the_limit_starts_a_new_job(self) -> None:
        old = self.claim()
        self.clock.advance(10.5)
        new = self.claim()
        self.assertNotEqual(old, new)

    def test_unknown_job_has_no_view(self) -> None:
        self.assertIsNone(self.registry.view("unknown"))

    def test_finished_jobs_are_evicted_oldest_first(self) -> None:
        job_ids = []
        for _ in range(5):
            job_id = self.claim()
            self.registry.finish(job_id, {"status": "done"})
            job_ids.append(job_id)
        self.assertEqual([self.registry.view(j) is not None for j in job_ids],
                         [False, False, True, True, True])


class StartLiveRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = server.RunRegistry(time_limit=10.0, clock=FakeClock())
        self.options = server.parse_run_options({})
        assert isinstance(self.options, server.RunOptions)

    def test_thread_start_failure_frees_the_slot(self) -> None:
        no_threads = RuntimeError("no threads")
        with mock.patch.object(threading.Thread, "start", side_effect=no_threads), \
                self.assertRaises(RuntimeError):
            server.start_live_run(self.registry, FIXTURE_ID, Path("unused.json"), self.options)
        self.assertIsInstance(self.registry.claim(), server.Started)

    def test_busy_registry_starts_no_thread(self) -> None:
        running = self.registry.claim()
        assert isinstance(running, server.Started)
        with mock.patch.object(threading.Thread, "start") as start:
            result = server.start_live_run(self.registry, FIXTURE_ID, Path("unused.json"),
                                           self.options)
        self.assertEqual(result, server.Busy(running.job_id))
        start.assert_not_called()


class SaveLiveRunTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.live_dir = Path(tmp.name) / "live"
        patcher = mock.patch.object(server, "LIVE_DIR", self.live_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        frozen = mock.Mock(wraps=datetime)
        frozen.now.return_value = datetime(2030, 1, 1, 12, 0, 0, 123456)
        patcher = mock.patch.object(server, "datetime", frozen)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_runs_in_the_same_microsecond_get_different_files(self) -> None:
        first = server.save_live_run(FIXTURE_ID, "a" * 32, {"n": 1})
        second = server.save_live_run(FIXTURE_ID, "b" * 32, {"n": 2})
        self.assertNotEqual(first, second)
        self.assertEqual(len(list(self.live_dir.glob("*.json"))), 2)

    def test_saved_name_starts_with_the_puzzle_id(self) -> None:
        stem = server.save_live_run(FIXTURE_ID, "a" * 32, {"n": 1})
        self.assertTrue(stem.startswith(f"{FIXTURE_ID}-live-"))
        self.assertEqual(json.loads((self.live_dir / f"{stem}.json").read_text()), {"n": 1})

    def test_existing_file_is_never_overwritten(self) -> None:
        stem = server.save_live_run(FIXTURE_ID, "a" * 32, {"n": 1})
        with self.assertRaises(FileExistsError):
            server.save_live_run(FIXTURE_ID, "a" * 32, {"n": 2})
        self.assertEqual(json.loads((self.live_dir / f"{stem}.json").read_text()), {"n": 1})


if __name__ == "__main__":
    unittest.main()
