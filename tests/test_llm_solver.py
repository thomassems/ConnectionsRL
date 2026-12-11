"""Exercise the LLM solver's game loop with a scripted fake model."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from connections_rl import llm_solver
from connections_rl.environment import ConnectionsEnv, GuessRecord, Observation
from connections_rl.llm_solver import (
    PROVIDERS,
    AnthropicChat,
    Completion,
    GuessDecision,
    LLMSolver,
    ProviderError,
    active_one_away,
    build_prompt,
    estimate_cost,
    load_env_file,
    parse_guess,
    play_puzzle,
    prompt_sha256,
    summarize,
)
from connections_rl.puzzle import load_puzzle

EXAMPLE = Path(__file__).resolve().parent.parent / "data/puzzles/example.json"


class ScriptedModel:
    """Return queued replies; record the prompts it was given."""

    def __init__(self, replies: list[str], stop_reason: str | None = None) -> None:
        self._replies = list(replies)
        self._stop_reason = stop_reason
        self.prompts: list[list[dict]] = []

    def complete(self, system: str, messages: list[dict]) -> Completion:
        self.prompts.append(list(messages))
        reply = self._replies.pop(0) if self._replies else "{}"
        return Completion(reply, input_tokens=10, output_tokens=5,
                          stop_reason=self._stop_reason)


class PerfectModel:
    """Solve whichever puzzle it is given from the groups in the file."""

    def __init__(self, path: Path) -> None:
        puzzle = load_puzzle(path)
        self._groups = [list(group.words) for group in puzzle.groups]

    def complete(self, system: str, messages: list[dict]) -> Completion:
        in_play = messages[-1]["content"].splitlines()[0]
        remaining = {word.strip() for word in in_play.split(":", 1)[1].split(",")}
        for words in self._groups:
            if set(words).issubset(remaining):
                return Completion(json.dumps({"words": words}), 20, 8)
        return Completion("{}", 20, 8)


class ParseGuessTests(unittest.TestCase):
    def test_reads_plain_json(self) -> None:
        self.assertEqual(
            parse_guess('{"words": ["RED", "BLUE", "GREEN", "GOLD"]}'),
            ["RED", "BLUE", "GREEN", "GOLD"],
        )

    def test_reads_json_wrapped_in_prose(self) -> None:
        text = 'I think the colors go together.\n{"words": ["RED","BLUE","GREEN","GOLD"]}\nDone.'
        self.assertEqual(parse_guess(text), ["RED", "BLUE", "GREEN", "GOLD"])

    def test_recovers_from_a_bracketed_list_of_quoted_words(self) -> None:
        self.assertEqual(
            parse_guess('words are ["RED", "BLUE", "GREEN", "GOLD"] probably'),
            ["RED", "BLUE", "GREEN", "GOLD"],
        )

    def test_rejects_wrong_count(self) -> None:
        self.assertIsNone(parse_guess('{"words": ["RED", "BLUE"]}'))
        self.assertIsNone(parse_guess("no json here"))


class SolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.puzzle = load_puzzle(EXAMPLE)
        self.env = ConnectionsEnv(self.puzzle)
        self.observation = self.env.reset(seed=7)

    def test_case_insensitive_resolution_maps_to_exact_words(self) -> None:
        model = ScriptedModel(['{"words": ["red", "blue", "green", "gold"]}'])
        solver = LLMSolver(model)
        guess, meta = solver.choose(self.observation)
        self.assertEqual(frozenset(guess), frozenset({"RED", "BLUE", "GREEN", "GOLD"}))
        self.assertEqual(meta, GuessDecision(
            outcome="parsed", attempts=1, rationale=None,
            last_reply='{"words": ["red", "blue", "green", "gold"]}', stop_reason=None,
        ))
        self.assertTrue(set(guess).issubset(self.observation.remaining_words))

    def test_retries_then_accepts_valid_guess(self) -> None:
        model = ScriptedModel([
            '{"words": ["NOPE", "BAD", "WRONG", "MISSING"]}',  # illegal words
            '{"words": ["RED", "BLUE", "GREEN", "GOLD"]}',
        ])
        solver = LLMSolver(model, max_invalid_retries=2)
        guess, meta = solver.choose(self.observation)
        self.assertEqual(frozenset(guess), frozenset({"RED", "BLUE", "GREEN", "GOLD"}))
        self.assertEqual(meta.attempts, 2)
        self.assertEqual(meta.outcome, "parsed")

    def test_falls_back_to_a_legal_guess_when_model_never_complies(self) -> None:
        model = ScriptedModel(["garbage", "still garbage", "no json"])
        solver = LLMSolver(model, max_invalid_retries=2)
        guess, meta = solver.choose(self.observation)
        self.assertEqual(meta.outcome, "fell_back")
        self.assertEqual(len(set(guess)), 4)
        self.assertTrue(set(guess).issubset(self.observation.remaining_words))

    def test_does_not_repeat_a_previously_guessed_combination(self) -> None:
        first = tuple(self.observation.remaining_words[:4])
        self.env.step(first)
        observation = self.env.observation()
        # Model proposes the already-guessed combination, then a fresh one.
        model = ScriptedModel([
            json.dumps({"words": list(first)}),
            json.dumps({"words": list(self.observation.remaining_words[4:8])}),
        ])
        solver = LLMSolver(model)
        guess, meta = solver.choose(observation)
        self.assertNotEqual(frozenset(guess), frozenset(first))
        self.assertEqual(meta.outcome, "parsed")

    def test_tokens_accumulate_across_turns(self) -> None:
        model = PerfectModel(EXAMPLE)
        solver = LLMSolver(model)
        play_puzzle(EXAMPLE, solver, seed=7)
        self.assertEqual(solver.input_tokens, 80)  # four correct groups x 20
        self.assertEqual(solver.output_tokens, 32)


class PlayAndSummaryTests(unittest.TestCase):
    def test_perfect_model_wins_the_example(self) -> None:
        solver = LLMSolver(PerfectModel(EXAMPLE))
        result = play_puzzle(EXAMPLE, solver, seed=7)
        self.assertEqual(result["status"], "won")
        self.assertEqual(result["groups_solved"], 4)
        self.assertEqual(result["mistakes"], 0)
        self.assertEqual(result["turns"], 4)

    def test_summary_aggregates_results(self) -> None:
        solver = LLMSolver(PerfectModel(EXAMPLE))
        results = [play_puzzle(EXAMPLE, solver, seed=7)]
        report = summarize(results)
        self.assertEqual(report["wins"], 1)
        self.assertEqual(report["win_rate"], 1.0)
        self.assertEqual(report["mean_groups_solved"], 4.0)
        self.assertEqual(report["fallback_guesses"], 0)
        self.assertEqual(sum(report["solved_groups_by_color"].values()), 4)
        # Every color solved once in one perfectly solved puzzle -> rate 1.0.
        rates = report["solved_rate_by_color"]
        self.assertEqual(set(rates), {"yellow", "green", "blue", "purple"})
        for color in rates:
            self.assertEqual(rates[color], {"solved": 1, "of": 1, "rate": 1.0})

    def test_build_prompt_lists_state_without_answers(self) -> None:
        prompt = build_prompt(self.observation())
        self.assertIn("Mistakes remaining: 4 of 4", prompt)
        self.assertIn("No guesses yet.", prompt)
        for group in load_puzzle(EXAMPLE).groups:
            self.assertNotIn(group.title, prompt)

    def observation(self):
        return ConnectionsEnv(load_puzzle(EXAMPLE)).reset(seed=7)


def _obs(remaining, history=()):
    return Observation(
        remaining_words=tuple(remaining),
        solved_groups=(),
        mistakes_left=4 - sum(r.feedback != "correct" for r in history),
        guess_history=tuple(history),
        status="in_progress",
    )


class OneAwayHintTests(unittest.TestCase):
    def test_active_one_away_returns_recent_still_available_guess(self) -> None:
        remaining = ["A", "B", "C", "D", "E", "F", "G", "H"]
        history = (
            GuessRecord(("A", "B", "C", "X"), "incorrect"),      # X no longer in play
            GuessRecord(("A", "B", "C", "D"), "one_away"),       # all four still in play
        )
        self.assertEqual(active_one_away(_obs(remaining, history)), ("A", "B", "C", "D"))

    def test_stale_one_away_ignored_once_a_member_is_solved(self) -> None:
        # D got solved into another group, so the A,B,C,D one-away is stale.
        remaining = ["A", "B", "C", "E", "F", "G", "H"]
        history = (GuessRecord(("A", "B", "C", "D"), "one_away"),)
        self.assertIsNone(active_one_away(_obs(remaining, history)))

    def test_no_one_away_returns_none(self) -> None:
        remaining = ["A", "B", "C", "D"]
        history = (GuessRecord(("A", "B", "C", "D"), "incorrect"),)
        self.assertIsNone(active_one_away(_obs(remaining, history)))

    def test_prompt_includes_hint_when_active_and_enabled(self) -> None:
        obs = _obs(["A", "B", "C", "D", "E"],
                   (GuessRecord(("A", "B", "C", "D"), "one_away"),))
        with_hint = build_prompt(obs, one_away_hint=True)
        without = build_prompt(obs, one_away_hint=False)
        self.assertIn("ONE AWAY", with_hint)
        self.assertIn("which single word is the odd one", with_hint)
        self.assertIn("lock in a different group", with_hint)
        self.assertNotIn("which single word is the odd one", without)

    def test_solver_passes_its_flag_into_the_prompt(self) -> None:
        obs = _obs(["A", "B", "C", "D", "E"],
                   (GuessRecord(("A", "B", "C", "D"), "one_away"),))
        model = ScriptedModel(['{"words": ["A", "B", "C", "E"]}'])
        LLMSolver(model, one_away_hint=True).choose(obs)
        self.assertIn("which single word is the odd one", model.prompts[0][0]["content"])


class CostTests(unittest.TestCase):
    def test_known_model_cost(self) -> None:
        self.assertEqual(estimate_cost("claude-opus-5-5", 1_000_000, 1_000_000), 24.0)

    def test_deepseek_model_cost(self) -> None:
        self.assertEqual(estimate_cost("deepseek-chat", 1_000_000, 1_000_000), 1.37)

    def test_unknown_model_returns_none(self) -> None:
        self.assertIsNone(estimate_cost("made-up-model", 10, 10))


class RecordingClient:
    """Capture the kwargs passed to ``messages.create``."""

    def __init__(self) -> None:
        self.kwargs: dict = {}
        self.messages = self

    def create(self, **kwargs):
        from types import SimpleNamespace

        self.kwargs = kwargs
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text='{"words": ["A","B","C","D"]}')],
            usage=SimpleNamespace(input_tokens=11, output_tokens=3),
        )


class ProviderWiringTests(unittest.TestCase):
    def test_effort_sent_when_present(self) -> None:
        client = RecordingClient()
        AnthropicChat(effort="high", client=client).complete("sys", [])
        self.assertEqual(client.kwargs["output_config"], {"effort": "high"})

    def test_effort_omitted_when_none(self) -> None:
        client = RecordingClient()
        AnthropicChat(effort=None, client=client).complete("sys", [])
        self.assertNotIn("output_config", client.kwargs)

    def test_deepseek_provider_has_compatible_endpoint(self) -> None:
        deepseek = PROVIDERS["deepseek"]
        self.assertEqual(deepseek["base_url"], "https://api.deepseek.com/anthropic")
        self.assertEqual(deepseek["api_key_env"], "DEEPSEEK_API_KEY")
        self.assertFalse(deepseek["supports_effort"])


class EnvFileTests(unittest.TestCase):
    ENV_TEXT = (
        '# comment\nCONNECTIONS_RL_FAKE_KEY="sk-made-up"\n'
        "EMPTY_LINE_BELOW=\n\nALREADY=new\n"
    )

    def _load(self, environ: dict[str, str]) -> dict[str, str]:
        """Load ENV_TEXT into an isolated copy of ``environ`` and return the result."""
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, environ, clear=True):
            path = Path(tmp) / ".env"
            path.write_text(self.ENV_TEXT, encoding="utf-8")
            load_env_file(path)
            return dict(os.environ)

    def test_loads_keys_without_overriding_existing(self) -> None:
        loaded = self._load({"ALREADY": "original"})
        self.assertEqual(loaded["CONNECTIONS_RL_FAKE_KEY"], "sk-made-up")
        self.assertEqual(loaded["ALREADY"], "original")  # not overridden
        self.assertEqual(loaded["EMPTY_LINE_BELOW"], "")

    def test_a_key_already_in_the_environment_is_kept(self) -> None:
        loaded = self._load({"CONNECTIONS_RL_FAKE_KEY": "from-shell"})
        self.assertEqual(loaded["CONNECTIONS_RL_FAKE_KEY"], "from-shell")

    def test_the_real_environment_is_restored_afterwards(self) -> None:
        before = dict(os.environ)
        self._load({})
        # Compare without assertEqual so a failure never prints the environment.
        self.assertTrue(dict(os.environ) == before, "the real environment changed")

    def test_missing_file_is_a_no_op(self) -> None:
        load_env_file(Path("/no/such/.env"))  # must not raise


RETRY_RULES_TEXT = (
    'Reply with ONLY the JSON object {"reason": "...", "words": [...]} containing '
    "four distinct words copied exactly from the words still in play, none from a "
    "group you already solved and not a combination you already guessed."
)
LEGAL_COLORS = '{"words": ["RED", "BLUE", "GREEN", "GOLD"]}'
LEGAL_ANIMALS = '{"words": ["DOG", "CAT", "HORSE", "SHEEP"]}'


class RetryMessageTests(unittest.TestCase):
    """Each illegal reply is answered with the exact reason it was rejected."""

    def setUp(self) -> None:
        self.env = ConnectionsEnv(load_puzzle(EXAMPLE))
        self.observation = self.env.reset(seed=7)

    def _retry_message(self, illegal: str, legal: str, observation=None) -> str:
        model = ScriptedModel([illegal, legal])
        LLMSolver(model).choose(observation or self.observation)
        return model.prompts[1][-1]["content"]

    def _expected(self, problem: str) -> str:
        return f"That was not a legal guess. {problem} {RETRY_RULES_TEXT}"

    def test_a_reply_with_no_guess(self) -> None:
        self.assertEqual(
            self._retry_message("I am not sure.", LEGAL_COLORS),
            self._expected('Your reply has no JSON object with a "words" list of four strings.'),
        )

    def test_a_guess_with_the_wrong_number_of_words(self) -> None:
        self.assertEqual(
            self._retry_message('{"words": ["RED", "BLUE", "GREEN"]}', LEGAL_COLORS),
            self._expected("A guess needs exactly 4 words, and yours has 3."),
        )

    def test_a_word_not_in_play(self) -> None:
        self.assertEqual(
            self._retry_message('{"words": ["RED", "BLUE", "GREEN", "ZEBRA"]}', LEGAL_COLORS),
            self._expected("These words are not in play: ZEBRA."),
        )

    def test_a_word_in_a_solved_group(self) -> None:
        observation = self.env.step(("RED", "BLUE", "GREEN", "GOLD")).observation
        self.assertEqual(
            self._retry_message('{"words": ["RED", "DOG", "CAT", "HORSE"]}', LEGAL_ANIMALS,
                                observation),
            self._expected("These words are in a group you already solved: RED."),
        )

    def test_a_duplicate_word(self) -> None:
        self.assertEqual(
            self._retry_message('{"words": ["RED", "red", "GREEN", "GOLD"]}', LEGAL_COLORS),
            self._expected("You used the same word more than once: RED."),
        )

    def test_a_combination_already_guessed(self) -> None:
        observation = self.env.step(("RED", "DOG", "APPLE", "CIRCLE")).observation
        self.assertEqual(
            self._retry_message('{"words": ["RED", "DOG", "APPLE", "CIRCLE"]}', LEGAL_COLORS,
                                observation),
            self._expected("You already guessed this combination: RED, DOG, APPLE, CIRCLE."),
        )


class GuessDecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.observation = ConnectionsEnv(load_puzzle(EXAMPLE)).reset(seed=7)

    def test_a_parsed_guess_keeps_its_reason(self) -> None:
        reply = '{"reason": "colors", "words": ["RED", "BLUE", "GREEN", "GOLD"]}'
        _, decision = LLMSolver(ScriptedModel([reply])).choose(self.observation)
        self.assertEqual(decision.rationale, "colors")

    def test_a_parsed_guess_without_a_reason_uses_its_prose(self) -> None:
        reply = f"These are all colors.\n{LEGAL_COLORS}"
        _, decision = LLMSolver(ScriptedModel([reply])).choose(self.observation)
        self.assertEqual(decision.rationale, "These are all colors.")

    def test_a_fallback_guess_has_no_rationale(self) -> None:
        reply = ('These are all fruits. '
                 '{"reason": "fruits", "words": ["APPLE", "BANANA", "BLUE", "ZEBRA"]}')
        _, decision = LLMSolver(ScriptedModel([reply] * 3)).choose(self.observation)
        self.assertEqual(decision.outcome, "fell_back")
        self.assertIsNone(decision.rationale)

    def test_a_fallback_guess_keeps_the_last_reply(self) -> None:
        model = ScriptedModel(["first", "second", "third"])
        _, decision = LLMSolver(model, max_invalid_retries=2).choose(self.observation)
        self.assertEqual(decision.last_reply, "third")
        self.assertEqual(decision.attempts, 3)

    def test_last_reply_and_stop_reason_are_saved(self) -> None:
        model = ScriptedModel([LEGAL_COLORS], stop_reason="end_turn")
        _, decision = LLMSolver(model).choose(self.observation)
        self.assertEqual(decision.last_reply, LEGAL_COLORS)
        self.assertEqual(decision.stop_reason, "end_turn")

    def test_a_cut_off_reply_records_max_tokens_as_the_stop_reason(self) -> None:
        model = ScriptedModel(['{"words": ["RED", "BL'] * 3, stop_reason="max_tokens")
        _, decision = LLMSolver(model).choose(self.observation)
        self.assertEqual(decision.outcome, "fell_back")
        self.assertEqual(decision.stop_reason, "max_tokens")


class TurnRecordTests(unittest.TestCase):
    def _first_turn(self, model) -> dict:
        result = play_puzzle(EXAMPLE, LLMSolver(model, max_invalid_retries=0), seed=7)
        return result["guesses"][0]

    def test_each_turn_records_its_last_reply_and_stop_reason(self) -> None:
        turn = self._first_turn(ScriptedModel([LEGAL_COLORS], stop_reason="end_turn"))
        self.assertEqual(turn["last_reply"], LEGAL_COLORS)
        self.assertEqual(turn["stop_reason"], "end_turn")

    def test_each_turn_keeps_the_keys_the_web_app_and_scripts_read(self) -> None:
        turn = self._first_turn(ScriptedModel([LEGAL_COLORS]))
        for key in ("words", "feedback", "reward", "revealed_color",
                    "attempts", "fell_back", "rationale"):
            self.assertIn(key, turn)
        self.assertIs(turn["fell_back"], False)

    def test_a_fallback_turn_is_marked_and_has_no_rationale(self) -> None:
        turn = self._first_turn(ScriptedModel(['These are fruits. {"words": ["X"]}']))
        self.assertIs(turn["fell_back"], True)
        self.assertIsNone(turn["rationale"])
        self.assertEqual(turn["last_reply"], 'These are fruits. {"words": ["X"]}')


class PromptFingerprintTests(unittest.TestCase):
    def test_is_a_stable_sha256_hex_digest(self) -> None:
        digest = prompt_sha256()
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(digest, prompt_sha256())

    def test_changes_when_the_system_prompt_changes(self) -> None:
        before = prompt_sha256()
        with mock.patch.object(llm_solver, "SYSTEM_PROMPT", "A different prompt."):
            self.assertNotEqual(prompt_sha256(), before)

    def test_changes_when_the_turn_template_changes(self) -> None:
        before = prompt_sha256()
        with mock.patch.object(llm_solver, "REPLY_INSTRUCTION", "Reply somehow."):
            self.assertNotEqual(prompt_sha256(), before)

    def test_changes_when_the_retry_wording_changes(self) -> None:
        before = prompt_sha256()
        with mock.patch.object(llm_solver, "RETRY_RULES", "Try again."):
            self.assertNotEqual(prompt_sha256(), before)


class ErrorSummaryTests(unittest.TestCase):
    def test_summary_counts_error_puzzles_as_not_won(self) -> None:
        won = play_puzzle(EXAMPLE, LLMSolver(PerfectModel(EXAMPLE)), seed=7)
        error = {"puzzle_id": "x", "status": "error", "groups_solved": 0, "mistakes": 0,
                 "turns": 0, "total_reward": 0.0, "guesses": [], "error": "APITimeoutError"}
        report = summarize([won, error])
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["wins"], 1)

    def test_summary_reports_zero_errors_for_a_clean_run(self) -> None:
        won = play_puzzle(EXAMPLE, LLMSolver(PerfectModel(EXAMPLE)), seed=7)
        self.assertEqual(summarize([won])["errors"], 0)


class ResponseClient:
    """A stub client whose ``messages.create`` returns or raises what it is given."""

    def __init__(self, response=None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error
        self.messages = self

    def create(self, **kwargs):
        if self._error is not None:
            raise self._error
        return self._response


def _response(stop_reason, text='{"words": ["A","B","C","D"]}'):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=11, output_tokens=3),
    )


HAS_ANTHROPIC = importlib.util.find_spec("anthropic") is not None


class AnthropicChatTests(unittest.TestCase):
    def test_the_stop_reason_is_recorded(self) -> None:
        chat = AnthropicChat(client=ResponseClient(_response("max_tokens")))
        completion = chat.complete("sys", [])
        self.assertEqual(completion.stop_reason, "max_tokens")
        self.assertEqual(completion.text, '{"words": ["A","B","C","D"]}')

    def test_a_refusal_returns_empty_text_with_its_stop_reason(self) -> None:
        completion = AnthropicChat(client=ResponseClient(_response("refusal"))).complete("s", [])
        self.assertEqual(completion, Completion("", 11, 3, "refusal"))

    def test_a_non_string_stop_reason_is_dropped(self) -> None:
        completion = AnthropicChat(client=ResponseClient(_response(42))).complete("s", [])
        self.assertIsNone(completion.stop_reason)

    @unittest.skipUnless(HAS_ANTHROPIC, "needs the optional anthropic package")
    def test_sdk_errors_become_provider_errors_that_keep_the_cause(self) -> None:
        import anthropic

        sdk_error = anthropic.APITimeoutError(request=None)
        chat = AnthropicChat(client=ResponseClient(error=sdk_error))
        with self.assertRaises(ProviderError) as caught:
            chat.complete("sys", [])
        self.assertIs(caught.exception.__cause__, sdk_error)
        self.assertEqual(str(caught.exception), "APITimeoutError")

    def test_other_errors_are_not_wrapped(self) -> None:
        chat = AnthropicChat(client=ResponseClient(error=KeyError("bug")))
        with self.assertRaises(KeyError):
            chat.complete("sys", [])

    @unittest.skipUnless(HAS_ANTHROPIC, "needs the optional anthropic package")
    def test_the_client_is_built_with_an_explicit_timeout(self) -> None:
        with mock.patch("anthropic.Anthropic") as client_class:
            AnthropicChat(api_key="made-up")
        self.assertEqual(client_class.call_args.kwargs["timeout"], 300.0)

    @unittest.skipUnless(HAS_ANTHROPIC, "needs the optional anthropic package")
    def test_the_timeout_can_be_chosen(self) -> None:
        with mock.patch("anthropic.Anthropic") as client_class:
            AnthropicChat(api_key="made-up", timeout=30.0)
        self.assertEqual(client_class.call_args.kwargs["timeout"], 30.0)


if __name__ == "__main__":
    unittest.main()
