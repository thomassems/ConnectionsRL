"""Play Connections with a language model as the agent.

This is a strong reference agent and upper-bound baseline, not the trainable
RL network. Each turn sends the full game state (remaining words, mistakes
left, and the complete feedback history) to the model and asks for the next
four-word guess. The model never sees the private answer key: it works only
from the same observation the environment exposes to any agent.

The solver is decoupled from the Anthropic SDK through the ``ChatModel``
protocol so the game logic can be exercised offline with a fake model.
Reading replies, checking guesses, talking to the provider and keeping a run
safe from crashes live in the ``llm_reply``, ``llm_guess_check``, ``llm_chat``
and ``llm_run`` modules; their public names are re-exported here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Literal, NoReturn, get_args

from .environment import ConnectionsEnv, GuessRecord, Observation
from .llm_chat import (
    PROVIDERS,
    AnthropicChat,
    ChatModel,
    Completion,
    ProviderError,
)
from .llm_guess_check import (
    FourWords,
    IllegalGuess,
    LegalGuess,
    RejectionReason,
    check_guess,
)
from .llm_reply import extract_rationale, parse_guess, parse_reason, proposed_words
from .llm_run import (
    FreshRun,
    Refusal,
    ResumedRun,
    append_result,
    error_result,
    plan_start,
    progress_path,
    read_git_commit,
    read_progress,
    start_progress,
)
from .puzzle import Group, load_puzzle
from .rewards import RewardConfig

__all__ = [
    "COLORS",
    "PROVIDERS",
    "REPLY_INSTRUCTION",
    "RETRY_RULES",
    "SYSTEM_PROMPT",
    "AnthropicChat",
    "ChatModel",
    "Completion",
    "GuessDecision",
    "LLMSolver",
    "ProviderError",
    "active_one_away",
    "build_parser",
    "build_prompt",
    "estimate_cost",
    "extract_rationale",
    "load_env_file",
    "main",
    "parse_guess",
    "parse_reason",
    "play_puzzle",
    "prompt_sha256",
    "retry_message",
    "run_from_args",
    "summarize",
]

REPO_ROOT = Path(__file__).resolve().parent.parent

# Published API prices in USD per million (input, output) tokens, for the
# rough cost estimate in the report. Unlisted models simply skip the estimate.
# DeepSeek rates are the standard-hours cache-miss prices and change often.
_MODEL_PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
}

SYSTEM_PROMPT = (
    "You are an expert solver of the New York Times Connections puzzle. "
    "Each puzzle has sixteen words that form four hidden groups of four. "
    "Groups can be joined by meaning, category, wordplay, fill-in-the-blank "
    "phrases, or other tricks, and puzzles often include trap words that look "
    "like they belong to more than one group. You get at most four mistakes. "
    "On each turn you are told the words still in play, how many mistakes "
    "remain, and the result of every previous guess. 'Correct' reveals that "
    "group's category. 'One away' means exactly three of the four words share "
    "a group. 'Incorrect' with no 'one away' means at most two were together, "
    "so no other group contains three of those four words. Use that feedback "
    "to deduce the remaining groups. Think it through, then commit to the four "
    "words you are most confident share a group."
)

REPLY_INSTRUCTION = (
    "Choose the four words you are most confident form a group. Reply with "
    "only a JSON object of the form {\"reason\": \"<one short sentence naming "
    "what connects these four>\", \"words\": [\"W1\", \"W2\", \"W3\", \"W4\"]}, "
    "copying four distinct words exactly from the words still in play."
)

RETRY_RULES = (
    "Reply with ONLY the JSON object {\"reason\": \"...\", \"words\": [...]} "
    "containing four distinct words copied exactly from the words still in "
    "play, none from a group you already solved and not a combination you "
    "already guessed."
)

# What the retry message says for each rejection. ``{words}`` is the words the
# reason is about and ``{count}`` is how many words the guess had.
_RETRY_PROBLEMS: dict[RejectionReason, str] = {
    "no_guess": 'Your reply has no JSON object with a "words" list of four strings.',
    "wrong_count": "A guess needs exactly 4 words, and yours has {count}.",
    "not_in_play": "These words are not in play: {words}.",
    "already_solved": "These words are in a group you already solved: {words}.",
    "duplicate_word": "You used the same word more than once: {words}.",
    "repeated_guess": "You already guessed this combination: {words}.",
}


def _format_history(history: tuple[GuessRecord, ...]) -> str:
    if not history:
        return "No guesses yet."
    lines = []
    for turn, record in enumerate(history, 1):
        words = ", ".join(record.words)
        if record.feedback == "correct" and record.revealed_group is not None:
            group = record.revealed_group
            lines.append(
                f"{turn}. [{words}] -> CORRECT ({group.color} group: {group.title})"
            )
        elif record.feedback == "one_away":
            lines.append(f"{turn}. [{words}] -> ONE AWAY (three of these share a group)")
        else:
            lines.append(f"{turn}. [{words}] -> INCORRECT")
    return "\n".join(lines)


def active_one_away(observation: Observation) -> tuple[str, str, str, str] | None:
    """Return the most recent ONE-AWAY guess still worth completing.

    A one-away guess tells you exactly three of its four words share a group.
    That stays actionable only while all four of those words are still in play;
    if one has since been solved into another group, the hint is stale.
    """
    remaining = set(observation.remaining_words)
    for record in reversed(observation.guess_history):
        if record.feedback == "one_away" and set(record.words).issubset(remaining):
            return record.words
    return None


def _one_away_instruction(words: tuple[str, str, str, str]) -> str:
    listed = ", ".join(words)
    return (
        f"\n\nIMPORTANT: Your guess [{listed}] was ONE AWAY, so exactly three of "
        "those four words share a group and one does not belong. Decide which case "
        "you are in:\n"
        "- If you can identify which single word is the odd one, re-try this group "
        "with that one word swapped for another word still in play.\n"
        "- If you CANNOT tell which word doesn't belong, do not keep guessing this "
        "group. Instead, lock in a different group you are highly confident about "
        "first; solving it removes words and often reveals the odd one here.\n"
        "Do not repeat a group you already guessed."
    )


def build_prompt(observation: Observation, one_away_hint: bool = True) -> str:
    """Render one turn's game state as a user message."""
    remaining = ", ".join(observation.remaining_words)
    solved = len(observation.solved_groups)
    hint = ""
    if one_away_hint and (words := active_one_away(observation)) is not None:
        hint = _one_away_instruction(words)
    return (
        f"Words still in play ({len(observation.remaining_words)}): {remaining}\n"
        f"Groups solved: {solved} of 4\n"
        f"Mistakes remaining: {observation.mistakes_left} of 4\n\n"
        f"Guess history:\n{_format_history(observation.guess_history)}\n\n"
        f"{REPLY_INSTRUCTION}{hint}"
    )


def retry_message(rejection: IllegalGuess) -> str:
    """Tell the model exactly why its reply was rejected and how to reply."""
    problem = _RETRY_PROBLEMS[rejection.reason].format(
        words=", ".join(rejection.words), count=len(rejection.words)
    )
    return f"That was not a legal guess. {problem} {RETRY_RULES}"


def _sample_observation() -> Observation:
    """A fixed mid-game state that shows every part of the turn prompt."""
    solved = Group("SAMPLE GROUP", "yellow", ("A1", "A2", "A3", "A4"))
    history = (
        GuessRecord(("A1", "A2", "A3", "A4"), "correct", solved),
        GuessRecord(("B1", "C1", "D1", "B2"), "incorrect"),
        GuessRecord(("B1", "B2", "B3", "C1"), "one_away"),
    )
    remaining = tuple(f"{letter}{number}" for letter in "BCD" for number in range(1, 5))
    return Observation(remaining, (solved,), 2, history, "in_progress")


def prompt_sha256() -> str:
    """Fingerprint every fixed text the model reads.

    This hashes the system prompt, the turn prompt rendered for one fixed
    sample game (with the one-away hint shown) and every retry message. Any
    change in wording gives a new hash. The hint setting is not part of it:
    reports record ``one_away_hint`` on its own.
    """
    rejections = [IllegalGuess(reason, ("WORD",)) for reason in get_args(RejectionReason)]
    texts = [
        SYSTEM_PROMPT,
        build_prompt(_sample_observation(), one_away_hint=True),
        *(retry_message(rejection) for rejection in rejections),
    ]
    return hashlib.sha256(json.dumps(texts).encode("utf-8")).hexdigest()


def _check_reply(text: str, observation: Observation) -> LegalGuess | IllegalGuess:
    words = proposed_words(text)
    return IllegalGuess("no_guess") if words is None else check_guess(words, observation)


def _rationale(text: str) -> str | None:
    return parse_reason(text) or extract_rationale(text)


def _fallback_guess(observation: Observation) -> FourWords:
    guessed = {frozenset(record.words) for record in observation.guess_history}
    for combo in combinations(sorted(observation.remaining_words), 4):
        if frozenset(combo) not in guessed:
            return combo
    raise RuntimeError("no legal guess remains")


GuessOutcome = Literal["parsed", "fell_back"]


@dataclass(frozen=True)
class GuessDecision:
    """How the solver arrived at one guess.

    ``parsed`` means the model's own guess was legal. ``fell_back`` means every
    attempt was illegal, so the solver used the first legal combination; its
    ``rationale`` is then ``None`` because the model's reason was for a
    different guess. ``last_reply`` and ``stop_reason`` describe the final reply.
    """

    outcome: GuessOutcome
    attempts: int
    rationale: str | None
    last_reply: str
    stop_reason: str | None


@dataclass
class LLMSolver:
    """Pick each guess by prompting a ``ChatModel`` and validating its reply."""

    model: ChatModel
    max_invalid_retries: int = 2
    one_away_hint: bool = True
    input_tokens: int = field(default=0, init=False)
    output_tokens: int = field(default=0, init=False)

    def _ask(self, messages: list[dict]) -> Completion:
        completion = self.model.complete(SYSTEM_PROMPT, messages)
        self.input_tokens += completion.input_tokens
        self.output_tokens += completion.output_tokens
        return completion

    def choose(self, observation: Observation) -> tuple[FourWords, GuessDecision]:
        messages = [{"role": "user",
                     "content": build_prompt(observation, self.one_away_hint)}]
        completion = Completion("")
        for attempt in range(1, self.max_invalid_retries + 2):
            completion = self._ask(messages)
            check = _check_reply(completion.text, observation)
            if isinstance(check, LegalGuess):
                return check.words, GuessDecision(
                    "parsed", attempt, _rationale(completion.text),
                    completion.text, completion.stop_reason,
                )
            messages.append({"role": "assistant", "content": completion.text or "(no reply)"})
            messages.append({"role": "user", "content": retry_message(check)})
        return _fallback_guess(observation), GuessDecision(
            "fell_back", self.max_invalid_retries + 1, None,
            completion.text, completion.stop_reason,
        )


def _turn_record(guess: FourWords, decision: GuessDecision, feedback: GuessRecord,
                 reward: float) -> dict:
    return {
        "words": list(guess),
        "feedback": feedback.feedback,
        "reward": reward,
        "revealed_color": feedback.revealed_group.color if feedback.revealed_group else None,
        "attempts": decision.attempts,
        "fell_back": decision.outcome == "fell_back",
        "rationale": decision.rationale,
        "last_reply": decision.last_reply,
        "stop_reason": decision.stop_reason,
    }


def play_puzzle(
    path: Path,
    solver: LLMSolver,
    seed: int,
    rewards: RewardConfig | None = None,
    on_guess=None,
) -> dict:
    """Play one puzzle to completion.

    ``on_guess`` is an optional callback invoked after each resolved guess as
    ``on_guess(guesses_so_far, groups_solved)``, so a caller can report live
    progress while a slow model works.
    """
    puzzle = load_puzzle(path)
    env = ConnectionsEnv(puzzle, rewards)
    observation = env.reset(seed=seed)
    total_reward = 0.0
    guesses: list[dict] = []
    while observation.status == "in_progress":
        guess, decision = solver.choose(observation)
        result = env.step(guess)
        observation = result.observation
        total_reward += result.reward
        guesses.append(_turn_record(guess, decision, observation.guess_history[-1],
                                    result.reward))
        if on_guess is not None:
            on_guess(len(guesses), len(observation.solved_groups))
    return {
        "puzzle_id": puzzle.puzzle_id,
        "status": observation.status,
        "groups_solved": len(observation.solved_groups),
        "mistakes": 4 - observation.mistakes_left,
        "turns": len(guesses),
        "total_reward": round(total_reward, 6),
        "guesses": guesses,
    }


COLORS = ("yellow", "green", "blue", "purple")


def summarize(results: list[dict]) -> dict:
    """Aggregate puzzle results. A puzzle with status ``error`` counts as not won."""
    wins = sum(result["status"] == "won" for result in results)
    color_counts = Counter(
        guess["revealed_color"] for result in results for guess in result["guesses"]
        if guess["revealed_color"] is not None
    )
    count = len(results)
    # Each puzzle has exactly one group of each color, so the number of
    # correctly identified groups of a color, out of `count`, is that color's
    # recognition rate -- the metric where the feature models were weakest
    # (purple).
    solved_by_color = {
        color: {
            "solved": color_counts.get(color, 0),
            "of": count,
            "rate": color_counts.get(color, 0) / count if count else 0.0,
        }
        for color in COLORS
    }
    return {
        "count": count,
        "wins": wins,
        "win_rate": wins / count if count else 0.0,
        "mean_groups_solved": sum(r["groups_solved"] for r in results) / count if count else 0.0,
        "mean_reward": sum(r["total_reward"] for r in results) / count if count else 0.0,
        "solved_groups_by_color": dict(sorted(color_counts.items())),
        "solved_rate_by_color": solved_by_color,
        "fallback_guesses": sum(
            guess["fell_back"] for result in results for guess in result["guesses"]
        ),
        "errors": sum(result["status"] == "error" for result in results),
    }


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    prices = _MODEL_PRICES.get(model)
    if prices is None:
        return None
    input_price, output_price = prices
    return round(input_tokens / 1e6 * input_price + output_tokens / 1e6 * output_price, 4)


def load_env_file(path: Path) -> None:
    """Load ``KEY=VALUE`` lines into ``os.environ`` without overriding it."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _validation_paths(puzzles: Path, split: Path) -> tuple[list[Path], str | None]:
    data = json.loads(split.read_text(encoding="utf-8"))
    manifest = puzzles / "manifest.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None
    if digest is not None and data.get("manifest_sha256") not in (None, digest):
        raise ValueError("split manifest hash does not match puzzle collection")
    return [puzzles / f"{name}.json" for name in data["splits"]["validation"]], digest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--puzzles", type=Path, default=Path("data/puzzles/nyt"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/nyt-v1.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/llm_validation.json"))
    parser.add_argument("--provider", default="deepseek", choices=sorted(PROVIDERS),
                        help="which Anthropic-format API to call")
    parser.add_argument("--model", help="model id (defaults to the provider's)")
    parser.add_argument("--effort", default="medium",
                        choices=["low", "medium", "high", "xhigh", "max"],
                        help="reasoning effort; ignored by providers that lack it")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float,
                        help="sampling temperature 0-1; omitted uses the API default")
    parser.add_argument("--max-invalid-retries", type=int, default=2)
    parser.add_argument("--no-one-away-hint", dest="one_away_hint", action="store_false",
                        help="disable the keep-3-swap-1 nudge after a one-away result")
    parser.add_argument("--env-file", type=Path, default=Path(".env"),
                        help="file of KEY=VALUE lines to load before reading the API key")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit", type=int,
                        help="play only the first N validation puzzles")
    parser.add_argument("--puzzle", type=Path,
                        help="play a single puzzle file instead of the validation split")
    parser.add_argument("--resume", action="store_true",
                        help="continue the run saved in the output's .partial.jsonl file, "
                             "skipping puzzles it already finished")
    return parser


def _model_and_effort(args: argparse.Namespace) -> tuple[str, str | None]:
    provider = PROVIDERS[args.provider]
    effort = args.effort if provider["supports_effort"] else None
    return args.model or provider["default_model"], effort


def _puzzle_paths(args: argparse.Namespace,
                  fail: Callable[[str], NoReturn]) -> tuple[list[Path], str | None]:
    if args.puzzle is not None:
        return [args.puzzle], None
    paths, manifest_hash = _validation_paths(args.puzzles, args.split)
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        fail("no puzzles to play")
    return paths, manifest_hash


def _run_metadata(args: argparse.Namespace, manifest_hash: str | None,
                  git_commit: str, created_at: str) -> dict:
    """Everything needed to tie a report to the settings and code that made it."""
    model, effort = _model_and_effort(args)
    return {
        "agent": "llm",
        "provider": args.provider,
        "model": model,
        "effort": effort,
        "temperature": args.temperature,
        "one_away_hint": args.one_away_hint,
        "seed": args.seed,
        "split": "validation" if args.puzzle is None else "single",
        "test_count_used": 0,
        "manifest_sha256": manifest_hash,
        "max_tokens": args.max_tokens,
        "max_invalid_retries": args.max_invalid_retries,
        "prompt_sha256": prompt_sha256(),
        "git_commit": git_commit,
        "created_at": created_at,
    }


def _play_counting_tokens(path: Path, puzzle_id: str, solver: LLMSolver, seed: int) -> dict:
    """Play one puzzle and add its token counts; a provider error becomes an error result."""
    input_before, output_before = solver.input_tokens, solver.output_tokens
    try:
        result = play_puzzle(path, solver, seed)
    except ProviderError as error:
        result = error_result(puzzle_id, error)
    return {
        **result,
        "input_tokens": solver.input_tokens - input_before,
        "output_tokens": solver.output_tokens - output_before,
    }


def _play_all(paths: list[Path], solver: LLMSolver, seed: int,
              finished: dict[str, dict], record: Callable[[dict], None]) -> list[dict]:
    """Play every puzzle not already finished, recording each result as it ends."""
    results = []
    for position, path in enumerate(paths, 1):
        puzzle_id = load_puzzle(path).puzzle_id
        if puzzle_id in finished:
            results.append(finished[puzzle_id])
            continue
        result = _play_counting_tokens(path, puzzle_id, solver, seed)
        record(result)
        results.append(result)
        print(f"Played {position}/{len(paths)}: {puzzle_id} "
              f"({result['status']}, {result['groups_solved']}/4)", flush=True)
    return results


def _final_report(metadata: dict, results: list[dict]) -> dict:
    input_tokens = sum(result.get("input_tokens", 0) for result in results)
    output_tokens = sum(result.get("output_tokens", 0) for result in results)
    return {
        **summarize(results),
        **metadata,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": estimate_cost(metadata["model"], input_tokens, output_tokens),
        "results": results,
    }


def _print_summary(report: dict, output: Path) -> None:
    cost = report["estimated_cost_usd"]
    print(
        f"Wins: {report['wins']}/{report['count']} ({report['win_rate']:.1%}); "
        f"mean groups: {report['mean_groups_solved']:.2f}; "
        f"mean reward: {report['mean_reward']:+.2f}"
        + (f"; errors: {report['errors']}" if report["errors"] else "")
        + (f"; est. cost ${cost:.2f}" if cost is not None else "")
    )
    print(f"Saved report to {output}")


def run_from_args(
    args: argparse.Namespace,
    chat: ChatModel,
    *,
    git_commit: str,
    created_at: str,
    fail: Callable[[str], NoReturn],
) -> int:
    """Play the chosen puzzles with ``chat`` and write the report.

    Each finished puzzle is appended to the progress file first, so a crash
    loses at most the puzzle in play. ``fail`` reports a setup problem and
    does not return (the CLI passes ``parser.error``).
    """
    paths, manifest_hash = _puzzle_paths(args, fail)
    metadata = _run_metadata(args, manifest_hash, git_commit, created_at)
    log = progress_path(args.output)
    start = plan_start(read_progress(log), metadata, args.resume, log)
    if isinstance(start, Refusal):
        fail(start.reason)
    if isinstance(start, FreshRun):
        start_progress(log, start.metadata)
    finished = start.finished if isinstance(start, ResumedRun) else {}
    solver = LLMSolver(chat, max_invalid_retries=args.max_invalid_retries,
                       one_away_hint=args.one_away_hint)
    results = _play_all(paths, solver, args.seed, finished,
                        lambda result: append_result(log, result))
    report = _final_report(start.metadata, results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report, args.output)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    provider = PROVIDERS[args.provider]
    model, effort = _model_and_effort(args)
    load_env_file(args.env_file)
    api_key = os.environ.get(provider["api_key_env"])
    if not api_key:
        parser.error(
            f"set {provider['api_key_env']} (in the environment or {args.env_file}) "
            f"to call the {args.provider} API"
        )
    chat = AnthropicChat(
        model=model, max_tokens=args.max_tokens, effort=effort,
        temperature=args.temperature,
        base_url=provider["base_url"], api_key=api_key,
    )
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    return run_from_args(args, chat, git_commit=read_git_commit(REPO_ROOT),
                         created_at=created_at, fail=parser.error)


if __name__ == "__main__":
    raise SystemExit(main())
