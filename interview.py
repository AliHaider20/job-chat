"""The interview brain: phase-driven questions grounded in the candidate's profile and the JD.

`make_interviewer(...)` returns an `Interviewer` — a callable matching voice.Brain, so voice.py
streams its output straight to TTS — which also exposes the transcript for end-of-interview
scoring. The LLM is injected; phase progression and message building are pure and unit-tested.

Per-thread state lives in memory, which is fine for a single-user voice session. The main Gradio
app's checkpointer isn't reused because the voice app runs as a separate process (FastRTC pins
gradio<6).
"""

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config import OPENROUTER_BASE_URL, ConfigError, PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

PHASES = ("intro", "behavioral", "technical", "role-specific", "candidate-questions", "wrap")

# All three providers speak the OpenAI chat-completions protocol, so one client covers them.
# Model defaults are fast and NON-reasoning on purpose: a spoken turn must come back in
# seconds, and a reasoning model spends its budget on hidden chain-of-thought instead
# (measured: gemini-3.5-flash took 13-23s for ~15 tokens; gemini-3-flash-preview ~2.5s).
PROVIDER_BASE_URLS = {
    "openrouter": OPENROUTER_BASE_URL,
    "groq": "https://api.groq.com/openai/v1",
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
}
PROVIDER_DEFAULT_MODELS = {
    "openrouter": "nvidia/nemotron-3.5-lightning:free",
    "groq": "llama-3.3-70b-versatile",
    "google": "gemini-3-flash-preview",
}
# Precedence when INTERVIEW_PROVIDER is not set: the first one with a key wins.
PROVIDER_ORDER = ("openrouter", "groq", "google")


@dataclass(frozen=True)
class ProviderChoice:
    name: str
    api_key: str
    base_url: str
    model: str


def provider_candidates(keys: dict[str, str], forced: str = "",
                        model_override: str = "") -> list[ProviderChoice]:
    """Every provider we hold a key for, best first — the fallback order.

    `forced` (INTERVIEW_PROVIDER) pins exactly one; otherwise PROVIDER_ORDER decides, so
    OpenRouter is tried first whenever its key is present.
    """
    if forced and forced not in PROVIDER_ORDER:
        raise ConfigError(
            f"INTERVIEW_PROVIDER must be one of {', '.join(PROVIDER_ORDER)}; got {forced!r}."
        )
    names = (forced,) if forced else PROVIDER_ORDER
    candidates = [
        ProviderChoice(
            name=name,
            api_key=keys[name],
            base_url=PROVIDER_BASE_URLS[name],
            model=model_override or PROVIDER_DEFAULT_MODELS[name],
        )
        for name in names if keys.get(name)
    ]
    if candidates:
        return candidates
    if forced:
        raise ConfigError(f"INTERVIEW_PROVIDER={forced} but its API key is not set.")
    raise ConfigError(
        "No interview LLM key. Set OPENROUTER_API_KEY (preferred), GROQ_API_KEY, "
        "or GOOGLE_AI_STUDIO_API_KEY."
    )


def select_provider(keys: dict[str, str], forced: str = "", model_override: str = "") -> ProviderChoice:
    """The preferred provider, ignoring availability."""
    return provider_candidates(keys, forced, model_override)[0]


def chat_model(choice: ProviderChoice, max_tokens: int = 300):
    """An OpenAI-protocol client for one provider. All three speak it, so one class covers them."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        api_key=choice.api_key,
        base_url=choice.base_url,
        model=choice.model,
        temperature=0.4,  # natural phrasing without inventing detail
        max_tokens=max_tokens,
    )


def probe(choice: ProviderChoice) -> str | None:
    """Send a tiny request. None means the provider answered; otherwise the error text.

    Cheap insurance: a free tier that has hit its daily cap only reveals itself on a real
    call, and discovering that mid-interview kills the session.
    """
    try:
        chat_model(choice, max_tokens=16).invoke([HumanMessage(content="ping")])
        return None
    except Exception as exc:  # noqa: BLE001 - any failure means "try the next provider"
        return str(exc)


def resolve_provider(verify: bool = True, *, keys: dict[str, str] | None = None,
                     forced: str | None = None, model_override: str | None = None,
                     probe_fn=probe) -> ProviderChoice:
    """Return the first provider that actually answers, falling back down PROVIDER_ORDER."""
    if keys is None:
        settings = get_settings(require_api_key=False)
        keys = {
            "openrouter": settings.openrouter_api_key,
            "groq": settings.groq_api_key,
            "google": settings.google_api_key,
        }
    if forced is None:
        forced = os.getenv("INTERVIEW_PROVIDER", "")
    if model_override is None:
        model_override = os.getenv("INTERVIEW_MODEL", "")

    candidates = provider_candidates(keys, forced.strip().lower(), model_override.strip())
    if not verify:
        return candidates[0]

    failures = []
    for choice in candidates:
        error = probe_fn(choice)
        if error is None:
            logger.info("[interview] provider=%s model=%s ready", choice.name, choice.model)
            return choice
        failures.append(f"{choice.name} ({choice.model}): {error[:200]}")
        logger.warning("[interview] %s is not usable, trying the next provider. %s",
                       choice.name, error[:300])
    raise ConfigError("No interview LLM provider answered.\n  " + "\n  ".join(failures))

_SKILL_PATH = PROJECT_ROOT / "skills" / "interview-system.md"

# Sent when there is nothing from the candidate yet, so every provider gets a user turn.
KICKOFF = "Please begin the interview."

# shortcut: plain phrase matching, not intent classification. Upgrade if it misses real
# requests or fires on an answer that merely mentions ending something.
_END_PHRASES = (
    "end the interview", "end interview", "finish the interview", "finish interview",
    "stop the interview", "wrap up the interview", "that's all for me", "that concludes",
)


def is_end_request(text: str) -> bool:
    """True when the candidate asks to finish, so we close out and score."""
    low = (text or "").lower()
    return any(phrase in low for phrase in _END_PHRASES)


def _system_prompt() -> str:
    return _SKILL_PATH.read_text(encoding="utf-8").strip()


@dataclass
class _Session:
    phase_index: int = 0
    asked_in_phase: int = 0
    ended: bool = False
    history: list[tuple[str, str]] = field(default_factory=list)  # ("candidate"|"interviewer", text)


def advance_phase(session: _Session, max_per_phase: int) -> None:
    """After `max_per_phase` questions in the current phase, move to the next (never past wrap)."""
    if session.asked_in_phase >= max_per_phase and session.phase_index < len(PHASES) - 1:
        session.phase_index += 1
        session.asked_in_phase = 0


def build_messages(system: str, profile: str, jd: str, phase: str,
                   history: list[tuple[str, str]], answer: str) -> list:
    """Assemble the LLM messages for one interviewer turn."""
    context = (
        f"Current phase: {phase}.\n\n"
        f"<candidate_profile>\n{profile}\n</candidate_profile>\n\n"
        f"<job_description>\n{jd}\n</job_description>"
    )
    messages = [SystemMessage(content=f"{system}\n\n{context}")]
    for speaker, text in history:
        messages.append(HumanMessage(content=text) if speaker == "candidate" else AIMessage(content=text))
    if answer.strip():
        messages.append(HumanMessage(content=answer))
    if not any(isinstance(m, HumanMessage) for m in messages):
        # Gemini rejects a request with no user turn ("contents is not specified"), and the
        # opening turn genuinely has nothing from the candidate yet.
        messages.append(HumanMessage(content=KICKOFF))
    return messages


def _chunk_text(chunk) -> str:
    """Pull text from a streamed LLM chunk, whichever content shape it uses."""
    return str(getattr(chunk, "text", None) or getattr(chunk, "content", "") or "")


CLOSING_LINE = "Thank you, that concludes our interview. Your written feedback is on screen."


class Interviewer:
    """Callable interview brain (voice.Brain) with transcript access for scoring."""

    def __init__(self, llm, profile: str, job_description: str, max_per_phase: int = 3):
        self.llm = llm
        self.profile = profile
        self.job_description = job_description
        self.max_per_phase = max_per_phase
        self.system = _system_prompt()
        self._sessions: dict[str, _Session] = {}

    def _session(self, thread_id: str) -> _Session:
        return self._sessions.setdefault(thread_id, _Session())

    def transcript(self, thread_id: str) -> list[tuple[str, str]]:
        return list(self._session(thread_id).history)

    def ended(self, thread_id: str) -> bool:
        return self._session(thread_id).ended

    def __call__(self, answer: str, thread_id: str) -> Iterator[str]:
        session = self._session(thread_id)
        if answer.strip():
            session.history.append(("candidate", answer))

        if is_end_request(answer):
            session.ended = True
            session.history.append(("interviewer", CLOSING_LINE))
            logger.info("[interview] thread=%s ended at candidate's request", thread_id)
            yield CLOSING_LINE
            return

        phase = PHASES[session.phase_index]
        logger.info("[interview] thread=%s phase=%s asked=%d", thread_id, phase, session.asked_in_phase)

        reply = ""
        for chunk in self.llm.stream(build_messages(self.system, self.profile, self.job_description,
                                                    phase, session.history, answer)):
            piece = _chunk_text(chunk)
            if piece:
                reply += piece
                yield piece

        session.history.append(("interviewer", reply))
        session.asked_in_phase += 1
        advance_phase(session, self.max_per_phase)  # takes effect on the next turn


def make_interviewer(llm, profile: str, job_description: str, max_per_phase: int = 3) -> Interviewer:
    return Interviewer(llm, profile, job_description, max_per_phase)


def build_interview_llm(max_tokens: int = 300, verify: bool = True):
    """Convenience: resolve a working provider and return a client on it.

    Defined here (rather than reusing graph.build_llm) so the voice app never imports graph.py
    and therefore never pulls in langgraph. Short max_tokens keeps spoken turns fast. Callers
    needing two clients should use resolve_provider() once, then chat_model(), to probe once.
    """
    return chat_model(resolve_provider(verify), max_tokens)
