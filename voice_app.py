"""Voice mock interviewer — the complete loop.

    mic -> Deepgram STT -> interview brain (OpenRouter/Groq) -> Deepgram TTS -> speaker

with VAD turn-taking and barge-in from FastRTC. Say "end the interview" and it closes out,
grades the transcript, shows the scorecard on screen and writes it to interview_feedback.md.

Runs on its own port: FastRTC pins gradio<6, so keep this separate from app.py (gradio 6).

Setup (see .env.example):

    DEEPGRAM_API_KEY=...          # required, for speech
    OPENROUTER_API_KEY=...        # or GROQ_API_KEY
    PROFILE_FILES=resume.pdf      # comma-separated; pdf/docx/md/txt
    JD_FILE=job.txt

    python voice_app.py           # http://localhost:7861
"""

import logging
import os
from pathlib import Path

from dataloader import convert_uploaded_documents
from interview import chat_model, make_interviewer, resolve_provider
from scorecard import score_interview
from voice import build_voice_stream

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("voice-interview")

THREAD_ID = "voice-interview"
FEEDBACK_FILE = Path("interview_feedback.md")


def _load_profile() -> str:
    """Convert the candidate's documents to Markdown with the app's existing loader."""
    paths = [p.strip() for p in os.getenv("PROFILE_FILES", "").split(",") if p.strip()]
    if not paths:
        raise SystemExit("Set PROFILE_FILES to your resume/profile file(s), comma-separated.")
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit(f"Profile file(s) not found: {', '.join(missing)}")
    return convert_uploaded_documents(paths)


def _load_jd() -> str:
    path = os.getenv("JD_FILE", "").strip()
    if not path:
        raise SystemExit("Set JD_FILE to a text file holding the target job description.")
    if not Path(path).exists():
        raise SystemExit(f"Job description file not found: {path}")
    jd = Path(path).read_text(encoding="utf-8").strip()
    if not jd:
        raise SystemExit(f"Job description file is empty: {path}")
    return jd


def main() -> None:
    profile, jd = _load_profile(), _load_jd()
    logger.info("Loaded profile (%d chars) and job description (%d words)", len(profile), len(jd.split()))

    # Probe providers once with a tiny request before opening the mic: a free tier that has
    # hit its daily cap only fails on a real call, and finding out mid-interview kills it.
    provider = resolve_provider()
    logger.info("Interview LLM: %s / %s", provider.name, provider.model)

    interviewer = make_interviewer(chat_model(provider), profile, jd)
    # Scoring is a one-off at the end, so latency does not matter and it needs real output room.
    scoring_llm = chat_model(provider, max_tokens=2000)

    def on_turn_end(answer: str, reply: str, thread_id: str) -> str | None:
        """Once the candidate ends the interview, grade it and show the report (never spoken)."""
        if not interviewer.ended(thread_id):
            return None
        logger.info("Interview ended — grading transcript…")
        report = score_interview(scoring_llm, interviewer.transcript(thread_id), jd)
        FEEDBACK_FILE.write_text(report, encoding="utf-8")
        logger.info("Scorecard written to %s", FEEDBACK_FILE.resolve())
        return report

    stream = build_voice_stream(interviewer, thread_id=THREAD_ID, on_turn_end=on_turn_end)
    stream.ui.launch(server_name="0.0.0.0", server_port=7861)


if __name__ == "__main__":
    main()
