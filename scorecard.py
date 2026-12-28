"""End-of-interview scorecard.

Same split as ats.py: the model judges each dimension, Python computes the overall score and
renders the report. Averaging is arithmetic, which is exactly what language models are
unreliable at, so it is never asked of the model.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

SCORE_FIELDS = ("communication", "technical_depth", "star_structure", "role_fit")

_LABELS = {
    "communication": "Communication",
    "technical_depth": "Technical depth",
    "star_structure": "Structure (STAR)",
    "role_fit": "Fit for the role",
}


class AnswerNote(BaseModel):
    question: str = Field(description="The interviewer question, abbreviated to one line.")
    assessment: str = Field(description="One sentence on how the candidate's answer landed.")
    improvement: str = Field(description="One concrete thing that would have made it stronger.")


class InterviewScorecard(BaseModel):
    """Assessment of a mock interview transcript against the target role."""

    communication: int = Field(ge=1, le=5, description="Clarity, concision and structure of speech.")
    technical_depth: int = Field(ge=1, le=5, description="Depth and correctness on role-relevant topics.")
    star_structure: int = Field(ge=1, le=5, description="Use of situation, task, action, result in examples.")
    role_fit: int = Field(ge=1, le=5, description="Evidence of fit against this job description.")
    strengths: list[str] = Field(description="What the candidate genuinely did well, most important first.")
    gaps: list[str] = Field(description="Weaknesses an interviewer would flag, most important first.")
    per_answer: list[AnswerNote] = Field(
        default_factory=list,
        description="Per-question notes for the answers most worth revisiting.",
    )
    top_improvement: str = Field(description="The single highest-value change before the real interview.")


def overall(scorecard: InterviewScorecard) -> float:
    """Mean of the four dimensions — computed here, never by the model."""
    return sum(getattr(scorecard, field) for field in SCORE_FIELDS) / len(SCORE_FIELDS)


def _bar(score: int) -> str:
    return "●" * score + "○" * (5 - score)


def format_scorecard(scorecard: InterviewScorecard) -> str:
    """Render the scorecard as markdown, with the overall score derived from the dimensions."""
    lines = [
        f"## Interview scorecard — {overall(scorecard):.1f} / 5",
        "",
    ]
    for field in SCORE_FIELDS:
        score = getattr(scorecard, field)
        lines.append(f"- **{_LABELS[field]}** {_bar(score)} {score}/5")

    lines += ["", "### Strengths", ""]
    lines += [f"- {s}" for s in scorecard.strengths] or ["_None recorded._"]

    lines += ["", "### Gaps", ""]
    lines += [f"- {g}" for g in scorecard.gaps] or ["_None recorded._"]

    if scorecard.per_answer:
        lines += ["", "### Answer notes", ""]
        for i, note in enumerate(scorecard.per_answer, 1):
            lines += [
                f"{i}. **{note.question}**",
                f"   - {note.assessment}",
                f"   - _Better:_ {note.improvement}",
            ]

    lines += ["", "### Do this first", "", scorecard.top_improvement]
    return "\n".join(lines)


def format_transcript(history: list[tuple[str, str]]) -> str:
    """Turn the interview history into a plain transcript for the grader."""
    speakers = {"candidate": "Candidate", "interviewer": "Interviewer"}
    return "\n\n".join(f"{speakers.get(who, who)}: {text}" for who, text in history)


_GRADER_PROMPT = (
    "You are an experienced interview coach. Grade the mock interview transcript below "
    "against the target role. Be specific and honest: cite what the candidate actually said. "
    "Score each dimension from 1 to 5. Do not compute an overall score — it is calculated "
    "separately. Never invent experience the candidate did not mention."
)


def score_interview(llm, history: list[tuple[str, str]], job_description: str) -> str:
    """Grade a finished interview and return the rendered markdown report."""
    if not history:
        return "No interview to score yet."

    structured = llm.with_structured_output(InterviewScorecard)
    scorecard = structured.invoke([
        SystemMessage(content=_GRADER_PROMPT),
        HumanMessage(content=(
            f"<job_description>\n{job_description}\n</job_description>\n\n"
            f"<transcript>\n{format_transcript(history)}\n</transcript>"
        )),
    ])
    return format_scorecard(scorecard)
