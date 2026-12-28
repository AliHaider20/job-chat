"""Tests for the interview scorecard — scoring arithmetic and rendering, no LLM."""

from scorecard import (
    AnswerNote,
    InterviewScorecard,
    format_scorecard,
    format_transcript,
    overall,
    score_interview,
)


def _card(**overrides) -> InterviewScorecard:
    base = dict(
        communication=5,
        technical_depth=4,
        star_structure=3,
        role_fit=2,
        strengths=["Clear examples"],
        gaps=["Vague on metrics"],
        per_answer=[AnswerNote(question="Tell me about X", assessment="Solid", improvement="Add numbers")],
        top_improvement="Quantify your results.",
    )
    return InterviewScorecard(**{**base, **overrides})


def test_overall_is_the_mean_of_the_four_dimensions():
    assert overall(_card()) == 3.5  # (5+4+3+2)/4


def test_overall_handles_all_equal():
    assert overall(_card(communication=4, technical_depth=4, star_structure=4, role_fit=4)) == 4.0


def test_format_scorecard_shows_derived_overall_and_sections():
    out = format_scorecard(_card())
    assert "3.5 / 5" in out                      # computed, not model-supplied
    assert "Communication" in out and "5/5" in out
    assert "Clear examples" in out
    assert "Vague on metrics" in out
    assert "Tell me about X" in out and "Add numbers" in out
    assert "Quantify your results." in out


def test_format_scorecard_handles_empty_lists():
    out = format_scorecard(_card(strengths=[], gaps=[], per_answer=[]))
    assert out.count("_None recorded._") == 2
    assert "Answer notes" not in out


def test_format_transcript_labels_speakers():
    out = format_transcript([("interviewer", "Hello"), ("candidate", "Hi there")])
    assert "Interviewer: Hello" in out
    assert "Candidate: Hi there" in out


def test_score_interview_with_no_history_does_not_call_the_model():
    # llm=None proves no model call happens on an empty transcript.
    assert score_interview(None, [], "JD") == "No interview to score yet."
