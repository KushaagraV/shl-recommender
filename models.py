"""
Pydantic models — non-negotiable schema enforcement.

Every field here maps 1-to-1 to the API contract described in the spec:

POST /chat
  Request  → ChatRequest
  Response → ChatResponse   (strict, no extra keys allowed)
"""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator


# ── Incoming message ─────────────────────────────────────────────────────────

class Message(BaseModel):
    """A single turn in the conversation history."""

    role: Literal["user", "assistant"] = Field(
        ...,
        description="Who sent this message: 'user' or 'assistant'.",
    )
    content: str = Field(
        ...,
        min_length=1,
        description="The text of the message. Must be non-empty.",
    )

    model_config = {"extra": "forbid"}


# ── Request body ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """
    Stateless chat request.

    The caller MUST send the entire conversation history on every call.
    No session state is stored server-side.
    """

    messages: list[Message] = Field(
        ...,
        min_length=1,
        description="Full conversation history, ordered oldest-first.",
    )

    @field_validator("messages")
    @classmethod
    def last_message_must_be_user(cls, msgs: list[Message]) -> list[Message]:
        if msgs and msgs[-1].role != "user":
            raise ValueError("The last message in 'messages' must have role='user'.")
        return msgs

    model_config = {"extra": "forbid"}


# ── Response body ─────────────────────────────────────────────────────────────

class Recommendation(BaseModel):
    """
    A single SHL assessment recommendation.

    Matches catalog fields exactly:
      name      → exact product name from the SHL catalog
      url       → official catalog URL (must originate from the scraped catalog)
      test_type → primary type code for this assessment (K / P / A / B / C / E / S)
    """

    name: str = Field(
        ...,
        min_length=1,
        description="Exact product name as it appears in the SHL catalog.",
    )
    url: str = Field(
        ...,
        pattern=r"^https://www\.shl\.com/",
        description="Absolute SHL catalog URL for this assessment.",
    )
    test_type: str = Field(
        ...,
        description=(
            "Primary assessment type code. Common values: "
            "K=Knowledge, P=Personality, A=Ability, B=Biodata/SJT, "
            "C=Competency, E=Exercise, S=Simulation."
        ),
    )

    model_config = {"extra": "forbid"}


class ChatResponse(BaseModel):
    """
    Non-negotiable response schema.

    Deviating from this schema causes the automated evaluator to reject the response.

    Fields
    ------
    reply
        The agent's conversational reply to the user.  Always present.
    recommendations
        Empty list  → agent is still gathering context or refusing.
        1–10 items  → agent has committed to a shortlist.
    end_of_conversation
        True only when the agent has committed to a final shortlist and the
        task is complete.  False in all other turns.
    """

    reply: str = Field(
        ...,
        min_length=1,
        description="The agent's text reply to the user.",
    )
    recommendations: list[Recommendation] = Field(
        default_factory=list,
        description="0–10 SHL assessment recommendations.",
    )
    end_of_conversation: bool = Field(
        ...,
        description="True only when the agent has produced its final shortlist.",
    )

    @field_validator("recommendations")
    @classmethod
    def cap_recommendations(cls, recs: list[Recommendation]) -> list[Recommendation]:
        if len(recs) > 10:
            raise ValueError(
                f"'recommendations' must contain at most 10 items, got {len(recs)}."
            )
        return recs

    model_config = {"extra": "forbid"}


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
