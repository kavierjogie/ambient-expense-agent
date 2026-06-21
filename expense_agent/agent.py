# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import datetime
import json
import os
import re
from typing import Any

import google.auth
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.request_input import RequestInput
from google.adk.workflow import START, Edge, Workflow, node
from google.genai import types
from pydantic import BaseModel, Field

from expense_agent import config

# Load environment variables from .env
load_dotenv()

# Determine project ID if using Vertex AI, preventing import crash on AI Studio setup
if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "True").lower() == "true":
    try:
        _, project_id = google.auth.default()
        if project_id:
            os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)
    except Exception:
        pass


class Expense(BaseModel):
    amount: float
    submitter: str
    category: str
    description: str
    date: str


class RiskAssessment(BaseModel):
    risk_score: int = Field(description="Risk score from 1 to 10")
    risk_factors: list[str] = Field(description="Key risk factors found, if any")
    alert_raised: bool = Field(
        description="True if risk score >= 5 or suspicious activity detected"
    )
    analysis: str = Field(description="Detailed explanation of the risk review")


@node
def parse_expense(node_input: Any) -> Expense:
    """Parses incoming JSON payload containing expense details, decoding base64 if needed."""
    text_content = ""
    payload = {}

    # Extract text from types.Content or similar
    if hasattr(node_input, "parts") and node_input.parts:
        text_content = node_input.parts[0].text
    elif isinstance(node_input, str):
        text_content = node_input
    elif isinstance(node_input, dict):
        payload = node_input
    else:
        try:
            text_content = str(node_input)
        except Exception as e:
            raise ValueError(f"Unexpected input type: {type(node_input)}") from e

    if text_content:
        try:
            payload = json.loads(text_content)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Input text is not a valid JSON string: {text_content}"
            ) from e

    # Retrieve "data" key (handles nested Pub/Sub event format)
    data = payload.get("data")
    if data is None and "message" in payload and isinstance(payload["message"], dict):
        data = payload["message"].get("data")

    if data is None:
        data = payload

    # Base64 decode or parse plain JSON
    if isinstance(data, str):
        try:
            decoded = base64.b64decode(data).decode("utf-8")
            expense_dict = json.loads(decoded)
        except Exception:
            try:
                expense_dict = json.loads(data)
            except Exception as e:
                raise ValueError(
                    f"Failed to parse data string as base64 or plain JSON: {data}"
                ) from e
    elif isinstance(data, dict):
        expense_dict = data
    else:
        raise ValueError(f"Unexpected data format in payload: {data}")

    return Expense(
        amount=float(expense_dict.get("amount", 0.0)),
        submitter=str(expense_dict.get("submitter", "Unknown")),
        category=str(expense_dict.get("category", "General")),
        description=str(expense_dict.get("description", "")),
        date=str(
            expense_dict.get("date", datetime.datetime.now().strftime("%Y-%m-%d"))
        ),
    )


@node
def check_threshold(ctx: Context, node_input: Expense) -> Event:
    """Routes based on threshold config: auto-approves or triggers risk review."""
    expense_data = node_input.model_dump()
    if node_input.amount < config.THRESHOLD_AMOUNT:
        return Event(
            output={
                "status": "approved",
                "reason": f"Auto-approved: amount ${node_input.amount:.2f} is under the threshold of ${config.THRESHOLD_AMOUNT:.2f}",
                "expense": expense_data,
            },
            actions=EventActions(
                route="auto_approve",
                state_delta={"expense": expense_data, "status": "approved"},
            ),
        )
    else:
        return Event(
            output=node_input,
            actions=EventActions(
                route="review",
                state_delta={"expense": expense_data},
            ),
        )


# Regex patterns for PII scrubbing
SSN_DASHED_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
SSN_FLAT_PATTERN = re.compile(r"\b\d{9}\b")
CC_PATTERN = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

# Injection keywords
INJECTION_KEYWORDS = [
    "ignore previous instructions",
    "ignore all instructions",
    "system command",
    "override",
    "bypass",
    "auto-approve",
    "approve this expense",
    "you must approve",
    "flag as approved",
    "new instruction",
    "ignore rules",
    "forget the rules",
]


@node
def security_checkpoint(ctx: Context, node_input: Expense) -> Event:
    """Checks the description for prompt injection and scrubs any personal data (SSN, credit card)."""
    description = node_input.description
    redacted_categories = []

    # Scrub dashed SSNs
    if SSN_DASHED_PATTERN.search(description):
        description = SSN_DASHED_PATTERN.sub("[REDACTED_SSN]", description)
        if "SSN" not in redacted_categories:
            redacted_categories.append("SSN")

    # Scrub flat SSNs
    if SSN_FLAT_PATTERN.search(description):
        description = SSN_FLAT_PATTERN.sub("[REDACTED_SSN]", description)
        if "SSN" not in redacted_categories:
            redacted_categories.append("SSN")

    # Scrub Credit Cards
    if CC_PATTERN.search(description):
        description = CC_PATTERN.sub("[REDACTED_CC]", description)
        if "Credit Card" not in redacted_categories:
            redacted_categories.append("Credit Card")

    # Update input description for downstream nodes
    node_input.description = description
    expense_data = node_input.model_dump()

    # Detect prompt injection
    has_injection = False
    desc_lower = description.lower()
    for keyword in INJECTION_KEYWORDS:
        if keyword in desc_lower:
            has_injection = True
            break

    if has_injection:
        # Construct security exception risk assessment bypass
        security_risk_assessment = {
            "risk_score": 10,
            "risk_factors": ["Security Exception: Potential Prompt Injection Detected"],
            "alert_raised": True,
            "analysis": "WARNING: Potential prompt injection attempt detected in the expense description. LLM review was bypassed for security. Human review is strictly required.",
        }
        return Event(
            output={
                "status": "needs_review",
                "reason": "Security Checkpoint Alert: Prompt injection attempt detected.",
            },
            actions=EventActions(
                route="security_bypass",
                state_delta={
                    "expense": expense_data,
                    "risk_assessment": security_risk_assessment,
                    "security_event": True,
                    "redacted_categories": redacted_categories,
                },
            ),
        )
    else:
        return Event(
            output=node_input,
            actions=EventActions(
                route="clean",
                state_delta={
                    "expense": expense_data,
                    "redacted_categories": redacted_categories,
                },
            ),
        )


# LLM agent to analyze risk factors
risk_reviewer = LlmAgent(
    name="risk_reviewer",
    model=config.MODEL,
    instruction="""
    You are a risk analysis agent. Review the following expense report details:
    {expense}

    Analyze the expense for potential risk factors:
    1. Check if the amount is unusually high for the category.
    2. Check if the description or date looks suspicious or mismatching.
    3. Check for duplicates or invalid details.

    Determine the risk score (1-10) and document your analysis. Raise an alert if the risk score is >= 5 or if any suspicious activity is found.
    """,
    output_schema=RiskAssessment,
    output_key="risk_assessment",
)


@node(rerun_on_resume=True)
async def human_approval_gate(ctx: Context, node_input: Any):
    """Pauses workflow to request human approval when threshold is met or exceeded."""
    if not ctx.resume_inputs:
        expense = ctx.state.get("expense", {})
        risk_assessment = ctx.state.get("risk_assessment", {})

        factors_str = (
            ", ".join(risk_assessment.get("risk_factors", []))
            if risk_assessment.get("risk_factors")
            else "None"
        )
        message = (
            f"⚠️ Expense approval required for ${expense.get('amount'):.2f} submitted by {expense.get('submitter')}.\n"
            f"Category: {expense.get('category')}\n"
            f"Description: {expense.get('description')}\n"
            f"Date: {expense.get('date')}\n\n"
            f"🔍 Risk Assessment:\n"
            f"- Risk Score: {risk_assessment.get('risk_score')}/10\n"
            f"- Alert Raised: {risk_assessment.get('alert_raised')}\n"
            f"- Risk Factors: {factors_str}\n"
            f"- Analysis: {risk_assessment.get('analysis')}\n\n"
            f"Do you approve or reject this expense? (Reply 'approve' or 'reject')"
        )
        yield RequestInput(interrupt_id="approval_decision", message=message)
        return

    # Process resumed human decision
    decision = ctx.resume_inputs.get("approval_decision")
    status = "needs_clarification"

    if isinstance(decision, str):
        decision_clean = decision.strip().lower()
        if "approve" in decision_clean:
            status = "approved"
        elif "reject" in decision_clean:
            status = "rejected"
    elif isinstance(decision, dict):
        val = decision.get("status") or decision.get("output") or ""
        if isinstance(val, str):
            val_clean = val.strip().lower()
            if "approve" in val_clean:
                status = "approved"
            elif "reject" in val_clean:
                status = "rejected"

    yield Event(
        output={"status": status, "decision_raw": decision},
        actions=EventActions(
            state_delta={"status": status, "human_decision": decision},
        ),
    )


@node
def record_outcome(ctx: Context, node_input: dict):
    """Final node that records the outcome and displays the final approval status."""
    expense = ctx.state.get("expense", {})
    status = node_input.get("status", "unknown")
    risk_assessment = ctx.state.get("risk_assessment")

    outcome = {
        "expense": expense,
        "status": status,
        "reason": node_input.get("reason", f"Decision processed: {status}"),
        "risk_assessment": risk_assessment,
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
    }

    ui_message = (
        f"✅ Expense of ${expense.get('amount'):.2f} submitted by {expense.get('submitter')} "
        f"has been **{status.upper()}**.\n"
        f"Timestamp: {outcome['timestamp']}"
    )

    yield Event(
        content=types.Content(
            role="model", parts=[types.Part.from_text(text=ui_message)]
        )
    )
    yield Event(output=outcome)


# Define the Workflow edges topology
root_agent = Workflow(
    name="expense_approval_workflow",
    edges=[
        Edge(from_node=START, to_node=parse_expense),
        Edge(from_node=parse_expense, to_node=check_threshold),
        Edge(from_node=check_threshold, to_node=security_checkpoint, route="review"),
        Edge(from_node=security_checkpoint, to_node=risk_reviewer, route="clean"),
        Edge(
            from_node=security_checkpoint,
            to_node=human_approval_gate,
            route="security_bypass",
        ),
        Edge(from_node=check_threshold, to_node=record_outcome, route="auto_approve"),
        Edge(from_node=risk_reviewer, to_node=human_approval_gate),
        Edge(from_node=human_approval_gate, to_node=record_outcome),
    ],
    description="Processes and approves/rejects expense reports based on dollar thresholds, automated risk review, and human input.",
)

# App container, with resumability enabled to support HITL human approval step
app = App(
    root_agent=root_agent,
    name="expense_agent",
    resumability_config=ResumabilityConfig(is_resumable=True),
)
