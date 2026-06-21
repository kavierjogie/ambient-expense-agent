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
import json
import logging
import os
from typing import Any

import google.auth
import vertexai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.cloud import logging as google_cloud_logging
from google.genai import types
from vertexai.agent_engines.templates.adk import AdkApp

from expense_agent.agent import app as adk_app
from expense_agent.app_utils.telemetry import setup_telemetry
from expense_agent.app_utils.typing import Feedback

# Load environment variables from .env file at runtime
load_dotenv()

# Mock credentials if Google Cloud credentials are not set up locally
try:
    google.auth.default()
except Exception:
    from unittest.mock import MagicMock

    google.auth.default = lambda *args, **kwargs: (MagicMock(), "mock-project-id")
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "mock-project-id")


class AgentEngineApp(AdkApp):
    def set_up(self) -> None:
        """Initialize the agent engine app with logging and telemetry."""
        try:
            vertexai.init()
        except Exception as e:
            logging.warning(f"Vertex AI initialization skipped: {e}")
        try:
            setup_telemetry()
        except Exception as e:
            logging.warning(f"Telemetry setup skipped: {e}")
        super().set_up()
        logging.basicConfig(level=logging.INFO)
        try:
            logging_client = google_cloud_logging.Client()
            self.logger = logging_client.logger(__name__)
        except Exception as e:
            logging.warning(
                f"Google Cloud logging client initialization failed, falling back to standard logging: {e}"
            )
            self.logger = logging.getLogger(__name__)
        if gemini_location:
            os.environ["GOOGLE_CLOUD_LOCATION"] = gemini_location

    def register_feedback(self, feedback: dict[str, Any]) -> None:
        """Collect and log feedback."""
        feedback_obj = Feedback.model_validate(feedback)
        log_struct = getattr(self.logger, "log_struct", None)
        if callable(log_struct):
            log_struct(feedback_obj.model_dump(), severity="INFO")
        else:
            self.logger.info(f"Feedback: {feedback_obj.model_dump()}")

    def register_operations(self) -> dict[str, list[str]]:
        """Registers the operations of the Agent."""
        operations = super().register_operations()
        operations[""] = [*operations.get("", []), "register_feedback"]
        return operations

    def clone(self) -> "AgentEngineApp":
        """Returns a clone of the Agent Runtime application."""
        return self


gemini_location = os.environ.get("GOOGLE_CLOUD_LOCATION")
logs_bucket_name = os.environ.get("LOGS_BUCKET_NAME")
agent_runtime = AgentEngineApp(
    app=adk_app,
    artifact_service_builder=lambda: (
        GcsArtifactService(bucket_name=logs_bucket_name)
        if logs_bucket_name
        else InMemoryArtifactService()
    ),
)


# Standard FastAPI app for local Pub/Sub trigger handling
web_app = FastAPI()
# Use a shared SQLite session service so that both the FastAPI trigger service
# and the playground web server (running in a separate process) share the same sessions database.
db_file = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sessions.db"
)
local_session_service = SqliteSessionService(db_path=db_file)

# Setup standard python logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("expense_agent")


@web_app.post("/")
async def handle_pubsub_trigger(request: Request):
    """Local endpoint to accept Pub/Sub push trigger events and run the workflow."""
    try:
        payload = await request.json()
    except Exception as e:
        logger.error(f"Failed to parse request JSON: {e}")
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from e

    subscription_path = payload.get("subscription", "")

    # Normalize subscription path (e.g. projects/my-project/subscriptions/my-sub-name -> my-sub-name)
    sub_short_name = "default-sub"
    if subscription_path:
        sub_short_name = subscription_path.split("/")[-1]

    message_data = payload.get("message", {})
    message_id = message_data.get("messageId", "msg-default")

    # Construct readable session ID from short sub name
    session_id = f"{sub_short_name}-{message_id}"

    # Ensure session exists in the session service before running the workflow
    session = await local_session_service.get_session(
        app_name="expense_agent",
        user_id="pubsub-trigger",
        session_id=session_id,
    )
    if session is None:
        await local_session_service.create_session(
            app_name="expense_agent",
            user_id="pubsub-trigger",
            session_id=session_id,
        )

    # Setup the runner
    runner = Runner(
        agent=adk_app.root_agent,
        session_service=local_session_service,
        app_name="expense_agent",
    )

    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=json.dumps(payload))],
    )

    logger.info(
        f"Received Pub/Sub message {message_id} from subscription {sub_short_name}."
    )

    events = []
    try:
        async for event in runner.run_async(
            new_message=user_message,
            user_id="pubsub-trigger",
            session_id=session_id,
        ):
            events.append(event)
    except Exception as e:
        logger.error(f"Workflow execution failed: {e}")
        raise HTTPException(
            status_code=500, detail=f"Workflow execution error: {e!s}"
        ) from e

    final_output = events[-1].output if events else None
    logger.info(f"Workflow complete for message {message_id}. Output: {final_output}")
    return {
        "status": "success",
        "session_id": session_id,
        "output": final_output,
    }
