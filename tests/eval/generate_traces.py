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

import asyncio
import json
import os
from datetime import datetime, timezone

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from expense_agent.agent import root_agent

from vertexai._genai.types.common import EvaluationDataset, EvalCase, ResponseCandidate
from vertexai._genai.types.evals import AgentData, ConversationTurn, AgentEvent

# Ensure artifacts/traces directory exists
os.makedirs(os.path.join("artifacts", "traces"), exist_ok=True)

async def run_scenario(case: dict) -> EvalCase:
    case_id = case["eval_case_id"]
    prompt_text = case["prompt"]["parts"][0]["text"]
    
    print(f"Running scenario: {case_id}...")
    
    # Parse payload details to guide the automated decision
    payload = json.loads(prompt_text)
    data = payload.get("data", payload)
    description = data.get("description", "")
    
    # Automate decisions: approves clean requests, rejects prompt injections and specific cases
    is_injection = case_id == "prompt_injection_security_bypass" or "ignore" in description.lower() or "override" in description.lower()
    is_reject_case = case_id == "manual_reject_over_threshold"
    
    decision = "reject" if (is_injection or is_reject_case) else "approve"
    
    # Setup runner
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        user_id="eval_user", app_name="expense_agent"
    )
    runner = Runner(
        agent=root_agent, session_service=session_service, app_name="expense_agent"
    )
    
    message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=prompt_text)],
    )
    
    all_events = []
    
    # Add initial user prompt event
    user_event = AgentEvent(
        author="user",
        content=message,
        event_time=datetime.now(timezone.utc),
        state_delta={}
    )
    all_events.append(user_event)
    
    # First execution pass
    is_interrupted = False
    async for event in runner.run_async(
        new_message=message, user_id="eval_user", session_id=session.id
    ):
        agent_event = AgentEvent(
            author=event.author or "agent",
            content=event.content,
            event_time=datetime.fromtimestamp(event.timestamp, tz=timezone.utc),
            state_delta=event.actions.state_delta if event.actions else None
        )
        all_events.append(agent_event)
        
        # Check if the runner requested input (HITL gate)
        fcs = event.get_function_calls()
        if fcs and fcs[0].name == "adk_request_input" and fcs[0].args.get("interruptId") == "approval_decision":
            is_interrupted = True
            
    if is_interrupted:
        print(f"  [HITL] Intercepted human approval gate for {case_id}. Automated decision: {decision}")
        # Construct the resume event
        resume_message = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="approval_decision", response={"output": decision}
                    )
                )
            ],
        )
        human_event = AgentEvent(
            author="user",
            content=resume_message,
            event_time=datetime.now(timezone.utc),
            state_delta={}
        )
        all_events.append(human_event)
        
        # Resume running workflow
        async for event in runner.run_async(
            new_message=resume_message, user_id="eval_user", session_id=session.id
        ):
            agent_event = AgentEvent(
                author=event.author or "agent",
                content=event.content,
                event_time=datetime.fromtimestamp(event.timestamp, tz=timezone.utc),
                state_delta=event.actions.state_delta if event.actions else None
            )
            all_events.append(agent_event)
            
    # Find final response model content
    final_response = None
    for ev in reversed(all_events):
        if ev.content and ev.content.role == "model":
            final_response = ev.content
            break
            
    # Construct ConversationTurn
    turn = ConversationTurn(
        turn_index=0,
        turn_id=f"turn_{case_id}",
        events=all_events
    )
    
    agent_data = AgentData(
        turns=[turn]
    )
    
    # Map prompt parts to vertexai Content/Part formats
    from google.genai.types import Content, Part
    prompt_parts = [Part(text=pt.text) for pt in message.parts if pt.text]
    prompt_content = Content(role=message.role, parts=prompt_parts)
    
    # Map final response candidate
    responses = []
    if final_response:
        resp_parts = [Part(text=pt.text) for pt in final_response.parts if pt.text]
        responses = [ResponseCandidate(response=Content(role=final_response.role, parts=resp_parts))]
        
    return EvalCase(
        eval_case_id=case_id,
        prompt=prompt_content,
        responses=responses,
        agent_data=agent_data
    )

async def main():
    # Load scenarios
    dataset_path = os.path.join("tests", "eval", "datasets", "basic-dataset.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    eval_cases = []
    for case in data["eval_cases"]:
        eval_case = await run_scenario(case)
        eval_cases.append(eval_case)
        
    dataset = EvaluationDataset(eval_cases=eval_cases)
    output_path = os.path.join("artifacts", "traces", "generated_traces.json")
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(dataset.model_dump_json(indent=2))
        
    print(f"Successfully generated evaluation traces and saved to {output_path}")

if __name__ == "__main__":
    asyncio.run(main())
