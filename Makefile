.PHONY: install playground run test lint generate-traces grade

install:
	uv sync --all-extras

playground:
	uv run adk web . --host 127.0.0.1 --port 8081 --session_service_uri sqlite:///sessions.db

run:
	uv run uvicorn expense_agent.agent_runtime_app:web_app --host 127.0.0.1 --port 8080

test:
	uv run pytest

lint:
	agents-cli lint

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	uv run agents-cli eval grade --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml
