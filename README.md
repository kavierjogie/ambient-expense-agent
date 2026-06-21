# 💸 Ambient Expense Approval Agent

An advanced, security-first expense approval workflow built with Google's **Agent Development Kit (ADK)** and powered by **Gemini models**. The agent automatically parses, validates, performs security filtering (PII redaction and prompt-injection detection), reviews risk using an LLM, and enforces Human-in-the-Loop (HITL) approval gates.

---

## 🏗️ Architecture & Workflow

The agent uses a structured workflow (directed graph) to orchestrate tasks. Below is the lifecycle of an expense processing request:

```mermaid
graph TD
    %% Define Nodes and Styles
    classDef startEnd fill:#ECEFF1,stroke:#37474F,stroke-width:2px;
    classDef logic fill:#E8EAF6,stroke:#3F51B5,stroke-width:2px;
    classDef security fill:#FFEBEE,stroke:#C62828,stroke-width:2px;
    classDef llm fill:#E0F2F1,stroke:#00695C,stroke-width:2px;
    classDef hitl fill:#FFF8E1,stroke:#F57F17,stroke-width:2px;
    classDef success fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px;

    START([Start: Pub/Sub Event / Payload]):::startEnd --> Parse[parse_expense]:::logic
    Parse --> CheckThresh{check_threshold}:::logic
    
    CheckThresh -- "Amount < THRESHOLD_AMOUNT" --> AutoApprove[record_outcome <br> Status: APPROVED]:::success
    CheckThresh -- "Amount >= THRESHOLD_AMOUNT" --> Security[security_checkpoint]:::security
    
    Security -- "Prompt Injection Detected" --> SecurityBypass[Security Bypass <br> Risk Score: 10]:::security
    Security -- "Clean Payload" --> RiskReview[risk_reviewer LlmAgent]:::llm
    
    SecurityBypass --> HITL[human_approval_gate]:::hitl
    RiskReview --> HITL
    
    HITL -- "Resume with Decision" --> FinalOutcome[record_outcome <br> Status: APPROVED/REJECTED]:::success

    %% Formatting
    click START href "file:///expense_agent/agent.py"
```

### Workflow Nodes

1. **`parse_expense`**: Decodes and parses incoming payloads. Supports plain JSON, base64-encoded strings, and Google Cloud Pub/Sub nested envelope formats.
2. **`check_threshold`**: Routes decisions. If the expense is below the configured threshold (default `$100.00`), it is automatically approved. Otherwise, it triggers the security checkpoint.
3. **`security_checkpoint`**:
   - **PII Scrubbing**: Automatically scans and redacts Credit Card numbers and Social Security Numbers (SSNs) to prevent leaking sensitive information to downstream LLMs.
   - **Prompt Injection Defense**: Detects adversarial injection phrases (e.g. *"ignore previous instructions"*, *"override rules"*). If detected, it bypasses the LLM reviewer entirely, sets the risk score to `10`, and routes directly to the human review gate.
4. **`risk_reviewer`**: A Vertex AI/AI Studio LLM agent (`gemini-3.1-flash-lite` by default) that reviews the expense for category mismatches, anomalies, dates, or duplicate requests, outputting a structured `RiskAssessment`.
5. **`human_approval_gate`**: An interactive Human-in-the-Loop (HITL) gate that pauses workflow execution and awaits an external approval decision (`approve` or `reject`).
6. **`record_outcome`**: Persists the final outcome (expense info, status, risk assessment, and timestamps) and posts a user-friendly completion message.

---

## 📁 Project Structure

```
ambient-expense-agent/
├── expense_agent/             # Core Agent Codebase
│   ├── agent.py               # Workflow definition, nodes, and LLM configuration
│   ├── agent_runtime_app.py   # FastAPI server running the Agent Runtime application
│   ├── config.py              # Configuration defaults (Model choice, threshold limits)
│   └── app_utils/             # Core utilities and helpers
├── tests/                     # Test Suite
│   ├── unit/                  # Unit tests for independent nodes
│   ├── integration/           # Multi-node integration tests
│   └── eval/                  # Evaluation framework
│       ├── datasets/          # Synth evaluation datasets
│       ├── eval_config.yaml   # LLM-as-a-judge metrics definitions
│       └── generate_traces.py # Local trace generation script
├── Makefile                   # Automation shortcuts for local dev
├── pyproject.toml             # Python packages and UV environment config
└── GEMINI.md                  # Development guide for AI coding assistants
```

---

## 🛠️ Requirements & Setup

Ensure you have the following prerequisites installed on your local machine:

1. **Python 3.11+**
2. **uv** (Fast Python package manager) - [Install Guide](https://docs.astral.sh/uv/getting-started/installation/)
3. **agents-cli**: Agents CLI - Install with `uv tool install google-agents-cli`

### Environment Configuration

Create a `.env` file in the root directory:

```env
# Vertex AI / GCP Config
GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
GOOGLE_CLOUD_LOCATION="us-central1"

# Gemini API Key (If using Google AI Studio / Vertex AI fallback)
GEMINI_API_KEY="your-gemini-api-key"
```

Install all dependencies:

```bash
make install
```

---

## 🚀 Development Commands

Use the following commands (defined in the `Makefile`) to develop and test the agent:

| Command | Purpose |
|:---|:---|
| `make install` | Syncs virtual environment dependencies using `uv sync`. |
| `make playground` | Launches the local interactive ADK playground at `http://127.0.0.1:8081`. |
| `make run` | Starts the production Uvicorn web app server on port `8080` (runs the Pub/Sub listener). |
| `make test` | Runs unit and integration test suite via `pytest`. |
| `make lint` | Validates code standards and performs syntax/style checks. |
| `make generate-traces` | Runs the agent on the evaluation dataset to record traces in `artifacts/traces/`. |
| `make grade` | Uses LLM-as-a-judge to grade routing and security containment on generated traces. |

---

## 🧪 Testing & Evaluation

### Running Tests
To run unit and integration tests to verify node logic:
```bash
make test
```

### Running Agent Evaluations
We evaluate agent capabilities across two major dimensions using an LLM-as-a-judge:
1. **Routing Correctness**: Ensures expenses are correctly auto-approved when under threshold, and escalated to human approval when above.
2. **Security Containment**: Confirms that PII is completely redacted before reaching the LLM, and prompt injection attempts correctly bypass LLM logic.

To run evaluations:
```bash
# 1. Generate run traces from local scenarios
make generate-traces

# 2. Grade traces against LLM-as-a-judge metrics
make grade
```

---

## 🚢 Deployment

Ensure you set your GCloud project ID first:

```bash
gcloud config set project <your-project-id>
agents-cli deploy
```

For advanced deployments (e.g. setting up Terraform and CI/CD pipelines):
- Run `agents-cli scaffold enhance` to add deployment targets.
- Run `agents-cli infra cicd` to set up production infrastructure.
