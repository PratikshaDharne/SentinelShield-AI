# SentinelShield AI
### An Agentic Real-Time Guardrail Firewall for LLM Security

<p align="center">
  <strong>Securing LLM Applications Through Intelligent Threat Detection, Intent-Preserving Rewriting & Adaptive Security Policies.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/MySQL-Database-4479A1?logo=mysql" />
  <img src="https://img.shields.io/badge/FAISS-Semantic%20Search-00A67E" />
  <img src="https://img.shields.io/badge/Deep%20Learning-Double%20DQN-orange" />
  <img src="https://img.shields.io/badge/Docker-Deployment-2496ED?logo=docker" />
</p>

---

## Overview

**SentinelShield AI** is an AI-powered security middleware designed to protect Large Language Model (LLM) applications against prompt injection, jailbreak attempts, prompt leakage, and potentially malicious instructions.

It operates as an intelligent security layer between an application and its underlying language model.

Instead of forwarding every incoming prompt directly to an LLM, SentinelShield evaluates the request using a combination of security rules, machine learning classifiers, semantic retrieval, and reinforcement learning-based decision policies.

Based on the detected threat level and security context, the system takes one of three actions:

- **ALLOW** – Accepts legitimate requests.
- **REWRITE** – Safely transforms eligible requests while preserving their original intent.
- **BLOCK** – Rejects requests identified as unsafe or malicious.

The objective is not simply to detect malicious prompts, but to establish a controlled, measurable, and adaptable security layer for LLM-powered applications.

## The Problem

Large Language Models are increasingly integrated into chatbots, AI agents, enterprise applications, and automated workflows.

However, these applications introduce security challenges:

| Security Challenge | Description |
|---|---|
| Prompt Injection | Malicious instructions attempt to override the intended system behavior |
| Jailbreak Attacks | Inputs attempt to bypass the model's safety restrictions |
| Prompt Leakage | Attempts to extract hidden system instructions or confidential context |
| Malicious Tool Requests | Untrusted instructions attempt to manipulate agent actions |
| False Positives | Legitimate user requests may be incorrectly classified as malicious |
| Intent Destruction | Aggressive filtering can remove useful information from legitimate prompts |

Traditional keyword-based filtering is insufficient for understanding the context and intent of complex prompts.

SentinelShield addresses these challenges through a multi-layered security architecture that combines detection, contextual analysis, controlled rewriting, and policy-based decision-making.

## Key Features

### 1. Multi-Layer Threat Detection
- Identifies prompt injection and jailbreak patterns.
- Detects suspicious instructions and prompt leakage attempts.
- Combines rule-based checks with machine learning classification.
- Evaluates incoming prompts before LLM execution.

### 2. Intelligent ALLOW / REWRITE / BLOCK Decisions
- Evaluates security risks using multiple detection signals.
- Applies policy constraints to determine the appropriate action.
- Avoids treating every suspicious request as an automatic rejection.
- Supports controlled handling of eligible requests.

### 3. Intent-Preserving Prompt Rewriting
- Transforms unsafe or ambiguous instructions into safer alternatives.
- Attempts to preserve the legitimate objective of the original request.
- Performs safety and intent validation after rewriting.
- Prevents unsafe rewritten prompts from being forwarded without validation.

### 4. Semantic Retrieval with FAISS
- Generates semantic embeddings using Sentence Transformers and MiniLM.
- Uses FAISS for similarity-based retrieval.
- Retrieves relevant security examples to support contextual analysis.
- Goes beyond exact keyword matching.

### 5. Reinforcement Learning-Based Security Policy
- Incorporates learning-based policy mechanisms.
- Uses Q-learning and Double DQN components.
- Supports offline policy training and evaluation.
- Uses security constraints to restrict unsafe actions.

### 6. Secure LLM Gateway
- Integrates Gemini as the primary LLM provider.
- Supports Groq as a fallback provider.
- Routes approved requests through the configured LLM gateway.
- Applies security checks before and after LLM processing.

### 7. Security Monitoring Dashboard
The Streamlit dashboard provides dedicated interfaces for:

- Live Monitoring
- Playground
- Review Queue
- Evaluation
- System Management

It supports request monitoring, decision inspection, evaluation workflows, and security administration.

### 8. Privacy-Aware Auditing
- Supports security event tracking.
- Records decision metadata, risk information, and request metrics.
- Keeps raw prompt logging disabled by default.
- Uses hashed API key storage.

---

## System Architecture

SentinelShield follows a layered architecture in which incoming prompts pass through multiple security stages before reaching the language model.

```mermaid
flowchart TD
    A["User / AI Application"] --> B["FastAPI Security Gateway"]

    B --> C["Input Normalization"]

    C --> D["Security Rules"]
    C --> E["ML Threat Classifiers"]
    C --> F["Semantic Retrieval"]

    D --> G["Security Policy Engine"]
    E --> G
    F --> G

    G --> H{"Security Decision"}

    H -->|ALLOW| I["Safety Validation"]
    H -->|REWRITE| J["Intent-Preserving Rewriter"]
    H -->|BLOCK| K["Reject Request"]

    J --> L["Rewrite Validation"]
    L --> I

    I --> M["LLM Gateway"]
    M --> N["Gemini / Groq Fallback"]

    N --> O["Output Validation"]
    O --> P["Application Response"]

    G --> Q["MySQL Audit & Metadata"]
    M --> Q
    K --> Q

    R["Streamlit Dashboard"] --> Q
    R --> S["Monitoring & Evaluation"]
```

## How SentinelShield Works

The system follows a controlled request-processing lifecycle.

| Stage | Processing | Purpose |
|---|---|---|
| 1. Request Intake | FastAPI Gateway | Receives incoming application prompts |
| 2. Normalization | Input Processing | Prepares input for security analysis |
| 3. Threat Detection | Rules + ML Classifiers | Identifies suspicious patterns and threats |
| 4. Contextual Analysis | Embeddings + FAISS | Retrieves semantically relevant security examples |
| 5. Policy Evaluation | Learning-Based Policy | Determines the appropriate security action |
| 6. Decision | ALLOW / REWRITE / BLOCK | Controls how the request proceeds |
| 7. Rewrite Validation | Safety + Intent Checks | Validates transformed prompts |
| 8. LLM Execution | Gemini / Groq | Processes approved requests |
| 9. Auditing | MySQL | Records relevant security metadata |
| 10. Monitoring | Streamlit | Displays activity and evaluation insights |

### Security Decision Lifecycle

**ALLOW**

Legitimate requests that satisfy security checks can proceed through the LLM gateway.

**REWRITE**

Eligible requests are transformed to remove unsafe instructions while retaining their legitimate intent. The rewritten prompt must pass validation before execution.

**BLOCK**

Requests that violate security constraints are rejected before reaching the underlying language model.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Database | MySQL |
| Machine Learning | Scikit-learn, NumPy |
| NLP & Embeddings | Sentence Transformers, MiniLM |
| Vector Search | FAISS |
| Reinforcement Learning | Q-Learning, Double DQN |
| LLM Integration | Google Gemini, Groq |
| Containerization | Docker, Docker Compose |
| Testing | Pytest |

## Repository Structure

```text
SentinelShield-AI/
│
├── .streamlit/
│
├── api/                  # FastAPI security gateway
│
├── classifiers/          # Threat detection models
│
├── configs/              # Configuration management
│
├── dashboard/            # Streamlit monitoring interface
│
├── datasets/             # Security datasets
│
├── docker/               # Docker configuration
│
├── docs/                 # Project documentation
│
├── embeddings/           # Embedding generation
│
├── evaluation/           # Model and policy evaluation
│
├── experiments/          # Experimental workflows
│
├── models/               # Trained model components
│
├── policy/               # Security decision policies
│
├── retrieval/            # FAISS semantic retrieval
│
├── rewriting/            # Prompt rewriting components
│
├── scripts/              # Utility and execution scripts
│
├── tests/                # Automated tests
│
├── validation/           # Safety and validation logic
│
├── .env.example          # Environment template
├── docker-compose.yml
├── requirements.txt
├── requirements-core.txt
├── requirements-dashboard.txt
├── requirements-ml.txt
└── README.md
```

## API Documentation

SentinelShield exposes REST APIs through FastAPI.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/guard` | Analyze an incoming prompt and generate a security decision |
| POST | `/v1/rewrite` | Rewrite eligible prompts |
| POST | `/v1/chat` | Securely process prompts through the LLM gateway |
| POST | `/v1/chat/completions` | OpenAI-compatible chat interface |
| POST | `/v1/guard/tool` | Evaluate agent and tool-call requests |
| GET | `/v1/health` | Check API health |
| GET | `/v1/metrics` | Access supported monitoring metrics |

Protected endpoints require the configured API key or owner authentication.

## Installation & Setup

### Prerequisites

- Python 3.10 or a compatible project-supported version
- Git
- Docker Desktop
- MySQL configuration
- Gemini and/or Groq API credentials

### 1. Clone the repository

```bash
git clone https://github.com/PratikshaDharne/SentinelShield-AI.git

cd SentinelShield-AI
```

### 2. Create a virtual environment

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The repository also provides separate dependency files for core, dashboard, and machine learning components.

### 4. Configure environment variables

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Configure the required environment variables, including:

- Database connection settings
- Gemini API credentials
- Groq API credentials
- Application security settings
- API authentication configuration

**Important:** Never commit your actual `.env` file or API credentials to GitHub.

### 5. Start using Docker Compose

```bash
docker compose up --build
```

The documented default service ports are:

| Service | Port |
|---|---:|
| FastAPI | 8130 |
| Streamlit Dashboard | 8630 |
| MySQL | 3337 |

The actual service configuration is defined in `docker-compose.yml`.

---

## Testing & Evaluation

SentinelShield includes testing and evaluation workflows for analyzing security behavior across different components.

The evaluation process considers:

| Evaluation Area | What It Measures |
|---|---|
| Threat Detection | Ability to identify malicious prompts |
| Classification | Performance of threat classification models |
| False Positives | Legitimate prompts incorrectly flagged |
| False Negatives | Malicious prompts incorrectly accepted |
| Rewrite Validation | Safety of rewritten prompts |
| Intent Preservation | Retention of legitimate user objectives |
| Policy Evaluation | Quality of ALLOW / REWRITE / BLOCK decisions |
| Latency | Time required for security processing |

Automated tests are maintained under the `tests/` directory.

Run the test suite using:

```bash
pytest
```

Refer to the generated evaluation reports and experiment configurations for measured model performance.

## Security & Privacy Considerations

Security is a central design consideration throughout the project.

- Raw prompt logging is disabled by default through `LOG_RAW_PROMPTS`.
- Audit records focus on security metadata and request information.
- API keys are stored in hashed form.
- Rewritten prompts undergo validation before LLM execution.
- Policy constraints restrict the actions available to the learning-based decision system.
- Protected API endpoints require authentication.

**Security disclaimer:** SentinelShield provides an additional defensive layer for LLM applications. It is an experimental security system and does not guarantee complete protection against all prompt injection, jailbreak, or adversarial attacks.

## Future Enhancements

Potential directions for extending SentinelShield include:

- Advanced multi-agent threat analysis.
- Real-time adaptive security policy optimization.
- Expanded adversarial prompt datasets.
- Improved multilingual prompt threat detection.
- Advanced tool-call and agent workflow protection.
- Security analytics and anomaly detection.
- Distributed deployment and scalable inference.
- Continuous evaluation against emerging attack techniques.

## Why SentinelShield?

Most applications focus on what an LLM should generate. SentinelShield focuses on **whether an incoming instruction should be trusted in the first place.**

By combining machine learning, semantic retrieval, reinforcement learning, and controlled prompt rewriting, the project explores a more structured approach to securing LLM-powered applications.

---

## Author

**Pratiksha Dharne**

B.Tech – Artificial Intelligence & Data Science  
Vishwakarma Institute of Technology, Pune

- GitHub: [@PratikshaDharne](https://github.com/PratikshaDharne)
- Project: [SentinelShield-AI](https://github.com/PratikshaDharne/SentinelShield-AI)
- Portfolio: [Visit Portfolio](https://pratiksha-portfolio-e3i9ezzjr-pratikshadharne26-3388s-projects.vercel.app/)

---

<p align="center">
  <strong>SentinelShield AI</strong>
  <br/>
  Building a safer security layer for the next generation of LLM applications.
</p>
