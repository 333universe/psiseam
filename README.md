
# PsiSeam (Ψ-Seam) — Timing Router & Context Curation Engine
# PsiSeam (Ψ-Seam) — Timing Router & Context Curation Engine

[![PsiSeam CI & 64-Bit Conservation Check](https://github.com)](https://github.com)
[![License: MIT](https://shields.io)](LICENSE)
[![Python 3.9+](https://shields.io)](pyproject.toml)


**PsiSeam** is a deterministic, zero-latency timing router and telemetry governor built on the **3+1 Holographic Systems Architecture** and the quadratic state-evolution law:

\[\Psi = M \cdot R^2\]

Designed as lightweight **Model Context Protocol (MCP)** middleware and serverless cloud infrastructure, PsiSeam solves **long-horizon context decay** in autonomous AI agents—eliminating premature memory compaction during high-speed execution loops while isolating acute tool shocks into single, coherent episode boundaries.

---

## Core Architecture

PsiSeam maps live telemetry streams into a conserved 64-bit macro-pool (**Efficiency \(W_E\)**, **Balance \(W_B\)**, **Change \(W_C\)**) bounded by an immutable **Read/Write Seam (\(O = 0.0001 \pm 1\%\))** where \(E + B + C + O = 1.0000\):

* **Present Arrangement (\(\Psi\)):** The active structural state and frame resolution of the current moment.
* **State Momentum (\(M = W_E\)):** Causal inertia and accumulated execution throughput, protected by a `0.0500` hard-stop floor.
* **Rate of Change (\(R = \text{SDI}\)):** Dimensionless ratio of predictive surprise to momentum, scaled by defensive damping viscosity (\(D_{\text{applied}}\)):

\[R = \left(\frac{W_C}{W_E}\right) \times (1 + 0.75 \cdot D_{\text{applied}})\]

### Regime Routing & Memory Curation Actions

| Kernel Regime | \(\Psi = M \cdot R^2\) Dynamics | Agent Memory Curation Action |
| :--- | :--- | :--- |
| **`STEADY_STATE`** | \(\Psi \approx 0.3333\) (\(R = 1.0\)) | `STANDARD_ROLLING_WINDOW` — Normal context retention. |
| **`MOMENTUM_GLIDE`** | \(M \uparrow, R < 1 \implies \Psi \downarrow\) | `COMPACTION_LOCKOUT_PRESERVE_FLOW` — Locks out compaction to protect active coding/reasoning flow. |
| **`MODE_B_GENERATIVE_SPARK`** | Low variance + shift \(\implies \Psi \uparrow\) | `APERTURE_EXPANSION_LINKED` — Widens attention window without severing prior episodic links. |
| **`MODE_A_HARD_STABILIZE`** | \(R^2 \gg 1 \implies \Psi \text{ spikes}\) | `UNIFIED_EPISODE_BOUNDARY_CUT` — Consolidates multi-step tool/test shocks into a single episodic summary. |
| **`HOLOGRAPHIC_QUARANTINE_RESET`** | Seam drift \(> \pm 1\%\) (`0.0001`) | `IMMUTABLE_SEED_ROLLBACK` — Circuit-breaker reset to `0.3333` parity against context poisoning or retry loops. |

---

## Repository Structure

```text
psiseam/
├── README.md                    # Architecture overview & quickstart
├── LICENSE                      # MIT License
├── pyproject.toml               # Installable package metadata
├── psiseam/                     # Core Python & MCP middleware package
│   ├── __init__.py
│   ├── core.py                  # PsiSeamKernel, PsiSeamNormalizer, PsiSeamAnalyzer
│   └── mcp_server.py            # Zero-dependency stdio JSON-RPC MCP server
├── aws/                         # Serverless backend deployment
│   └── lambda_function.py       # AWS Lambda Function URL handler + DynamoDB sync
├── web/                         # Interactive frontend (AWS Amplify root)
│   └── index.html               # Live telemetry simulator & JSON/CSV Trace Analyzer
├── benchmarks/                  # Empirical validation scripts
│   ├── neural_stream_16.py      # 16-step EEG/LFP event segmentation benchmark
│   └── llm_agent_20.py          # 20-step coding agent benchmark vs. EM-LLM & token budgets
└── docs/                        # Formal specifications
    └── psiseam_whitepaper.pdf   # Full mathematical derivation & benchmark whitepaper
 
