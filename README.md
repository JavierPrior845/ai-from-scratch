# 🧠 AI From Scratch: Deep Learning & LLM Implementations

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A hands-on, modular collection of **artificial intelligence, deep learning, and Large Language Model (LLM) architectures implemented completely from scratch** using pure **Python** and **PyTorch**, without high-level abstraction frameworks (such as Hugging Face `transformers` or `peft`).

---

## 🎯 Why This Repository? (Motivation & Philosophy)

In modern software engineering, it is easy to import a pre-trained model or consume an API with two lines of code:

```python
# The "magic" wrapper approach
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("gpt2")
```

While convenient for rapid prototyping, this high-level abstraction hides the underlying mechanics of deep learning. **This repository exists to eliminate the "black box" magic.**

### Core Objectives:
1. **Mathematical & Intuitive Mastery:** Understand the exact tensor operations, matrix multiplications, activation shapes, and backpropagation mechanics that power modern AI architectures.
2. **Production-Grade Engineering:** Build clean, readable, and well-tested modular implementations of key deep learning components.
3. **Zero High-Level Dependencies:** Rely exclusively on native PyTorch tensors (`torch.Tensor`, `torch.nn.Module`) and Python standard libraries to prove true technical mastery from first principles.

---

## 📁 Repository Structure & Modules

This repository is organized as an evolving monorepo where each subdirectory contains a standalone, fully functional implementation of a specific AI architecture or mechanism.

```
.
├── 01_transformer_llm/             # Module 01: Autoregressive GPT Transformer Architecture
│   ├── data/
│   ├── docs.md                    # Detailed mathematical and architectural notes
│   └── main.py                    # Complete GPT implementation & training
│
├── 02_rag_from_scratch/            # Module 02: Retrieval-Augmented Generation from Scratch
│   ├── docs.md                    # RAG theory, chunking, embeddings & vector search math
│   └── main.py                    # Pure PyTorch vector store & pipeline
│
├── 03_agent_from_scratch/          # Module 03: Autonomous Agent Loop & ReAct from Scratch
│   ├── docs.md                    # ReAct theory, tool schemas, memory & HITL guardrails
│   ├── main.py                    # Pure Python agent loop with automatic @tool introspection
│   └── README.md                  # Module quick start & architecture guide
│
├── 04_lora_from_scratch/           # Module 04: LoRA (Low-Rank Adaptation) from Scratch
│   ├── docs.md                    # Mathematical derivations, gradient dynamics & weight merging
│   └── main.py                    # Implementation fine tuning
│
├── 05_llmops_pipeline/             # Module 05: LLMOps Production Engineering & Serving
│   ├── 01_optimization/           # Memory footprint, KV-Cache & quantization benchmarks
│   ├── 02_deployment/             # Production serving with vLLM & decoupled API Gateway
│   ├── 03_evaluation/             # Automated quality testing (G-Eval) & security Red Teaming
│   ├── 04_observability/          # Distributed tracing, span waterfalls & telemetry (Opik/OTel)
│   └── README.md                  # LLMOps pipeline architecture & implementation roadmap
│
└── README.md                       # Main Repository Overview (This file)
```

---

## 🚀 Module 01: Autoregressive Transformer LLM (`01_transformer_llm`)

The first module focuses on building a complete **Decoder-Only Autoregressive Transformer** (GPT-style architecture) from scratch.

### Key Components Implemented:
- **Token & Positional Embeddings:** Mapping discrete token IDs to continuous dense vectors and injecting positional encodings.
- **Causal Multi-Head Self-Attention:** 
  - Tensor projections for Query ($Q$), Key ($K$), and Value ($V$).
  - Scaled Dot-Product Attention:
    $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
  - Triangular causal masking ($M$) to prevent looking at future tokens during autoregressive training.
  - Multi-head feature splitting and parallelization.
- **Transformer Blocks:** Residual skip connections, Pre-Layer Normalization (*Pre-LN*), and Feed-Forward Networks (MLP).
- **Sampling Pipeline:** Unembedding projection ($W_U$) de-mapping to vocabulary logits, Softmax normalization, and temperature-controlled ($T$) sampling.

---

## 🔎 Module 02: RAG from Scratch (`02_rag_from_scratch`)

The second module implements an end-to-end **Retrieval-Augmented Generation (RAG)** pipeline from first principles without external wrapper frameworks (*LangChain, LlamaIndex, ChromaDB*).

### Key Components:
- **Chunking Engine:** Text segmentation by paragraphs and sliding windows with token/character overlap.
- **Embedding Generation:** Vector dense representations in $\mathbb{R}^d$ and $L_2$ normalization.
- **In-Memory Vector Store:** Pure PyTorch tensor matrix ($N \times d$) storing embeddings and metadata.
- **Vectorized Search:** High-performance Cosine Similarity and Dot-Product ranking via matrix multiplication $\mathbf{s} = \mathbf{q} \cdot M_{docs}^T$ with `torch.topk`.
- **Augmented Prompt Engineering:** Context-injected generation prompt creation.

---

## 🤖 Module 03: Autonomous Agent Loop & ReAct (`03_agent_from_scratch`)

The third module implements an autonomous **ReAct (Reason + Act)** Agent execution engine from first principles in pure Python without framework wrappers (*LangChain, CrewAI, AutoGen*).

### Key Components:
- **Automated `@tool` Decorator:** Inspects native Python function signatures and type-hints to auto-generate OpenAPI-compliant JSON Schemas.
- **ReAct Execution Engine:** Orchestrates the closed-loop cycle of *Perception $\rightarrow$ Thought $\rightarrow$ Action $\rightarrow$ Observation $\rightarrow$ Stopping Criterion*.
- **Sliding-Window Memory Manager:** Prevents Context Window degradation while keeping System Prompts permanently anchored.
- **Deterministic Guardrails & HITL:** Intercepts high-risk operations and enforces Human-in-the-Loop approvals before dispatch.


---

## 🛠️ Quick Start

Clone the repository and explore the module:

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/ai-from-scratch.git
cd ai-from-scratch/01_transformer_llm

# Install minimal requirements
pip install torch numpy tqdm

# Run training
python train.py

# Generate text sample
python sample.py --prompt "The future of AI is" --temperature 0.8
```

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
