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
│   ├── src/
│   │   ├── tokenizer.py           # Custom Tokenizer (Char-level & BPE Subwords)
│   │   ├── embeddings.py          # Word Embeddings & Positional Encodings
│   │   ├── attention.py           # Causal Multi-Head Self-Attention
│   │   ├── layers.py              # LayerNorm & Feed-Forward MLP
│   │   ├── block.py               # Residual Transformer Block
│   │   └── model.py               # GPT Model & Unembedding Projection
│   ├── train.py                   # PyTorch Training Loop (AdamW, CrossEntropy)
│   ├── sample.py                  # Text Generation with Temperature Sampling
│   └── README.md                  # Module-specific documentation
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
