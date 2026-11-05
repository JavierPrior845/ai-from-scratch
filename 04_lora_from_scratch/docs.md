# 🧬 LoRA From Scratch: Deep Dive & Mathematical Mechanics

> **Companion Document for:** `/home/usuario/Documentos/formacion/ai-from-scratch/04_lora_from_scratch`  
> **Topic:** First-principles Low-Rank Adaptation (LoRA) in PyTorch

---

## 1. Mathematical Formulation

Let $W_0 \in \mathbb{R}^{d \times k}$ represent a pre-trained weight matrix from a linear projection in a Transformer (such as $W_q, W_k, W_v$, or FFN layers).

During standard fine-tuning:
$$W = W_0 + \Delta W$$
where $\Delta W \in \mathbb{R}^{d \times k}$ has full rank $\min(d, k)$.

### 1.1 The Low-Rank Hypothesis
Aghajanyan et al. (2020) demonstrated that pre-trained language models have a very low **intrinsic dimension**; that is, there exists a low-dimensional reparameterization that can achieve comparable performance to full parameter tuning on downstream tasks.

Hu et al. (2021) formalized this into **LoRA** by constraining $\Delta W$ to a low-rank factorization:
$$\Delta W = \frac{\alpha}{r} (B \cdot A)$$

where:
* $A \in \mathbb{R}^{r \times k}$
* $B \in \mathbb{R}^{d \times r}$
* $r \ll \min(d, k)$ (commonly $r \in \{4, 8, 16, 32\}$)

### 1.2 Forward Propagation in Linear Layers
For an input activation batch $X \in \mathbb{R}^{b \times s \times k}$ (with batch size $b$ and sequence length $s$):

$$h = X W_0^T + \frac{\alpha}{r} \left( (X A^T) B^T \right)$$

* Notice the associative grouping: $(X A^T) B^T$. We first project the input dimension $k$ down to rank $r$, and then project rank $r$ up to dimension $d$.
* Flop count for adapter branch: $\mathcal{O}(b \cdot s \cdot (k \cdot r + r \cdot d))$, compared to $\mathcal{O}(b \cdot s \cdot k \cdot d)$ if full dense $\Delta W$ were used.

---

## 2. Gradient Dynamics & Optimization

### 2.1 Backpropagation Derivatives
Given the loss function $\mathcal{L}$ and output gradient $\nabla_h \mathcal{L} \in \mathbb{R}^{b \times s \times d}$:

1. **Gradient w.r.t $B$:**
   $$\nabla_B \mathcal{L} = \frac{\alpha}{r} \sum_{i=1}^{b \cdot s} (\nabla_h \mathcal{L}_i) \cdot (X_i A^T)^T$$
2. **Gradient w.r.t $A$:**
   $$\nabla_A \mathcal{L} = \frac{\alpha}{r} \sum_{i=1}^{b \cdot s} (B^T \cdot \nabla_h \mathcal{L}_i) \cdot X_i^T$$
3. **Base Weight $W_0$:**
   $$\nabla_{W_0} \mathcal{L} \quad \text{is strictly omitted / bypassed during backward pass}.$$

### 2.2 Why Asymmetric Initialization ($A \sim \mathcal{N}, B = 0$)?
* If both $A=0$ and $B=0$, $\nabla_A \mathcal{L} \propto B^T = 0$. Gradients to $A$ would be strictly zero at step 0, causing symmetry issues.
* If both $A$ and $B$ were initialized randomly, then at step $0$, $\Delta W = \frac{\alpha}{r} B A \neq 0$. This would inject large random noise into a model that has already undergone billions of tokens of pre-training, destroying representations before training even begins.
* Initializing $B=0$ guarantees $B \cdot A = 0$ at step 0, ensuring an exact identity start, while the random variance in $A$ breaks symmetry as soon as $B$ receives non-zero gradients.

---

## 3. Scaling Factor $\alpha$ & The $\frac{\alpha}{r}$ Ratio

* $\alpha$ is a constant hyperparameter. When adjusting the rank $r$, scaling by $\frac{\alpha}{r}$ eliminates the need to aggressively re-tune the learning rate $\eta$.
* A common rule of thumb in industry is to set $\alpha = 2 \times r$ (or $\alpha = r$), which sets the scaling factor to $2.0$ or $1.0$.

---

## 4. Production Deployment: Zero-Overhead Weight Merging

During training, keeping the two paths separate is mandatory to update only $A$ and $B$.
In production serving (e.g., using vLLM or Ollama), maintaining two separate matrix multiplications per linear layer introduces latency and degrades kernel execution efficiency.

Because matrix multiplication is bilinear:
$$X W_0^T + \frac{\alpha}{r} X A^T B^T = X \left( W_0 + \frac{\alpha}{r} B A \right)^T$$

We compute:
$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} (B \cdot A)$$

We overwrite the weights of the base model with $W_{\text{merged}}$ and discard $A$ and $B$. The deployed model has **zero additional latency and zero additional memory footprint**.
