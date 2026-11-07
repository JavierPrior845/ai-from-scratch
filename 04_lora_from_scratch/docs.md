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
For an input activation batch $X \in \mathbb{R}^{b \times s \times k}$ (with batch size $b$ and sequence length $s$, representing $N = b \cdot s$ total tokens):

$$h = X W_0^T + \frac{\alpha}{r} \left( (X A^T) B^T \right)$$

* **Asociatividad clave:** $(X A^T) B^T$. Nunca multiplicamos $B \cdot A$ primero en el forward pass porque crearía una matriz intermedia densa gigante de $d \times k$. En su lugar, proyectamos secuencialmente los tokens de entrada $k \to r$ y luego $r \to d$.
* **Desglose formal del conteo de FLOPs (Líneas 33-34):**
  1. **Si usáramos una matriz densa $\Delta W \in \mathbb{R}^{d \times k}$:** Multiplicar $X \in \mathbb{R}^{(b \cdot s) \times k}$ por $\Delta W^T \in \mathbb{R}^{k \times d}$ requiere:
     $$\mathcal{O}(b \cdot s \cdot k \cdot d) \text{ operaciones}$$
  2. **En la rama LoRA asociativa:**
     * Proyección descendente $X A^T$: $(b \cdot s \times k) \times (k \times r) \implies \mathcal{O}(b \cdot s \cdot k \cdot r)$
     * Proyección ascendente $(X A^T) B^T$: $(b \cdot s \times r) \times (r \times d) \implies \mathcal{O}(b \cdot s \cdot r \cdot d)$
     * **Cómputo total de la rama adaptadora:**
       $$\mathcal{O}(b \cdot s \cdot (k \cdot r + r \cdot d)) = \mathcal{O}(b \cdot s \cdot r \cdot (k + d))$$
  3. **Ejemplo numérico real (LLaMA-7B: $k = d = 4096$, con $r = 8$):**
     * Rama densa: $4096 \times 4096 \approx 16.78$ millones de operaciones por token.
     * Rama LoRA: $8 \times (4096 + 4096) = 65.536$ operaciones por token.
     * **Reducción de coste computacional:** $\frac{k \cdot d}{r \cdot (k + d)} = \frac{4096 \times 4096}{8 \times 8192} = 256\times$ menos operaciones, además de evitar materializar matrices densas en memoria VRAM.

### 1.3 Ubicación Arquitectónica y Dinámica en el Transformer

#### ¿Dónde se colocan las matrices $A$ y $B$?
Las matrices $A$ y $B$ **no se colocan antes ni después del Transformer en su conjunto**, sino **en paralelo a capas lineales específicas (`nn.Linear`)**:

```
                       Entrada X  (dimensión k)
                          /                    \
                         /                      \
                        v                        v
               [ W_0 congelado ]              [ A ] (k -> r)
                (dimensión d)                    v
                        |                     [ B ] (r -> d)
                        |                        v
                        |                  * (alpha / r)
                        \                        /
                         \                      /
                          + ----> ( Suma ) <--- +
                                     v
                              Salida h (dimensión d)
```

#### ¿A qué matrices de pesos se aplican?
Cada proyección lineal que se decide adaptar recibe **su propio par independiente $(A, B)$** (no se comparten matrices entre capas):

1. **Atención Multi-Cabeza (MHA):**
   * **Original (Hu et al., 2021):** Se aplicaba únicamente a las proyecciones de **Query ($W_q$)** y **Value ($W_v$)**, manteniendo congeladas $W_k$ y $W_{out}$. Demostraron que adaptar $W_q$ y $W_v$ era suficiente para igualar el fine-tuning completo.
   * **Enfoque moderno (QLoRA / PEFT):** Se suele aplicar a todas las proyecciones de atención: $W_q, W_k, W_v, W_o$.
2. **Capas Feed-Forward (MLP / FFN):**
   * En modelos modernos (como LLaMA, Mistral) se aplica a las proyecciones $W_{gate}, W_{up}, W_{down}$.
3. **Clarificación sobre Backpropagation:**
   * La retropropagación no tiene "matrices de pesos propias"; es el algoritmo de diferenciación automática que computa los gradientes de la pérdida sobre las matrices existentes del forward.
   * Al congelar los pesos pre-entrenados ($W_0$.`requires_grad = False`), durante el backward **no se calculan ni almacenan gradientes para $W_0$**, ni se guardan estados del optimizador (momentos $m_t, v_t$ de AdamW para $W_0$). Únicamente $A$ y $B$ reciben gradientes y consumen memoria de optimizador.

---

## 2. Gradient Dynamics & Optimization

### 2.1 Backpropagation Derivatives (Deducción por Regla de la Cadena)
Consideremos la propagación hacia adelante de la rama LoRA descompuesta como una red lineal de 2 etapas sin activación no-lineal intermedia:
1. **Activación intermedia latente:** $Z = X A^T \in \mathbb{R}^{N \times r}$ (donde $N = b \cdot s$)
2. **Salida adaptadora:** $\Delta h = \frac{\alpha}{r} Z B^T \in \mathbb{R}^{N \times d}$
3. **Salida combinada:** $h = X W_0^T + \Delta h \in \mathbb{R}^{N \times d}$

Dada la función de pérdida escalar $\mathcal{L}$ y el gradiente de salida que desciende de las capas superiores $\nabla_h \mathcal{L} = \frac{\partial \mathcal{L}}{\partial h} \in \mathbb{R}^{N \times d}$:

Por la regla de la suma:
$$\frac{\partial \mathcal{L}}{\partial \Delta h} = \nabla_h \mathcal{L} \quad \text{y} \quad \frac{\partial \mathcal{L}}{\partial h_{\text{base}}} = \nabla_h \mathcal{L}$$

#### 1. Gradiente respecto a la matriz $B$ ($\mathbb{R}^{d \times r}$):
Como $\Delta h_i = \frac{\alpha}{r} Z_i B^T$, la derivada respecto a $B$ acumula sobre todos los tokens del lote ($N = b \cdot s$):
$$\nabla_B \mathcal{L} = \frac{\alpha}{r} (\nabla_h \mathcal{L})^T Z = \frac{\alpha}{r} (\nabla_h \mathcal{L})^T (X A^T)$$
* **Dimensión:** $[d \times N] \times [N \times r] \implies [d \times r]$.

#### 2. Gradiente respecto a la activación latente $Z$ ($\mathbb{R}^{N \times r}$):
El gradiente retrocede a través de $B$ hacia el espacio latente de rango $r$:
$$\nabla_Z \mathcal{L} = \frac{\alpha}{r} (\nabla_h \mathcal{L}) B$$
* **Dimensión:** $[N \times d] \times [d \times r] \implies [N \times r]$.

#### 3. Gradiente respecto a la matriz $A$ ($\mathbb{R}^{r \times k}$):
Dado que $Z = X A^T$:
$$\nabla_A \mathcal{L} = (\nabla_Z \mathcal{L})^T X = \frac{\alpha}{r} \left( (\nabla_h \mathcal{L}) B \right)^T X$$
* **Dimensión:** $[r \times N] \times [N \times k] \implies [r \times k]$.

#### 4. Gradiente transmitido a la capa anterior ($\nabla_X \mathcal{L} \in \mathbb{R}^{N \times k}$):
Aunque los pesos base $W_0$ están congelados y no se actualizan ($\nabla_{W_0} \mathcal{L} = \text{None}$), $W_0$ **sí actúa como transmisor** para que los gradientes sigan fluyendo hacia las capas anteriores del Transformer:
$$\nabla_X \mathcal{L} = \underbrace{(\nabla_h \mathcal{L}) W_0}_{\text{flujo por pesos base}} + \underbrace{\frac{\alpha}{r} (\nabla_h \mathcal{L}) B A}_{\text{flujo por adaptador LoRA}}$$

---

### 2.2 Dinámica de la Inicialización Asimétrica ($A \sim \mathcal{N}, B = 0$) en el Paso 0

La elección de inicializar $B = 0$ y $A \sim \mathcal{N}(0, \sigma^2)$ no es arbitraria; obedece a un equilibrio matemático crítico entre **preservación de representaciones** y **rotura de simetría**:

1. **¿Qué ocurre si ambos $A=0$ y $B=0$?**
   * $\nabla_A \mathcal{L} \propto B = 0$
   * $\nabla_B \mathcal{L} \propto A = 0$
   * Ambos gradientes serían estrictamente nulos en el paso 0. La red quedaría atrapada en un punto de silla sin poder aprender.
2. **¿Qué ocurre si ambos $A$ y $B$ se inicializan aleatoriamente?**
   * Al paso 0, $\Delta W = \frac{\alpha}{r} B \cdot A \neq 0$.
   * Se inyectaría ruido gaussiano aleatorio sobre $W_0$, destruyendo instantáneamente el conocimiento adquirido durante el pre-entrenamiento.
3. **La solución elegante de LoRA ($B = 0$, $A \neq 0$):**
   * **Forward inicial:** $\Delta W = \frac{\alpha}{r} (0 \cdot A) = 0$. Comienza con un mapeo de identidad exacto.
   * **Gradiente de $B$ en el paso 0:** $\nabla_B \mathcal{L} \propto (\nabla_h \mathcal{L})^T (X A^T) \neq 0$ (porque $A \neq 0$ y $X \neq 0$).
   * **Gradiente de $A$ en el paso 0:** $\nabla_A \mathcal{L} \propto B^T = 0$.
   * **Evolución en el paso 1:** El optimizador actualiza $B$:
     $$B^{(1)} = B^{(0)} - \eta \cdot \nabla_B \mathcal{L} \neq 0$$
     A partir del paso 1, como $B \neq 0$, tanto $A$ como $B$ reciben gradientes no nulos, rompiendo la simetría de forma completamente orgánica.

---

### 2.3 Impacto en Memoria VRAM de los Estados del Optimizador (AdamW)

En el fine-tuning tradicional, el mayor consumidor de memoria VRAM no son los pesos, sino el **optimizador**:

* **Optimizador AdamW:** Para cada parámetro escalar $\theta$, mantiene dos momentos en coma flotante de 32 bits ($4 \text{ bytes}$ cada uno):
  1. Primer momento $m_t$ (media móvil del gradiente): $4 \text{ bytes}$
  2. Segundo momento $v_t$ (varianza móvil del gradiente al cuadrado): $4 \text{ bytes}$
  * **Sobrecoste por parámetro entrenable:** $8 \text{ bytes}$.
* **Comparativa para un modelo de 7.000 millones de parámetros (7B):**
  * **Full Fine-Tuning:**
    * Pesos del modelo (fp16): $7 \times 2 = 14 \text{ GB}$
    * Gradientes (fp16): $7 \times 2 = 14 \text{ GB}$
    * Estados AdamW ($m_t, v_t$ en fp32): $7 \times 8 = 56 \text{ GB}$
    * **Total solo en parámetros/optimizador:** $\sim 84 \text{ GB}$ de VRAM (requiere múltiples GPUs de 80 GB).
  * **Fine-Tuning con LoRA ($r=8$, adaptando $W_q, W_v$ $\sim 0.1\%$ de parámetros):**
    * Pesos base $W_0$ congelados (fp16): $14 \text{ GB}$
    * Pesos LoRA $A, B$ (fp16): $\approx 7 \text{ MB}$
    * Gradientes LoRA (fp16): $\approx 7 \text{ MB}$
    * Estados AdamW (solo para $A, B$): $\approx 28 \text{ MB}$
    * **Ahorro en optimizador:** De $56.000 \text{ MB}$ a $28 \text{ MB}$ (**reducción de $2000\times$**). Puede entrenarse en una única GPU de consumo (ej. RTX 3090/4090 de 24 GB).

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
