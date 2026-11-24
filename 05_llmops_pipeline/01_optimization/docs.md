# ⚡ LLMOps Optimization: Memory Bandwidth, KV-Cache & Disaggregated Serving

> **Companion Document for:** `/home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization`  
> **Topic:** Hardware bottlenecks, Attention caching mechanics, and Modern Serving Architectures

---

## 1. El Cuello de Botella de Hardware: Memory Bandwidth vs. Compute

En la inferencia de Modelos de Lenguaje (LLMs), el rendimiento no está limitado uniformemente por la potencia de cálculo (FLOPs). Depende críticamente de la relación entre el **cómputo realizado** y los **bytes transferidos desde la memoria VRAM a los núcleos de cómputo (Tensor Cores)**.

### 1.1 El Modelo Roofline y la Intensidad Operativa
La **Intensidad Operativa** ($I$) se define como:
$$I = \frac{\text{Operaciones de Cómputo (FLOPs)}}{\text{Datos Transferidos desde Memoria (Bytes)}}$$

* Si $I > \text{Codo del Roofline}$: La GPU es **Compute-Bound** (satura los núcleos de cómputo; el procesador trabaja al 100%).
* Si $I < \text{Codo del Roofline}$: La GPU es **Memory-Bandwidth Bound** (los núcleos pasan el 90-98% del tiempo ociosos esperando la llegada de datos por el bus de VRAM).

```
  Throughput
   (FLOP/s) ▲
            │                       ┌────────────────────────────── Saturación de Cómputo
            │                      /                                (Compute-Bound: PREFILL)
 Peak FLOPs ┼─────────────────────●
            │                    /
            │                   /
            │                  /
            │                 /  Pendiente = Memory Bandwidth
            │                /   (Memory-Bound: DECODE)
            │               /
            └──────────────┴──────────────────────────────────────►
                         Codo      Intensidad Operativa (FLOPs / Byte)
```

---

### 1.2 Dicotomía: Fase Prefill vs. Fase Decode

| Característica | Fase de Prefill (Prompt) | Fase de Decode (Generación) |
| :--- | :--- | :--- |
| **Entrada por paso** | $N$ tokens del prompt simultáneos ($N \gg 1$) | $1$ único token generado ($N = 1$) |
| **Operación matricial** | **GEMM** (Matriz $\times$ Matriz: $[B, N, d] \times [d, d]$) | **GEMV** (Vector $\times$ Matriz: $[B, 1, d] \times [d, d]$) |
| **Régimen de ejecución** | **Compute-Bound** | **Memory-Bandwidth Bound** |
| **Métrica de rendimiento** | **TTFT** (*Time To First Token*) | **TPOT** (*Time Per Output Token*) |
| **Throughput típico** | Miles de tokens / segundo | Decenas de tokens / segundo |
| **Uso de Tensor Cores** | $\approx 90\% - 100\%$ | $\approx 2\% - 10\%$ |

#### ¿Por qué el Decode es el cuello de botella económico?
Para generar **un solo token** en un modelo de 7.000 millones de parámetros en FP16 ($\approx 14\text{ GB}$ de pesos):
$$\text{Tiempo mínimo de lectura} = \frac{14\text{ GB}}{\text{Memory Bandwidth (GB/s)}}$$

* En una GPU con $1.000\text{ GB/s}$ de ancho de banda: $\frac{14}{1.000} = 14\text{ ms} \implies \approx 71\text{ tokens/segundo}$ teóricos máximos.
* Los Tensor Cores calculan la proyección en microsegundos, pero el bus de memoria tarda 14 milisegundos en transportar los 14 GB de la capa.

---

## 2. Interferencia Prefill/Decode y Desagregación (Splitwise / Mooncake)

En sistemas monolíticos de *Continuous Batching*, cuando un lote de peticiones está en fase de **Decode** (avanzando fluidamente a 60 tokens/s) y llega repentinamente una petición con un prompt largo (ej. un PDF de 8.000 tokens en **Prefill**):

1. **Monopolio de Cómputo:** El prompt de 8.000 tokens requiere cientos de miles de millones de FLOPs y satura todos los núcleos de cálculo durante 300-800 ms.
2. **Jitter de Streaming:** Durante ese periodo, las peticiones en fase Decode sufren un parón inmediato en su generación.

```
Monolítico (Interferencia):
Time ──► [Decode t1] ──► [Decode t2] ──► [ PREFILL 8.000 TOKENS (500 ms) ] ──► [Decode t3]
                                         └────────── Jitter / Congelación ────────┘
```

### Arquitectura Desagregada (Disaggregated Serving)
Sistemas modernos de producción a gran escala (**Splitwise, DistServe, Mooncake**) separan físicamente el hardware:

```
                                  [ Peticiones Entrantes ]
                                             │
                         ┌───────────────────┴───────────────────┐
                         ▼                                       ▼
            POOL DE PREFILL (Compute-Heavy)             POOL DE DECODE (Bandwidth-Heavy)
            - Alto Tensor Parallelism (TP=4 u 8)        - Batching masivo continuo
            - Maximiza saturación de FLOPs              - Cero interrupciones de prompt
            - Minimiza TTFT                             - TPOT constante y fluido
                         │                                       ▲
                         └───── Transferencia KV-Cache ──────────┘
                                (RDMA / PCIe / NVLink)
```

1. **Pool de Prefill:** Procesa los prompts largos a máxima velocidad de FLOPs.
2. **Transferencia de Estado:** Los tensores $K$ y $V$ calculados se envían por red de baja latencia (**RDMA InfiniBand / RoCE a 400-800 Gbps**) al pool de Decode.
3. **Pool de Decode:** Genera tokens de manera continua sin sufrir picos de latencia por nuevos usuarios.

---

## 3. Mecánica Matemática de la KV-Cache

### 3.1 Fundamentos y Formulación
Dada la ecuación de atención autorregresiva causal:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

En el paso $t$, entra un único vector de token $x_t \in \mathbb{R}^{1 \times d_{\text{model}}}$.
* Se calculan sus proyecciones:
  $$q_t = x_t W_Q \in \mathbb{R}^{1 \times d_k}, \quad k_t = x_t W_K \in \mathbb{R}^{1 \times d_k}, \quad v_t = x_t W_V \in \mathbb{R}^{1 \times d_v}$$

Debido a la **máscara causal**, los tokens pasados $1, \dots, t-1$ no pueden atender a tokens futuros. Sus representaciones ya fueron consolidadas y sus Queries $q_1, \dots, q_{t-1}$ nunca más se vuelven a requerir.

Por tanto:
* **Query ($Q$):** Solo se calcula para el token actual: $q_t \in \mathbb{R}^{1 \times d_k}$ (**NO se cachea**).
* **Key ($K$) y Value ($V$):** El nuevo vector se concatena como una **fila adicional** a las matrices históricas:

$$K_{\text{cache}}^{(t)} = \begin{bmatrix} K_{\text{cache}}^{(t-1)} \\ \hline k_t \end{bmatrix} \in \mathbb{R}^{t \times d_k}, \qquad V_{\text{cache}}^{(t)} = \begin{bmatrix} V_{\text{cache}}^{(t-1)} \\ \hline v_t \end{bmatrix} \in \mathbb{R}^{t \times d_v}$$

### 3.2 Operación de Atención con Caché en el Paso $t$
1. **Atención Cruzada Vector-Matriz:**
   $$\text{Scores}_t = q_t \cdot \left( K_{\text{cache}}^{(t)} \right)^T \in \mathbb{R}^{1 \times t}$$
2. **Distribución de Atención:**
   $$A_t = \text{softmax}\left(\frac{\text{Scores}_t}{\sqrt{d_k}}\right) \in \mathbb{R}^{1 \times t}$$
3. **Agregación de Valores:**
   $$\text{Out}_t = A_t \cdot V_{\text{cache}}^{(t)} \in \mathbb{R}^{1 \times d_v}$$

* **Sin KV-Cache:** Cómputo cuadrático $\mathcal{O}(t^2)$ por token.
* **Con KV-Cache:** Cómputo lineal $\mathcal{O}(t)$ por token; proyección de pesos $\mathcal{O}(1)$.

---

### 3.3 Ecuación de Consumo de Memoria VRAM de la KV-Cache
La memoria consumida por la KV-Cache para una secuencia crece estrictamente de forma lineal con la longitud de contexto $L$ y el número de usuarios concurrentes $B$:

$$\text{Memoria KV (Bytes)} = 2 \times n_{\text{layers}} \times n_{\text{heads}} \times d_{\text{head}} \times L \times \text{bytes\_per\_element} \times B$$

* El factor $2$ corresponde a las dos matrices almacenadas ($K$ y $V$).
* En FP16: $\text{bytes\_per\_element} = 2$.
* En FP8: $\text{bytes\_per\_element} = 1$.

#### Ejemplo: LLaMA-3-8B ($n_{\text{layers}}=32, n_{\text{kv\_heads}}=8 \text{ (GQA)}, d_{\text{head}}=128$, en FP16):
$$\text{Bytes por token} = 2 \times 32 \times 8 \times 128 \times 2 = 131.072\text{ bytes} \approx 128\text{ KB por token}$$

* Para 1 usuario con $32.768$ tokens: $32.768 \times 128\text{ KB} = \mathbf{4\text{ GB de VRAM}}$.
* Para 16 usuarios concurrentes con $32.768$ tokens: $16 \times 4\text{ GB} = \mathbf{64\text{ GB de VRAM}}$ (supera en $4\times$ el tamaño del propio modelo de 8B).

---

## 4. Técnicas de Gestión y Mitigación de la KV-Cache en Producción

### 4.1 PagedAttention (vLLM)
Inspirado en la memoria virtual con paginación de los sistemas operativos:
* Elimina la reserva de bloques de memoria contiguos preasignados.
* Divide la KV-Cache en pequeños bloques no contiguos de tamaño fijo (ej. 16 tokens).
* Reduce la fragmentación interna y externa de memoria del **$60\% - 80\%$ a menos del $4\%$**.

### 4.2 Prefix Caching con Radix Trees
En conversaciones multi-turno y aplicaciones RAG, los prompts comparten un largo historial común:
* Los motores de inferencia mantienen un árbol de prefijos (**Radix Tree**) en VRAM.
* Si el turno $N$ repite los primeros $15.000$ tokens del turno $N-1$, **no se reasigna memoria ni se recomputa la atención**. Ambas peticiones apuntan a los mismos bloques físicos de memoria mediante punteros.

### 4.3 Multi-Head Latent Attention (MLA - DeepSeek-V2/V3)
Comprime los vectores $K$ y $V$ de alta dimensión en un espacio latente de baja dimensión $c^{KV}$ antes de almacenarlos en caché:
* Durante el cálculo de atención, los vectores completos se reconstruyen al vuelo en SRAM.
* **Impacto:** Reduce la huella de memoria de la KV-Cache en un **$93\%$** respecto a Multi-Head Attention estándar.

### 4.4 Jerarquía de Caching (Tiered Offloading: VRAM $\to$ Host RAM $\to$ SSD)
Sistemas distribuidos como **Mooncake** implementan expulsión (*eviction*) inteligente:
* Sesiones inactivas se mueven de la VRAM de la GPU a la memoria RAM del sistema (DDR5) o a SSDs NVMe de alta velocidad.
* Al recibir una nueva interacción del usuario, los bloques de prefijo se recuperan asíncronamente en VRAM mediante *pre-fetching*.

---

## 5. Cuadro Comparativo de Técnicas de Optimización

| Técnica | Cuello de Botella Mitigado | Beneficio Clave | Compensación (Trade-off) |
| :--- | :--- | :--- | :--- |
| **Cuantización de Pesos (AWQ/GPTQ)** | Memory Bandwidth (Decode) | Velocidad de TPOT hasta $3\times - 4\times$ mayor; menor VRAM de modelo. | Pérdida marginal de perplejidad si no se calibra adecuadamente. |
| **PagedAttention** | Fragmentación de VRAM | Permite duplicar o triplicar el batch size concurrente. | Ligera sobrecarga de indirección de punteros de página. |
| **Desagregación Prefill/Decode** | Interferencia y Jitter | TTFT mínimo y TPOT perfectamente estable sin interrupciones. | Requiere infraestructura de red de ultra alta velocidad (RDMA). |
| **Prefix Caching** | TTFT y Cómputo redundante | Respuesta casi instantánea en prompts multi-turno o RAG. | Complejidad en la gestión de políticas de desalojo (LRU). |
| **GQA / MLA** | Crecimiento de KV-Cache | Reducción del 75% al 93% en la huella de memoria dinámica. | Requiere soporte nativo en la arquitectura del modelo. |

