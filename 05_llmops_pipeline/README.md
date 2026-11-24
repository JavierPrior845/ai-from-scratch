# 🛠️ Módulo 05: LLMOps Pipeline & Production Engineering

> **Ubicación:** `/home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/`  
> **Objetivo:** Laboratorio práctico y modular de ingeniería de producción para modelos de lenguaje. Complementa la serie *From Scratch* implementando las 4 disciplinas críticas para operar LLMs en entornos empresariales reales: **Optimización & Cuantización**, **Despliegue & Serving**, **Evaluación Automatizada (G-Eval / DeepEval)** y **Observabilidad & Telemetría (OpenTelemetry / Opik)**.

---

## 📁 Estructura del Módulo

```
05_llmops_pipeline/
├── 01_optimization/               # ✅ Submódulo 01: Cuellos de Botella de Hardware & KV-Cache
│   ├── docs.md                   # Análisis formal: Memory Bandwidth, Roofline y Desagregación
│   └── benchmark_optimization.py # Benchmark empírico de streaming TTFT vs TPOT
│
├── 02_deployment/                 # ⏳ Submódulo 02: Serving de Alta Concurrencia & Gateway
│   └── docs.md                   # Arquitectura de proxy desacoplado y Multi-LoRA
│
├── 03_evaluation/                 # ⏳ Submódulo 03: Rúbricas de Calidad (G-Eval) & Red Teaming
│   └── docs.md                   # Metodología de rúbricas y mitigación de sesgos
│
├── 04_observability/              # ⏳ Submódulo 04: Trazabilidad Distribuida & Telemetría
│   └── docs.md                   # Anatomía de trazas y árboles de spans agénticos
│
└── README.md                     # Guía centralizada completa de LLMOps (Este archivo)
```

---

## 🧭 Flujo End-to-End de Ingeniería

```mermaid
flowchart LR
    M1["1. Optimización"] -->|Modelo Cuantizado & KV-Cache| M2["2. Despliegue Serving"]
    M2 -->|Servidor en Streaming / SSE| M3["3. Evaluación G-Eval"]
    M3 -->|Validado en CI/CD| M4["4. Observabilidad en Vivo"]
    M4 -->|Tracing de Spans y Costes| Prod["Producción Estable"]
```

---

## ⚡ Submódulo 01: LLM Optimization & Memory Benchmarking (Completado)

> **Carpeta:** `05_llmops_pipeline/01_optimization/`  
> **Documentación Teórica:** [01_optimization/docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/docs.md)  
> **Código de Pruebas:** [01_optimization/benchmark_optimization.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/benchmark_optimization.py)

### 🎯 Objetivos de Ingeniería:
1. **Memory-Bandwidth Bound en la fase Decode:** Por qué mover pesos desde la memoria a los núcleos domina el tiempo por token en multiplicaciones vector-matriz (GEMV).
2. **Compute-Bound en la fase Prefill:** Por qué el tiempo del primer token (TTFT) escala proporcionalmente a la longitud del prompt en multiplicaciones matriz-matriz (GEMM).
3. **Mecánica Matemática de la KV-Cache:** Por qué $Q$ se procesa como un vector $[1 \times d]$ descartable mientras que $K$ y $V$ acumulan filas ($[t \times d]$).
4. **Interferencia Prefill/Decode y Desagregación:** Cómo mitigar el *Jitter* (congelación de streaming) separando pools físicos de Prefill y Decode (**Mooncake / Splitwise**).

### 📊 Resultados del Benchmark Local (Ollama con `qwen2.5-coder:1.5b` en Q4_K_M):
```text
================================================================================
MÉTRICA                        | ESCENARIO A (Corto)  | ESCENARIO B (Largo) 
--------------------------------------------------------------------------------
Tokens de Prompt (Prefill)     | 43                   | 1041                
Tokens Generados (Decode)      | 40                   | 34                  
TTFT (Latencia arranque)       | 399.3             ms | 7387.6            ms
TPOT (Tiempo / token)          | 41.4              ms | 49.3              ms
Throughput Decode              | 24.1            tok/s | 20.3            tok/s
================================================================================
```
* **Diagnóstico:** El TTFT se incrementó **$18.5\times$** con el prompt largo, mientras que el TPOT de Decode se mantuvo estable a **~41-49 ms/token (~20-24 tokens/s)** acotado por leer los 940 MB de pesos del modelo por cada token generado.

---

## 🚀 Submódulo 02: High-Concurrency LLM Deployment & Serving

> **Carpeta:** `05_llmops_pipeline/02_deployment/`  
> **Documentación Teórica:** [02_deployment/docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/02_deployment/docs.md)

### 🎯 Objetivos de Ingeniería:
Desplegar un servidor de inferencia de producción desacoplado en dos capas:
1. **Motor de Inferencia:** Exponer un servidor local optimizado con *PagedAttention* y *Continuous Batching*, compatible con la especificación de API OpenAI (`/v1/chat/completions`).
2. **API Gateway / Proxy Envolvente (FastAPI):** Implementar la capa de aplicación con validación estricta de esquemas (Pydantic), inyección de System Prompts y streaming en tiempo real vía *Server-Sent Events* (SSE).

### 🏗️ Hoja de Ruta de Implementación:
* **Gateway de Aplicación (`gateway.py`):**
  * Endpoint `POST /api/chat` en FastAPI con control de cuotas y validación de tipos:
    ```python
    class ChatRequest(BaseModel):
        query: str
        user_id: str
        max_tokens: int = 256
    ```
  * Streaming asíncrono hacia el cliente utilizando `StreamingResponse` de FastAPI.
* **Entregable:** Servidor proxy desacoplado capaz de canalizar streaming fluido hacia clientes frontend o servicios externos.

---

## 🧪 Submódulo 03: Automated Evaluation & Red Teaming (DeepEval / G-Eval)

> **Carpeta:** `05_llmops_pipeline/03_evaluation/`  
> **Documentación Teórica:** [03_evaluation/docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/03_evaluation/docs.md)

### 🎯 Objetivos de Ingeniería:
Construir una suite de tests automatizados de CI/CD para validar calidad y seguridad antes de producción:
1. **Evaluación de Fidelidad y Rúbricas (G-Eval / DeepEval):** Auditar que el modelo responde estrictamente al contexto provisto sin alucinaciones mediante rúbricas objetivas.
2. **Validación Sintáctica de Tool Calling:** Verificar la precisión de selección de herramientas y la conformidad del payload JSON contra esquemas Pydantic.
3. **Red Teaming Automatizado:** Medir el *Attack Success Rate (ASR)* frente a inyecciones de prompt directas e indirectas (Jailbreaks).

### 🏗️ Hoja de Ruta de Implementación:
* **Test de Calidad con Rúbrica G-Eval en `pytest`:**
  ```python
  def test_summarization_quality():
      metric = GEval(
          name="Fidelidad y Concisión",
          criteria="Determina si el resumen captura los puntos clave sin inventar datos fácticos.",
          evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT]
      )
      assert_test(test_case, [metric])
  ```
* **Batería de Red Teaming:** 5 escenarios de inyección de prompt para verificar que los guardarraíles bloquean el ataque (`ASR = 0%`).
* **Entregable:** Suite de tests `test_evaluations.py` integrable en pipelines de CI/CD.

---

## 👁️ Submódulo 04: Distributed LLM Observability & Tracing (OpenTelemetry / Opik)

> **Carpeta:** `05_llmops_pipeline/04_observability/`  
> **Documentación Teórica:** [04_observability/docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/04_observability/docs.md)

### 🎯 Objetivos de Ingeniería:
Instrumentar aplicaciones de IA para capturar telemetría distribuida en tiempo real:
1. **Árbol de Trazas (*Traces*) y Tramos (*Spans*):** Desglosar cada nodo de una llamada agéntica (clasificación $\to$ recuperación RAG $\to$ llamada a tool $\to$ inferencia LLM $\to$ guardarraíl).
2. **Auditoría de Costes y Tokens:** Contabilizar tokens de entrada/salida y coste financiero acumulado por sesión y por usuario.
3. **Depuración de Fallos en Vivo:** Capturar excepciones y fallos de herramientas con su stacktrace en el panel de observabilidad.

### 🏗️ Hoja de Ruta de Implementación:
* **Decoración de Funciones y Herramientas (`@track`):**
  ```python
  import opik

  @opik.track(name="retrieve_documents")
  def retrieve(query: str):
      ...

  @opik.track(name="agent_reasoning")
  def run_agent(query: str):
      ...
  ```
* **Verificación de Dashboard:** Visualización de la cascada de latencias (*waterfall*), inputs/outputs crudos y detección de cuellos de botella en producción.
* **Entregable:** Script `agent_traced.py` que emite trazas jerárquicas completas hacia el backend de telemetría.
