# 🛠️ Módulo 05: LLMOps Pipeline & Production Engineering

> **Ubicación:** `/home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/`  
> **Objetivo:** Laboratorio práctico y modular de ingeniería de producción para modelos de lenguaje. Complementa la serie *From Scratch* implementando las 4 disciplinas críticas para operar LLMs en entornos empresariales reales: **Optimización & Cuantización**, **Despliegue & Serving (vLLM)**, **Evaluación Automatizada (G-Eval / DeepEval)** y **Observabilidad & Telemetría (OpenTelemetry / Opik)**.

---

## 📁 Estructura del Módulo

```
05_llmops_pipeline/
├── 01_optimization/           # ✅ Benchmark de KV-Cache, Memory Bandwidth y TTFT vs TPOT
│   ├── docs.md               # Análisis teórico de cuellos de botella de hardware y desagregación
│   ├── benchmark_optimization.py # Benchmark empírico de streaming y latencias
│   └── README.md             # Guía y resultados del laboratorio de optimización
│
├── 02_deployment/             # ⏳ Serving de alta concurrencia con vLLM y API Gateway
│   ├── docs.md               # Arquitectura de proxy desacoplado y Multi-LoRA
│   └── README.md             # Guía de despliegue y serving local
│
├── 03_evaluation/             # ⏳ Suites de tests de calidad (G-Eval) y seguridad (Red Team)
│   ├── docs.md               # Metodología de rúbricas y mitigación de sesgos
│   └── README.md             # Guía de testing automatizado con DeepEval
│
├── 04_observability/          # ⏳ Trazabilidad distribuida con OpenTelemetry / Opik
│   ├── docs.md               # Anatomía de trazas y árboles de spans en llamadas agénticas
│   └── README.md             # Guía de instrumentación y monitorización
│
└── README.md                 # Visión general del módulo (Este archivo)
```

---

## 🧭 Flujo End-to-End de Ingeniería

```mermaid
flowchart LR
    M1["1. Optimización (Completado)"] -->|Cuantización GGUF/AWQ & KV-Cache| M2["2. Despliegue Serving"]
    M2 -->|Servidor en Streaming / SSE| M3["3. Evaluación G-Eval"]
    M3 -->|Validado en CI/CD| M4["4. Observabilidad en Vivo"]
    M4 -->|Tracing de Spans y Costes| Prod["Producción Estable"]
```

---

## ⚡ Submódulo 01: LLM Optimization & Memory Benchmarking (Completado)

* **Documentación Teórica:** [01_optimization/docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/docs.md)
* **Script de Pruebas:** [01_optimization/benchmark_optimization.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/benchmark_optimization.py)
* **README Detallado:** [01_optimization/README.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/01_optimization/README.md)

### Conceptos Clave Demostrados:
1. **Memory-Bandwidth Bound en la fase Decode:** Por qué mover los pesos por el bus de memoria domina el tiempo por token (GEMV) y deja a los núcleos de cómputo en reposo.
2. **Compute-Bound en la fase Prefill:** Por qué el primer token (TTFT) escala proporcionalmente a la longitud del prompt (GEMM).
3. **Mecánica de la KV-Cache:** Por qué $Q$ se procesa como un vector $[1 \times d]$ descartable mientras que $K$ y $V$ acumulan filas, generando cuellos de botella de VRAM que requieren soluciones como **PagedAttention**, **Prefix Caching** y **Desagregación Prefill/Decode** (Mooncake / Splitwise).

### Resultados Empíricos del Benchmark:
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
