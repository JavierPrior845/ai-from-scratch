# 🛠️ Módulo 05: LLMOps Pipeline & Production Engineering

> **Ubicación:** `/home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/`  
> **Objetivo:** Laboratorio práctico y modular de ingeniería de producción para modelos de lenguaje. Complementa la serie *From Scratch* implementando las 4 disciplinas críticas para operar LLMs en entornos empresariales reales: **Optimización & Cuantización**, **Despliegue & Serving (vLLM)**, **Evaluación Automatizada (G-Eval / DeepEval)** y **Observabilidad & Telemetría (OpenTelemetry / Opik)**.

---

## 📁 Estructura del Módulo

```
05_llmops_pipeline/
├── 01_optimization/           # Benchmark de KV-Cache, AWQ/GGUF y Continuous Batching
│   ├── docs.md               # Análisis teórico de cuellos de botella de hardware
│   └── README.md             # Guía del laboratorio de optimización
│
├── 02_deployment/             # Serving de alta concurrencia con vLLM y API Gateway
│   ├── docs.md               # Arquitectura de proxy desacoplado y Multi-LoRA
│   └── README.md             # Guía de despliegue y serving local
│
├── 03_evaluation/             # Suites de tests de calidad (G-Eval) y seguridad (Red Team)
│   ├── docs.md               # Metodología de rúbricas y mitigación de sesgos
│   └── README.md             # Guía de testing automatizado con DeepEval
│
├── 04_observability/          # Trazabilidad distribuida con OpenTelemetry / Opik
│   ├── docs.md               # Anatomía de trazas y árboles de spans en llamadas agénticas
│   └── README.md             # Guía de instrumentación y monitorización
│
└── README.md                 # Visión general del módulo (Este archivo)
```

---

## 🧭 Flujo End-to-End de Ingeniería

```mermaid
flowchart LR
    M1[1. Optimización] -->|Modelo Comprimido AWQ/FP8| M2[2. Despliegue vLLM]
    M2 -->|Servidor en Streaming / SSE| M3[3. Evaluación G-Eval]
    M3 -->|Validado en CI/CD| M4[4. Observabilidad en Vivo]
    M4 -->|Tracing de Spans y Costes| Prod[Producción Estable]
```
