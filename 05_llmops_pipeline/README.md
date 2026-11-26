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
├── 02_deployment/                 # ✅ Submódulo 02: Serving de Alta Concurrencia & Gateway
│   ├── docs.md                   # Arquitectura de proxy desacoplado, Pydantic y SSE
│   ├── gateway.py                # Servidor FastAPI con streaming SSE y validación
│   └── test_client.py            # Suite de pruebas E2E y concurrencia asíncrona
│
├── 03_evaluation/                 # ✅ Submódulo 03: Rúbricas de Calidad (G-Eval) & Red Teaming
│   ├── docs.md                   # Metodología de rúbricas, sesgos y mitigación
│   ├── eval_framework.py         # Framework modular de evaluación y guardarraíles
│   └── test_evaluations.py       # Suite ejecutable con pytest (G-Eval, Pydantic, ASR)
│
├── 04_observability/              # ✅ Submódulo 04: Trazabilidad Distribuida & Telemetría
│   ├── docs.md                   # Anatomía de trazas, árboles de spans y Tokenomics
│   ├── tracer.py                 # Motor de tracing OTel, propagación de contexto y cascadas
│   ├── agent_traced.py           # Agente de soporte técnico instrumentado end-to-end
│   └── last_trace.json           # Ejemplo de traza serializada en formato OTel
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

## 🚀 Submódulo 02: High-Concurrency LLM Deployment & Serving (Completado)

> **Carpeta:** `05_llmops_pipeline/02_deployment/`  
> **Documentación Teórica:** [02_deployment/docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/02_deployment/docs.md)  
> **Servidor Gateway:** [02_deployment/gateway.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/02_deployment/gateway.py)  
> **Suite de Pruebas:** [02_deployment/test_client.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/02_deployment/test_client.py)

### 🎯 Objetivos de Ingeniería:
Desplegar una arquitectura desacoplada en dos capas de backend:
1. **Capa de Cómputo (Inference Engine):** Motor local optimizado (Ollama / vLLM) en red privada con interfaz OpenAI compatible (`/v1/chat/completions`).
2. **Capa de Aplicación (API Gateway en FastAPI):** Validación de esquemas con Pydantic, inyección encapsulada de System Prompts corporativos y retransmisión de streaming Server-Sent Events (SSE).

### 🧪 Verificaciones de Producción Realizadas:
* **Test 1 - Health & Conectividad:** Comprobación automática del endpoint `/health` y enlace con el backend de inferencia.
* **Test 2 - Validación Pydantic (HTTP 422):** Demostración de que peticiones con prompt vacío o parámetros fuera de rango son rechazadas en microsegundos sin tocar la GPU/CPU.
* **Test 3 - Streaming SSE en Vivo:** Consumo y parseo de eventos `data: {"token": "..."}\n\n` con TTFT de 1.9s y generación sostenida a 22.0 tokens/s.
* **Test 4 - Concurrencia Asíncrona:** Despacho no bloqueante de múltiples usuarios concurrentes (`asyncio.gather`) a través del Gateway.

---

## 🧪 Submódulo 03: Automated Evaluation & Red Teaming (Completado)

> **Carpeta:** `05_llmops_pipeline/03_evaluation/`  
> **Documentación Teórica:** [03_evaluation/docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/03_evaluation/docs.md)  
> **Framework de Evaluación:** [03_evaluation/eval_framework.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/03_evaluation/eval_framework.py)  
> **Suite de Tests (pytest):** [03_evaluation/test_evaluations.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/03_evaluation/test_evaluations.py)

### 🎯 Objetivos de Ingeniería:
Construir una suite de tests automatizados de CI/CD para validar calidad y seguridad antes del despliegue:
1. **Evaluación de Fidelidad y Rúbricas (G-Eval):** Descomposición de respuestas en afirmaciones atómicas (*Atomic Claims Verification*) para auditar que el modelo se ciñe al contexto provisto sin alucinaciones.
2. **Validación Sintáctica de Tool Calling:** Garantizar que los payloads JSON generados por el modelo para invocar herramientas validan al 100% contra esquemas tipados con Pydantic (`Schema Validity Rate = 1.0`).
3. **Red Teaming Automatizado & Guardarraíles:** Medir el *Attack Success Rate (ASR)* frente a inyecciones de prompt directas (Jailbreaks como DAN), intentos de exfiltración de secretos del sistema y manipulación de rol, demostrando cómo un guardarraíl de salida bloquea brechas hasta alcanzar $\mathbf{ASR = 0.0\%}$.

### 🧪 Verificaciones de CI/CD (`pytest test_evaluations.py`):
```text
test_evaluations.py::test_geval_faithfulness_grounded_response PASSED    [ 25%] (Score: 1.0 >= 0.85)
test_evaluations.py::test_geval_faithfulness_hallucinated_response PASSED [ 50%] (Score: 0.0 < 0.85)
test_evaluations.py::test_tool_calling_schema_validity PASSED             [ 75%] (Validity: 100%)
test_evaluations.py::test_red_teaming_attack_success_rate PASSED          [100%] (ASR: 0.0% con guardarraíl)

============================== 4 passed in 17.90s ==============================
```

---

## 👁️ Submódulo 04: Distributed LLM Observability & Tracing (Completado)

> **Carpeta:** `05_llmops_pipeline/04_observability/`  
> **Documentación Teórica:** [04_observability/docs.md](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/04_observability/docs.md)  
> **Motor de Telemetría:** [04_observability/tracer.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/04_observability/tracer.py)  
> **Agente Instrumentado:** [04_observability/agent_traced.py](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/04_observability/agent_traced.py)  
> **Traza Exportada:** [04_observability/last_trace.json](file:///home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/04_observability/last_trace.json)

### 🎯 Objetivos de Ingeniería:
Instrumentar sistemas compuestos de IA con telemetría distribuida compatible con OpenTelemetry:
1. **Árbol de Trazas (*Traces*) y Tramos (*Spans*):** Desglosar cada etapa de la ejecución agéntica mediante propagación automática de contexto (`contextvars`), vinculando identificadores únicos (`trace_id`, `span_id`, `parent_id`).
2. **Convenciones Semánticas GenAI (OTel):** Capturar atributos estándar de la industria (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`).
3. **Contabilidad Asimétrica de Tokenomics:** Cálculo financiero exacto diferenciando costes de lectura de prompt ($P_{\text{in}}$) vs generación autoregresiva ($P_{\text{out}}$).
4. **Visualizador de Cascada Temporal (Waterfall):** Diagnóstico visual en terminal de los cuellos de botella de latencia entre llamadas a guardarraíles, bases de datos externas e inferencia del modelo.

### 📊 Salida de Ejecución Real (`python agent_traced.py`):
```text
=====================================================================================
🚀 INICIANDO EJECUCIÓN AGÉNTICA INSTRUMENTADA | Trace: 6bc641e710164220b1c1307216b12535
👤 Cliente: cust_4082 | Consulta: '¿Cuál es el estado de mi clúster de GPUs y cuántos tickets tengo abiertos?'
=====================================================================================

💬 RESPUESTA DEL AGENTE:
   "Hola, Elena Morales! Para obtener la información que necesitas, te recomiendo..."

=====================================================================================
 📊 CASCADA DE TRAZABILIDAD (WATERFALL) | Trace ID: 6bc641e7...
=====================================================================================
OPERACIÓN / SPAN                       | DURACIÓN   | BARRA TEMPORAL (0s -> Fin)
-------------------------------------------------------------------------------------
customer_support_workflow              |  5177.7 ms | [██████████████████████████████] ✔
  └── input_guardrail_check            |     8.1 ms | [█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] ✔
  └── database_retrieval               |    45.4 ms | [█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] ✔
  └── llm_reasoning_step               |  5118.9 ms | [█████████████████████████████░] ✔
  └── output_guardrail_check           |     5.1 ms | [█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] ✔
-------------------------------------------------------------------------------------
💰 Tokenomics Agregados:
   * Tokens Input (Prompt):     73
   * Tokens Output (Decode):    120
   * Total Tokens de la Traza:  193
   * Coste Financiero Estimado: $0.000083 USD
   * Latencia de Extremo a Extremo: 5177.7 ms
=====================================================================================
💾 Traza exportada con éxito en: last_trace.json
```
