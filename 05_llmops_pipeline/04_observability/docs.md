# 👁️ LLMOps Distributed Observability, Tracing & Tokenomics

> **Companion Document for:** `/home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/04_observability`  
> **Topic:** Distributed Tracing, Hierarchical Span Trees, OpenTelemetry GenAI Standards & Cost Accounting

---

## 1. Por qué la Observabilidad Tradicional Falla en Sistemas con LLMs

En la ingeniería de software clásica, los registros planos (*logs* de texto en `stdout`) y las métricas de servidor (CPU, uso de RAM, códigos HTTP) bastaban para diagnosticar la salud de una aplicación. 

En arquitecturas agénticas y sistemas compuestos de IA (RAG + Function Calling + Guardarraíles), este enfoque colapsa por tres motivos:

1. **Grafos Dinámicos y No Deterministas:** Una sola interacción de usuario puede disparar múltiples llamadas encadenadas a modelos, herramientas y bases de datos vectoriales. Los logs lineales se entremezclan y hacen imposible reconstruir el hilo de pensamiento del agente.
2. **Asimetría de Costes (Tokenomics):** Un error de diseño en un bucle de razonamiento puede disparar miles de tokens en segundos, generando un coste económico real antes de que salte cualquier alerta de infraestructura.
3. **Pérdida del Contexto de Depuración:** Para diagnosticar por qué un modelo tomó una decisión errónea, es obligatorio inspeccionar **el prompt exacto** (con las variables y documentos recuperados inyectados) y la respuesta cruda emitida en ese instante.

---

## 2. Anatomía de una Traza Distribuida: Árboles de Spans (Waterfalls)

Siguiendo el estándar de **OpenTelemetry (OTel)**, la observabilidad moderna se organiza de forma estrictamente jerárquica:

```
[Trace Raíz]: user_session_query (Duración Total: 2.45 s | Coste Total: $0.0014)
 │
 ├── [Span 1]: input_guardrail_check (Duración: 25 ms)
 │    └── Atributos: { "guardrail.rule": "jailbreak_filter", "status": "passed" }
 │
 ├── [Span 2]: rag_vector_retrieval (Duración: 85 ms)
 │    └── Atributos: { "retrieval.k": 3, "similarity.top1": 0.89 }
 │
 ├── [Span 3]: llm_reasoning_step (Duración: 1.15 s)
 │    ├── Atributos: { "gen_ai.request.model": "qwen2.5-coder:1.5b", "tokens.input": 320, "tokens.output": 45 }
 │    │
 │    └── [Span 4]: tool_execution (Duración: 210 ms)
 │         └── Atributos: { "tool.name": "fetch_database_records", "params": { "limit": 5 } }
 │
 └── [Span 5]: llm_final_synthesis (Duración: 980 ms)
      └── Atributos: { "gen_ai.request.model": "qwen2.5-coder:1.5b", "tokens.input": 410, "tokens.output": 75 }
```

### Componentes de una Traza:
* **Trace ID:** Identificador global único (UUID de 128 bits) que acompaña a la petición a través de todos los microservicios y capas de backend.
* **Span:** Unidad elemental de trabajo con tiempo de inicio y fin. Cada span contiene:
  * `Span ID` y `Parent Span ID` (que definen la relación padre-hijo en el árbol).
  * `Attributes` (clave-valor con metadatos: modelo, tokens, nombres de función, argumentos).
  * `Events` (hitos puntuales en el tiempo, como el instante en que llegó el primer token en streaming).
  * `Status` (`OK` o `ERROR` con stacktrace).

---

## 3. Telemetría de Costes: Tokenomics y Precios Asimétricos

En sistemas basados en LLMs, el cálculo financiero es asimétrico debido a las diferencias de cómputo entre **Prefill** (tokens de entrada) y **Decode** (tokens de salida):

### Formulación Matemática del Coste:
Para una traza con $K$ llamadas a modelos de lenguaje:
$$\text{Coste Total} = \sum_{i=1}^{K} \left( \frac{\text{Tokens Input}_i}{1.000.000} \times P_{\text{in}}^{(i)} + \frac{\text{Tokens Output}_i}{1.000.000} \times P_{\text{out}}^{(i)} \right)$$

Donde:
* $P_{\text{in}}$: Precio por millón de tokens de entrada (Prompt).
* $P_{\text{out}}$: Precio por millón de tokens de salida (Completion) — típicamente entre **$3\times$ y $4\times$** más costoso.

```
Distribución Típica de Costes en un Agente RAG:
┌─────────────────────────────────────────────────────────────┐
│ 1. Contexto Recuperado (RAG Chunks):  70% de tokens de entrada│
│ 2. System Prompt y Esquemas de Tools: 20% de tokens de entrada│
│ 3. Pregunta del Usuario:              10% de tokens de entrada│
│ 4. Respuesta Generada:                100% de tokens de salida│
└─────────────────────────────────────────────────────────────┘
```

La telemetría permite auditar métricas financieras agregadas:
* **Coste por Usuario (`cost_per_user`):** Detectar usuarios que abusan de la cuota.
* **Coste por Tarea (`cost_per_workflow`):** Comparar si un flujo agéntico justifica su coste frente a un flujo determinista.

---

## 4. Latencias Desglosadas: Identificación de Cuellos de Botella

Medir únicamente la latencia total de una petición oculta dónde se produce la lentitud:

$$\text{Latencia Total} = T_{\text{RAG}} + T_{\text{Tools}} + T_{\text{TTFT}} + T_{\text{Decode}}$$

```
Cascada Temporal (Waterfall):
0 ms             500 ms           1000 ms          1500 ms          2000 ms
├────────────────┼────────────────┼────────────────┼────────────────┤
[ RAG (80ms) ]
                 [ Tool API (220ms) ]
                                    [ TTFT LLM (350ms) ]
                                                       [ Decode (800ms) ]
```

1. **Si $T_{\text{TTFT}}$ es elevado:** El prompt contiene demasiados tokens o el hardware de inferencia sufre saturación de cómputo en Prefill.
2. **Si $T_{\text{Decode}}$ es elevado:** El modelo está generando una salida excesivamente extensa o el servidor está limitado por ancho de banda de memoria (*Memory Bandwidth*).
3. **Si $T_{\text{Tools}}$ es elevado:** La API de terceros o la base de datos es lenta y no tiene relación con el modelo de IA.

---

## 5. Convenciones Semánticas de OpenTelemetry para GenAI

El estándar global de la Cloud Native Computing Foundation (CNCF) define convenciones semánticas oficiales para herramientas y modelos:

| Atributo OTel | Tipo | Descripción | Ejemplo |
| :--- | :--- | :--- | :--- |
| `gen_ai.system` | `string` | Motor o proveedor de IA. | `"ollama"`, `"vllm"`, `"openai"` |
| `gen_ai.request.model` | `string` | Nombre exacto del modelo. | `"qwen2.5-coder:1.5b"` |
| `gen_ai.request.temperature` | `float` | Hiperparámetro de temperatura. | `0.2` |
| `gen_ai.usage.input_tokens` | `int` | Conteo de tokens del prompt. | `340` |
| `gen_ai.usage.output_tokens` | `int` | Conteo de tokens generados. | `52` |
| `gen_ai.response.finish_reasons` | `array` | Razón de parada del modelo. | `["stop"]` |

---

## 6. Cuadro Resumen: Métricas Clave de Observabilidad en LLMOps

| Métrica | Dimensión | Unidad | Objetivo en Producción |
| :--- | :--- | :--- | :--- |
| **P95 Latency** | Rendimiento | Segundos | $< 3.0\text{ s}$ en flujos agénticos estándar. |
| **TTFT medio** | Capacidad de respuesta | Milisegundos | $< 500\text{ ms}$ para experiencia interactiva. |
| **Throughput (TPOT)** | Velocidad de lectura | Tokens / s | $> 25\text{ tokens/s}$ sostenido. |
| **Token Efficiency** | Optimización | Ratio | Ratio $\frac{\text{Output}}{\text{Input}}$ optimizado para evitar *prompt bloat*. |
| **Cost per 1k Requests** | Finanzas | Dólares ($) | Predecible y monitorizado con alertas de presupuesto. |

