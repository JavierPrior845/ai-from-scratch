# 👁️ Submódulo 04: Distributed LLM Observability & Tracing (OpenTelemetry / Opik)

> **Ubicación:** `05_llmops_pipeline/04_observability/`  
> **Fuente Teórica:** `[[Observabilidad-Monitoreo-y-Tracing-LLMs]]`

---

## 🎯 Objetivo del Laboratorio

Instrumentar una aplicación de IA para capturar telemetría completa en tiempo real:
1. **Árbol de Trazas (*Traces*) y Tramos (*Spans*):** Desglosar cada paso de una llamada agéntica (clasificación de intención $\to$ recuperación RAG $\to$ llamada a tool $\to$ inferencia LLM $\to$ guardarraíl).
2. **Auditoría de Costes y Tokens:** Contabilizar tokens de entrada/salida y coste financiero por usuario.
3. **Depuración de Fallos en Vivo:** Capturar excepciones y fallos de herramientas externas con su stacktrace en el dashboard de observabilidad.

---

## 🏗️ Hoja de Ruta de Implementación

1. **Configuración de la Telemetría (Opik o OpenTelemetry):**
   * Inicializar el cliente de observabilidad en el backend de Python:
     ```python
     import opik
     opik.configure()
     ```
2. **Decoración de Funciones y Herramientas (@track):**
   * Decorar los distintos componentes del pipeline:
     ```python
     @opik.track(name="retrieve_documents")
     def retrieve(query: str):
         ...

     @opik.track(name="agent_reasoning")
     def run_agent(query: str):
         ...
     ```
3. **Verificación en el Dashboard:**
   * Ejecutar consultas de prueba y abrir el panel de control web local o cloud para inspeccionar la cascada de latencias (waterfall), los inputs/outputs crudos y las trazas de error.

---

## 🛠️ Entregable Mínimo
* Un script `agent_traced.py` que ejecute un flujo agéntico de 3 pasos y envíe la traza jerárquica a la interfaz de visualización mostrando los tiempos exactos de cada nodo.
