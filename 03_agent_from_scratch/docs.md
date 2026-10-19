# 📚 Documentación Técnica: Agent Loop & ReAct from Scratch

> **Objetivo:** Comprender e implementar la arquitectura nuclear de un **Agente Autónomo** y el patrón **ReAct (Reason + Act)** desde primeros principios utilizando únicamente **Python estándar** y el cliente nativo de inferencia, eliminando cualquier dependencia de frameworks como *LangChain, CrewAI, AutoGen o LlamaIndex*.

---

## 🎯 ¿Qué es un Agente de IA en Código?

Un agente no es un nuevo tipo de red neuronal ni una librería compleja. Arquitectónicamente, un agente es un **arnés de software determinista (*software harness*)** que envuelve a un modelo de lenguaje en un **bucle iterativo de retroalimentación**.

```
                         ┌─────────────────────────────┐
                         │      CONSULTA / META        │
                         └──────────────┬──────────────┘
                                        │
                                        ▼
                   ┌─────────────────────────────────────────┐
                   │    HISTORIAL DE MENSAJES (MESSAGES)     │◄─────────────────┐
                   └────────────────────┬────────────────────┘                  │
                                        │                                       │
                                        ▼                                       │ (4. Observación)
                   ┌─────────────────────────────────────────┐                  │
                   │      LLM: INFERENCIA & DECISIÓN         │                  │
                   └────────────────────┬────────────────────┘                  │
                                        │                                       │
                  ¿finish_reason == "tool_calls"?                               │
                         │                      │                               │
                       [SÍ]                    [NO]                             │
                         │                      │                               │
                         ▼                      ▼                               │
              (1. Tool Call Parsing)      (Respuesta Final)                     │
                         │                      │                               │
                         ▼                      ▼                               │
              (2. Validación Guardrail)       SALIDA                            │
                         │                                                      │
                         ▼                                                      │
              (3. Ejecución de Función) ────────────────────────────────────────┘
```

---

## 🧱 Componentes Clave Implementados

### 1. El Bucle ReAct (*Reason + Act Loop*)
El bucle evalúa en cada iteración la respuesta del LLM:
* Si el LLM emite `tool_calls`:
  1. Extrae el nombre de la función y parsea los argumentos JSON.
  2. Pasa por un filtro de guardarraíl determinista.
  3. Ejecuta la función Python nativa del registro `TOOL_REGISTRY`.
  4. Inyecta el resultado como un mensaje con `role: "tool"` y el `tool_call_id` correspondiente en el historial.
  5. Continúa el bucle para que el modelo razone sobre la nueva observación (*next thought*).
* Si el LLM emite `finish_reason == "stop"` (sin llamadas a herramientas):
  - La tarea se considera completada y se retorna la respuesta final al usuario.

---

### 2. Introspección y Decorador `@tool` Automático
En lugar de escribir esquemas JSON extensos a mano para cada función (propenso a errores humanos), se implementa un decorador `@tool` que utiliza introspección nativa de Python (`inspect.signature` y `get_type_hints`) para generar el JSON Schema OpenAPI automáticamente:

```python
@tool
def calcular_hipoteca(capital: float, interes_anual: float, anos: int) -> str:
    """Calcula la cuota mensual de una hipoteca fija.
    
    Args:
        capital: Monto total del préstamo en euros.
        interes_anual: Tipo de interés nominal anual (ej. 3.5 para 3.5%).
        anos: Plazo de amortización en años.
    """
    # Lógica de cálculo...
```

---

### 3. Memoria Deslizante (*Sliding Window Context Buffer*)
Para evitar la degradación de contexto (*Context Degradation*) o errores por exceso de tokens en tareas multi-paso largas, el agente mantiene un gestor de historial que conserva intacto el `System Prompt` y aplica una ventana deslizante sobre los últimos $K$ turnos de diálogo.

---

### 4. Guardarraíl de Ejecución y *Human-In-The-Loop* (HITL)
Se implementa una política de seguridad determinista que intercepta llamadas a herramientas clasificadas como "críticas" (ej. transferencias monetarias, eliminación de datos), requiriendo una confirmación explícita antes de ejecutar el código local.
