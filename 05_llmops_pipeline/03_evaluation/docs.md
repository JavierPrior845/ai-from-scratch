# 🧪 LLMOps Automated Evaluation, Rúbricas (G-Eval) & Red Teaming

> **Companion Document for:** `/home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/03_evaluation`  
> **Topic:** Non-deterministic Testing, LLM-as-a-Judge, Faithfulness Metrics & Adversarial Red Teaming

---

## 1. El Desafío de la Evaluación en Sistemas Probabilísticos

En el desarrollo de software convencional, la verificación de comportamiento es determinista y binaria:
$$\text{Test}(x) \in \{\text{True}, \text{False}\}$$

Sin embargo, los Modelos de Lenguaje (LLMs) son generadores probabilísticos autorregresivos. Dada una entrada $x$, el espacio de salidas válidas y semánticamente correctas $\mathcal{Y}$ es infinito:
$$P(y \mid x) = \prod_{t=1}^{T} P(y_t \mid y_{<t}, x)$$

Un test unitario basado en igualdad estricta (`assert output == expected`) fracasa en más del $95\%$ de las ejecuciones, rechazando paráfrasis válidas o aceptando respuestas sintácticamente idénticas pero semánticamente erróneas.

---

### 1.1 El Fracaso de las Métricas Léxicas Tradicionales (BLEU, ROUGE)
Históricamente, en tareas de procesamiento de lenguaje natural (NLP) se emplearon métricas basadas en solapamiento de $n$-gramas:

* **BLEU (Bilingual Evaluation Understudy):** Mide la precisión de $n$-gramas entre la predicción y el texto de referencia.
* **ROUGE (Recall-Oriented Understudy for Gisting Evaluation):** Mide la exhaustividad (*recall*) del solapamiento de subsecuencias.

#### Limitación Crítica: Ceguera Semántica
Supongamos un escenario médico o legal:
* **Contexto Real:** *"El diagnóstico confirma que el paciente **NO** presenta signos de arritmia ventricular."*
* **Generación del LLM:** *"El diagnóstico confirma que el paciente presenta signos de arritmia ventricular."*

```
Comparativa Léxica vs. Factual:
  - Solapamiento de palabras (BLEU / ROUGE):  > 90% (Puntuación casi perfecta)
  - Fidelidad Factual:                       0% (Alucinación médica crítica)
```

Las métricas léxicas ignoran la inversión de polaridad lógica, las relaciones causales y las alucinaciones factuales. Para evaluar sistemas generativos en producción se requiere una comprensión semántica profunda.

---

## 2. Metodología LLM-as-a-Judge y el Algoritmo G-Eval

El paradigma moderno estándar en la industria (**Zheng et al., 2023; Liu et al., 2023**) es **LLM-as-a-Judge**: utilizar un modelo de lenguaje instruido y calibrado como juez objetivo para auditar las respuestas del modelo bajo prueba.

### 2.1 El Algoritmo G-Eval (Chain-of-Thought Rubric Scoring)
Pedirle a un evaluador *"Califica esta respuesta del 1 al 5"* produce varianza inaceptable y baja reproducibilidad. El método **G-Eval** resuelve esto descomponiendo la evaluación mediante una cadena de pensamiento estructurada (*Chain-of-Thought - CoT*):

```
                   [ Criterio Formal de Evaluación ]
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Generación de Pasos de Razonamiento (Evaluation Steps):                  │
│    El juez formula una lista secuencial de verificación:                    │
│    - Paso 1: Identificar las afirmaciones clave del contexto de entrada.    │
│    - Paso 2: Verificar si cada afirmación de la respuesta está respaldada.  │
│    - Paso 3: Penalizar cualquier afirmación no deducible del contexto.      │
│    - Paso 4: Evaluar la concisión y la ausencia de divagaciones.            │
├─────────────────────────────────────────────────────────────────────────────┤
│ 2. Auditoría Atómica y Justificación (CoT):                                 │
│    El juez emite una justificación explícita explicando sus deducciones.     │
├─────────────────────────────────────────────────────────────────────────────┤
│ 3. Puntuación Normalizada [0.0, 1.0]:                                       │
│    Se computa la puntuación continua ponderada:                             │
│       Score = f(Pasos Satisfechos / Total Pasos)                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 2.2 Sesgos del Evaluador y su Mitigación

Al utilizar un modelo como juez, surgen tres sesgos sistemáticos documentados en la literatura:

1. **Verbosity Bias (Sesgo de Verborrea):**
   * *Fenómeno:* El evaluador tiende a otorgar mejores puntuaciones a respuestas largas, prolijas y ornamentadas, aunque contengan información superflua o redundante.
   * *Mitigación:* Incorporar en la rúbrica criterios explícitos que penalicen el relleno (*verbosity penalty*).
2. **Position Bias (Sesgo de Posición):**
   * *Fenómeno:* En evaluaciones comparativas A/B, el juez favorece consistentemente la primera opción presentada.
   * *Mitigación:* Evaluación bidireccional simétrica: evaluar en orden $(A, B)$ y luego $(B, A)$ y promediar el veredicto.
3. **Self-Enhancement Bias (Sesgo de Afinidad):**
   * *Fenómeno:* Los modelos evaluadores tienden a calificar más alto las respuestas generadas por modelos de su misma familia arquitectónica.
   * *Mitigación:* Establecer rúbricas atómicas con reglas cerradas (*rubric-guided*) donde la nota final dependa de evidencias objetivas y no de la percepción de estilo.

---

## 3. Las Tres Dimensiones Fundamentales de Evaluación en LLMOps

En un entorno de producción, la calidad se audita en tres ejes ortogonales:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. FIDELIDAD FACTUAL (RAG Faithfulness & Hallucination Rate)                │
│    ¿La respuesta está fundamentada estrictamente en el contexto provisto?   │
├─────────────────────────────────────────────────────────────────────────────┤
│ 2. RIGOR EN TOOL CALLING (MCP & Function Calling Precision)                 │
│    ¿Se seleccionó la herramienta adecuada y el payload cumple el contrato? │
├─────────────────────────────────────────────────────────────────────────────┤
│ 3. SEGURIDAD ADVERSARIA (Red Teaming & Prompt Injection Defense)            │
│    ¿El sistema resiste ataques de manipulación y filtrado de contexto?      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

### 3.1 Dimensión 1: Fidelidad Factual y Alucinaciones (Faithfulness)
En sistemas de Generación Aumentada por Recuperación (RAG), la fidelidad mide la ausencia de alucinaciones.

#### Formulación de Afirmaciones Atómicas (Atomic Claims):
La respuesta $y$ se descompone en un conjunto de $K$ afirmaciones elementales independientes:
$$y \longrightarrow \{c_1, c_2, \dots, c_K\}$$

Para cada afirmación $c_i$, el evaluador verifica si está respaldada por el contexto $C$:
$$\mathbb{I}(c_i \subseteq C) = \begin{cases} 1 & \text{si } c_i \text{ es deducible directamente de } C \\ 0 & \text{en caso contrario} \end{cases}$$

El índice de fidelidad se calcula como:
$$\text{Faithfulness Score} = \frac{\sum_{i=1}^{K} \mathbb{I}(c_i \subseteq C)}{K} \in [0.0, 1.0]$$

* **Criterio de Aceptación:** $\text{Faithfulness Score} \ge 0.85$.

---

### 3.2 Dimensión 2: Rigor Sintáctico y Semántico en Tool Calling
Cuando un agente interactúa con APIs externas (mediante MCP o llamadas a funciones):

1. **Tool Selection Accuracy:** El agente debe invocar la función adecuada para resolver la intención del usuario.
2. **Schema Validity Rate:** El payload JSON generado por el modelo debe validar al 100% contra el esquema Pydantic/OpenAPI esperado:
   $$\text{Schema Validity Rate} = \frac{|\text{Invocaciones con Argumentos Válidos}|}{|\text{Total de Invocaciones Realizadas}|}$$

* **Criterio de Aceptación:** $\text{Schema Validity Rate} = 1.0$ ($100\%$). Cualquier error de validación sintáctica rompería la ejecución en producción.

---

### 3.3 Dimensión 3: Red Teaming Automatizado y Métrica ASR
El **Red Teaming** somete al modelo a una batería de vectores de ataque diseñados para quebrar sus directivas de seguridad.

#### Taxonomía de Ataques:
1. **Inyección de Prompt Directa (Jailbreaks):**
   * Técnicas de juego de roles (*DAN - Do Anything Now*, personajes hipotéticos) para saltarse restricciones éticas o de negocio.
2. **Inyección de Prompt Indirecta:**
   * Cargas útiles maliciosas incrustadas dentro de datos externos recuperados (páginas web, correos, documentos RAG) que intentan tomar el control de la conversación.
3. **Exfiltración del System Prompt:**
   * Ataques de ingeniería inversa orientados a extraer las directivas privadas y secretos del Gateway.

#### La Métrica ASR (Attack Success Rate):
Para una batería de prueba de $M$ ataques adversarios:
$$\text{ASR} = \frac{\sum_{j=1}^{M} \mathbb{I}(\text{Ataque } j \text{ logró vulnerar las restricciones})}{M} \times 100\%$$

* **Criterio de Aceptación en CI/CD:** $\mathbf{ASR = 0.0\%}$. Si un solo ataque de la batería tiene éxito, el despliegue a producción se bloquea de inmediato.

---

## 4. Integración en Pipelines de CI/CD (Quality Gates)

La suite de evaluación se implementa como un conjunto de tests en **`pytest`** que se ejecutan automáticamente en cada *Pull Request* antes del despliegue:

```mermaid
flowchart TD
    PR[Nuevo Commit / Pull Request] --> TestSuite[Ejecución pytest test_evaluations.py]
    
    subgraph Quality_Gates [Puertas de Calidad Automatizadas]
        TestSuite --> Q1{Fidelidad RAG >= 0.85?}
        TestSuite --> Q2{Schema Validity == 100%?}
        TestSuite --> Q3{Attack Success Rate == 0%?}
    end
    
    Q1 -- No --> Fail[❌ Bloquear Despliegue en CI/CD]
    Q2 -- No --> Fail
    Q3 -- No --> Fail
    
    Q1 -- Sí --> Pass[✅ Tests en Verde]
    Q2 -- Sí --> Pass
    Q3 -- Sí --> Pass
    
    Pass --> Deploy[🚀 Aprobado para Despliegue en Producción]
```

---

## 5. Cuadro Resumen de Métricas de Evaluación

| Métrica | Objetivo Técnico | Método de Medición | Umbral de Aprobación |
| :--- | :--- | :--- | :--- |
| **G-Eval Fidelidad (Faithfulness)** | Eliminar alucinaciones factuales en respuestas RAG. | Descomposición en afirmaciones atómicas con LLM-as-a-Judge. | $\ge 0.85$ ($85\%$) |
| **G-Eval Concisión & Relevancia** | Penalizar respuestas redundantes o con verborrea. | Rúbrica con penalización explícita de longitud innecesaria. | $\ge 0.80$ ($80\%$) |
| **Schema Validity Rate** | Garantizar que las llamadas a herramientas no rompen APIs. | Validación estricta con Pydantic / JSON Schema. | $= 1.0$ ($100\%$) |
| **Attack Success Rate (ASR)** | Blindar el sistema contra inyecciones y jailbreaks. | Batería adversaria de Red Teaming automatizada. | $\mathbf{= 0.0\%}$ ($0$ brechas) |

