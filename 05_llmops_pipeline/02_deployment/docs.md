# 🚀 LLMOps Deployment: Arquitectura Desacoplada, Serving & Streaming (SSE)

> **Companion Document for:** `/home/usuario/Documentos/formacion/ai-from-scratch/05_llmops_pipeline/02_deployment`  
> **Topic:** Decoupled Backend-to-Backend Architecture, Continuous Batching & Server-Sent Events

---

## 1. La Arquitectura Desacoplada: Backend de Aplicación vs. Backend de Cómputo

En entornos empresariales de producción, el despliegue de Modelos de Lenguaje (LLMs) **nunca** expone el motor de inferencia directamente a la red pública o a los clientes finales. 

Se adopta una **arquitectura desacoplada en dos capas de backend**:

```
 [ Clientes: Frontend Web / Apps Móviles / Agentes Externos ]
                             │
                             │  1. HTTP POST con Payload JSON Tipado
                             ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │ 1. CAPA DE APLICACIÓN: API GATEWAY (FastAPI / LitServe / Envoy)        │
 │    - Red: Expuesta al exterior (HTTPS con TLS / Ingress Controller).   │
 │    - Autenticación y Autorización (API Keys, JWT, OAuth2).             │
 │    - Validación de Esquemas con Pydantic (Tipos, límites de longitud). │
 │    - Control de Cuotas y Rate-Limiting por usuario / IP.               │
 │    - Inyección de System Prompts protegidos y guardarraíles.           │
 │    - Conversión a Streaming en tiempo real vía Server-Sent Events (SSE)│
 └────────────────────────────────────────────────────────────────────────┘
                             │
                             │  2. Red Privada Interna (VPC / Localhost)
                             │     HTTP /v1/chat/completions
                             ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │ 2. CAPA DE CÓMPUTO: MOTOR DE INFERENCIA (vLLM / Ollama / TGI / Triton) │
 │    - Red: Estrictamente aislada (sin IP pública, solo accesible por GW)│
 │    - Cómputo matricial de bajo nivel (C++, CUDA, Triton, llama.cpp).   │
 │    - Continuous Batching (Planificación a nivel de iteración).         │
 │    - PagedAttention (Gestión de páginas de KV-Cache sin fragmentación).│
 │    - Exposición de endpoints estándar compatibles con OpenAI.          │
 └────────────────────────────────────────────────────────────────────────┘
                             │
                             ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │ 3. PESOS DEL MODELO: Almacenamiento Estático (.safetensors / .gguf)    │
 └────────────────────────────────────────────────────────────────────────┘
```

---

### 1.1 Analogía con la Arquitectura de Software Tradicional

Para un ingeniero de software, esta división encaja con la separación canónica entre la lógica de negocio y los motores de almacenamiento especializado:

| Software Tradicional Web | Arquitectura LLMOps | Rol en el Sistema |
| :--- | :--- | :--- |
| **Cliente Web / Frontend** (React, Vue, iOS) | **Interfaz de Chat / App Cliente** | Renderizado visual e interacción del usuario final. |
| **Backend de Aplicación** (FastAPI, Express, Spring) | **API Gateway / Wrapper** (FastAPI, LitServe) | Reglas de negocio, validación de DTOs/esquemas, seguridad, auditoría y orquestación. |
| **Motor de Base de Datos** (PostgreSQL, Redis) | **Motor de Inferencia** (vLLM, Ollama, TGI) | Proceso de bajo nivel ultraoptimizado en C/C++ que gestiona hardware físico (VRAM/disco/hilos). |
| **Archivos de Base de Datos** (`.db`, tablas) | **Pesos Cuantizados del Modelo** (`.gguf`, `.bin`) | Contenedores estáticos de información/conocimiento. |

> **Principio de Seguridad:**  
> Así como en desarrollo tradicional **jamás se expone el puerto `5432` de PostgreSQL directamente a Internet** (lo que permitiría inyecciones SQL masivas o saturación de conexiones), en LLMOps **nunca se expone el puerto del motor de inferencia (`8000` en vLLM o `11434` en Ollama)** a la red pública.

---

## 2. El Motor de Inferencia (Compute Backend)

El motor de inferencia es un demonio especializado enfocado exclusivamente en exprimir el rendimiento del silicio (GPU o CPU).

### 2.1 Continuous Batching (Planificación a Nivel de Iteración)
En el *Static Batching* clásico de deep learning, un lote (*batch*) procesa $B$ secuencias simultáneamente. Si una secuencia termina en 10 tokens y otra en 200 tokens, la primera se rellena con *padding* (ceros) y queda bloqueada en VRAM esperando a la más lenta.

El **Continuous Batching** (introducido por *Orca* en 2022) desacopla la sincronización por secuencia y planifica **por cada paso individual de generación (por cada token)**:

```
Paso t=1:  Genera 1 token para [Req A, Req B, Req C, Req D]
...
Paso t=12: Req A emite el token de parada <EOS>.
           --> Req A se finaliza y se devuelve inmediatamente al Gateway.
           --> Sus bloques de KV-Cache se liberan al instante.
           --> Req E (en cola) entra en ese preciso paso en fase Prefill.
Paso t=13: Genera 1 token para [Req E, Req B, Req C, Req D]
```

* **Beneficio:** Elimina el 100% del tiempo de espera y el padding innecesario. Multiplica el *throughput* de servicio por un factor de **$3\times$ a $5\times$** frente a servidores tradicionales.

### 2.2 PagedAttention y Formatos Estándar
* **PagedAttention:** Evita la fragmentación de la memoria dividiendo las matrices $K$ y $V$ en páginas no contiguas de tamaño fijo (ej. 16 tokens), permitiendo una tasa de aprovechamiento de VRAM superior al **96%**.
* **Contrato Universal OpenAI (`/v1/chat/completions`):** La industria ha estandarizado la interfaz REST de OpenAI. Tanto **vLLM** como **Ollama** o **llama.cpp** implementan este endpoint de forma nativa, permitiendo intercambiar el motor subyacente sin modificar una sola línea del código de aplicación.

---

## 3. La Capa de Aplicación: API Gateway & Validación de Esquemas

El Gateway actúa como punto de entrada único, responsable de aplicar las políticas corporativas y sanitizar las entradas antes de que toquen el cómputo costoso.

### 3.1 Validación Estricta con Pydantic
Los modelos de lenguaje son vulnerables a ataques de denegación de servicio (*DoS*) mediante prompts hiper-extensos o parámetros aberrantes (ej. `temperature=50.0` o `max_tokens=1000000`).

El Gateway modela el contrato con **Pydantic**:
```python
from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="Pregunta del usuario")
    user_id: str = Field(..., description="Identificador único del usuario para auditoría y cuotas")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Control de aleatoriedad acotado")
    max_tokens: int = Field(256, ge=1, le=2048, description="Límite duro de generación por petición")
```
* **Protección:** Si el payload incumple los límites, FastAPI responde en microsegundos con código HTTP `422 Unprocessable Entity` **sin consumir un solo ciclo de GPU/CPU del motor**.

### 3.2 Inyección Encapsulada del System Prompt
El cliente solo envía el contenido de su consulta (`query`). La capa de aplicación inyecta de forma inmutable el contexto de seguridad y las reglas del sistema:
```python
messages = [
    {
        "role": "system", 
        "content": (
            "Eres un asistente corporativo de soporte técnico. "
            "Responde de forma concisa, profesional y ciñéndote estrictamente al manual."
        )
    },
    {"role": "user", "content": request.query}
]
```

---

## 4. Protocolos de Streaming: ¿Por qué Server-Sent Events (SSE)?

Cuando un usuario interactúa con un LLM, esperar a que se generen 300 tokens (5 a 10 segundos) genera una pésima experiencia de usuario (*UX*). El texto debe visualizarse palabra a palabra.

### 4.1 Comparativa Técnica de Protocolos

| Mecanismo | Dirección | Sobrecarga de Red | Complejidad de Infraestructura | Idoneidad para LLMs |
| :--- | :--- | :--- | :--- | :--- |
| **HTTP REST (Batch)** | Unidireccional | Baja | Mínima | ❌ Pésima UX (latencia completa de espera). |
| **WebSockets** | Bidireccional | Media | Alta (dificultad con proxies, balanceadores y reconexiones) | ❌ Innecesariamente complejo para texto que solo fluye en un sentido. |
| **Server-Sent Events (SSE)** | Unidireccional (Server $\to$ Client) | Mínima | Baja (HTTP/1.1 o HTTP/2 estándar) | ✅ **Estándar Universal de la Industria**. |

### 4.2 Anatomía del Protocolo SSE
SSE opera sobre una conexión HTTP estándar persistente utilizando el encabezado:
```http
Content-Type: text/event-stream
Cache-Control: no-cache
Connection: keep-alive
```

Cada fragmento de texto (*chunk*) se emite en un formato de texto plano estructurado:
```text
data: {"token": "Hola", "done": false}

data: {"token": " mundo", "done": false}

data: {"token": "!", "done": false}

data: [DONE]
```

* **Compatibilidad Nativa:** Cualquier navegador web moderno consume este flujo de forma directa mediante la API nativa `EventSource` o mediante `fetch()` consumiendo el `ReadableStream`.
* **Traspaso de Proxies:** Atraviesa balanceadores de carga (Nginx, Traefik, AWS ALB) sin requerir configuraciones de socket dedicadas.

---

## 5. Resumen del Flujo de Petición en Producción

```mermaid
sequenceDiagram
    autonumber
    actor Cliente as Cliente (App / Web)
    participant Gateway as API Gateway (FastAPI)
    participant Engine as Motor Inferencia (Ollama / vLLM)

    Cliente->>Gateway: POST /api/chat/stream {query, user_id}
    Note over Gateway: Valida esquema Pydantic (422 si falla)
    Note over Gateway: Inyecta System Prompt corporativo
    Gateway->>Engine: POST /v1/chat/completions (stream=True)
    Note over Engine: Continuous Batching procesa token a token
    loop Por cada token generado
        Engine-->>Gateway: Chunk NDJSON con token delta
        Gateway-->>Cliente: SSE data: {"token": "..."}\n\n
    end
    Engine-->>Gateway: Chunk final (done=True)
    Gateway-->>Cliente: SSE data: [DONE]\n\n
    Note over Cliente: Renderizado continuo en pantalla
```

