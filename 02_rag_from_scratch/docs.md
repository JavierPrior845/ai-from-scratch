# 📚 Documentación Técnica: RAG (Retrieval-Augmented Generation) from Scratch

> **Objetivo:** Comprender e implementar el ciclo completo de RAG desde primeros principios utilizando únicamente **Python**, **NumPy** y **PyTorch**, eliminando dependencias de frameworks de alto nivel (*LangChain, LlamaIndex, ChromaDB, Pinecone*).

---

## 🎯 ¿Qué problema resuelve RAG?

Los modelos de lenguaje (LLMs) tienen limitaciones fundamentales:
1. **Conocimiento estático:** Su información se congeló tras el entrenamiento.
2. **Alucinaciones:** Tienden a inventar respuestas plausibles ante preguntas fácticas desconocidas.
3. **Falta de contexto privado:** No conocen bases de datos empresariales, documentación interna o notas personales.

**RAG** soluciona esto dividiendo el problema en dos fases:
* **Retrieval (Recuperación):** Dado un corpus de documentos y una pregunta/consulta (*query*), busca en una base de datos vectorial los fragmentos (*chunks*) más relevantes semánticamente.
* **Augmentation & Generation (Aumento y Generación):** Combina los fragmentos recuperados junto con la pregunta en un prompt contextualizado y se lo pasa al LLM generador para que formule una respuesta fundamentada.

```
Corpus de Texto
     │
     ▼ (1. Chunking)
[ Chunk 1, Chunk 2, ... Chunk N ]
     │
     ▼ (2. Embedding)
[ Vector 1, Vector 2, ... Vector N ] ──► [ 3. Almacenamiento Vectorial (Tensor N x D) ]
                                                            ▲
                                                            │ (Similitud Coseno)
Query ──► [ Embedding Query ] ──────────────────────────────┘
                 │
                 ▼ (Top-K)
      [ Chunks Más Relevantes ] + Query
                 │
                 ▼ (4. Prompt Aumentado)
        LLM (Generador) ──► Respuesta Fundamentada
```

---

## 🧱 Bloques de la Arquitectura RAG

### Bloque 1: Estrategias de Chunking (Segmentación de Texto)

Dividir un texto largo en unidades semánticas procesables.

* **Conceptos clave:**
  * **Chunk Size ($C$):** Longitud máxima de cada bloque (medida en caracteres o tokens).
  * **Overlap ($O$):** Solapamiento entre bloques consecutivos para no romper oraciones o ideas clave en los bordes.
  * **Chunking Semántico / por Párrafos:** Dividir respetando saltos de línea dobles (`\n\n`) antes de truncar por tamaño.

* **Fórmulas y lógicas:**
  * Paso de ventana deslizante: $\text{step} = C - O$.
  * Cada chunk $i$ cubre el rango $[\, i \cdot \text{step}, \, i \cdot \text{step} + C \,]$.

---

### Bloque 2: Embeddings Semánticos (Vectorización)

Convertir texto crudo a representaciones continuas densas donde la cercanía vectorial refleje cercanía de significado.

* **Entrada:** Cadena de texto de un chunk o query.
* **Salida:** Vector denso $\mathbf{v} \in \mathbb{R}^d$ (donde $d$ es la dimensión del embedding, ej. $d=64, 384$ o $768$).
* **Propiedad matemática:**
  Textos con significado similar deben proyectarse en direcciones vectoriales muy cercanas en el hiperespacio $\mathbb{R}^d$.

---

### Bloque 3: Base de Datos Vectorial en Memoria (Vector Store)

Almacenamiento e indexación de los vectores resultantes.

* **Estructura de Tensores:**
  * **Matriz de Corpus ($M_{docs}$):** Tensor de tamaño $[N, d]$, donde $N$ es el total de chunks y $d$ la dimensión del embedding.
  * **Metadatos:** Lista de diccionarios que asocia cada índice $i \in [0, N-1]$ con el texto original del chunk, offset de posición o identificador de documento.

* **Métricas de Distancia y Similitud:**
  1. **Similitud Coseno (Cosine Similarity):**
     $$\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2} = \frac{\sum_{i=1}^d u_i v_i}{\sqrt{\sum_{i=1}^d u_i^2} \sqrt{\sum_{i=1}^d v_i^2}}$$
     * Rango: $[-1, 1]$ (normalmente $[0, 1]$ para vectores no negativos).
     * Mide el ángulo entre vectores, insensible a la magnitud/longitud.
     * **Truco de optimización:** Si los vectores están normalizados en norma $L_2$ ($\|\mathbf{v}\|_2 = 1$), la similitud coseno se reduce a un simple **producto escalar**:
       $$\text{sim}(\mathbf{u}, \mathbf{v}) = \mathbf{u} \cdot \mathbf{v}^T$$
  2. **Distancia Euclidiana ($L_2$ Distance):**
     $$d_{L_2}(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_{i=1}^d (u_i - v_i)^2}$$

---

### Bloque 4: Recuperación Top-$K$ (Retrieval)

Dada una consulta de usuario $q$:

* **Operaciones matriciales:**
  1. Calcular el embedding de la query: $\mathbf{q} \in \mathbb{R}^{1 \times d}$.
  2. Normalizar $\mathbf{q}$ y $M_{docs}$ ($L_2$ norm).
  3. Multiplicación de matrices para obtener todos los scores simultáneamente:
     $$\mathbf{s} = \mathbf{q} \cdot M_{docs}^T \quad \implies \quad \mathbf{s} \in \mathbb{R}^{1 \times N}$$
  4. Extraer los $K$ valores más altos y sus índices:
     $$\text{Top-}K(\mathbf{s}) \rightarrow \{(idx_1, score_1), (idx_2, score_2), \dots, (idx_K, score_K)\}$$
  5. Mapear los índices a los textos de los chunks originales.

---

### Bloque 5: Generación Aumentada (Prompt Construction & Generation)

Estructuración del contexto inyectado al modelo generativo.

* **Plantilla Canónica:**
  ```text
  Usa exclusivamente el siguiente contexto verificado para responder la pregunta.
  Si la respuesta no se encuentra en el contexto, indica explícitamente que no se dispone de información.

  --- CONTEXTO RECUPERADO ---
  [Chunk 1 (Score: 0.89)]
  {texto_chunk_1}

  [Chunk 2 (Score: 0.82)]
  {texto_chunk_2}
  ---------------------------

  Pregunta: {query_usuario}
  Respuesta:
  ```

---

## 🔬 Hoja de Ruta de Implementación

1. **`chunker.py`**: Separador de texto por caracteres/párrafos con solapamiento configurable.
2. **`embeddings.py`**: Modelo/capa generadora de embeddings densos y normalización tensorial.
3. **`vector_store.py`**: Base de datos vectorial en memoria sobre PyTorch con búsqueda Top-$K$ vectorizada.
4. **`rag_pipeline.py`**: Orquestador que une Chunking $\rightarrow$ Ingesta $\rightarrow$ Query $\rightarrow$ Retrieval $\rightarrow$ Prompt Aumentado.
5. **`main.py` / `demo.py`**: Ejemplo reproducible con texto real y pruebas de queries semánticas.
