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

* **Valores, Tensores y Dimensiones involucrados:**
  * **Texto de entrada ($s$):** Cadena de texto de un chunk o query.
  * **Tensor de IDs de Tokens ($T$):** Tensor discreto de dimensión $[B, L]$ (con $B$ tamaño de lote y $L$ longitud de secuencia tokenizada).
  * **Máscara de Atención ($\text{Mask}$):** Tensor binario de dimensión $[B, L]$ donde $1$ indica token válido y $0$ indica relleno (*padding*).
  * **Matriz de Estados Ocultos del Encoder ($\mathbf{H}$):** Salida densa de dimensión $[B, L, d]$ que contiene las representaciones contextualizadas de cada token.
  * **Vector Acumulado de Secuencia ($\mathbf{s}_{\text{sum}}$):** Tensor condensado de dimensión $[B, d]$.
  * **Vector de Longitudes Efectivas ($\mathbf{len}_{\text{eff}}$):** Tensor de escala de dimensión $[B, 1]$ con la suma de tokens reales por secuencia.
  * **Vector de Chunk / Query sin normalizar ($\mathbf{v}_{\text{raw}}$):** Tensor $[B, d]$.
  * **Vector Normalizado ($\hat{\mathbf{v}}$):** Vector unitario en $\mathbb{R}^d$ tal que $\|\hat{\mathbf{v}}\|_2 = 1$.

* **De dónde vienen y cómo funcionan:**
  * **Tokenización y Padding:** El texto se separa en tokens asignando IDs numéricos. Para procesar lotes uniformes, las secuencias más cortas se rellenan con un token de padding (`<pad>`), generando una máscara asociada.
  * **Encoder Bidireccional:** A diferencia de un LLM autoregresivo (*causal decoder*), un encoder de embeddings procesa la secuencia en ambas direcciones simultáneamente. Cada token interactúa con los anteriores y posteriores.
  * **Mean-Pooling con Máscara:** Los encoders modernos obtienen la mejor representación semántica de una frase promediando las activaciones de todos sus tokens reales. Ignorar la máscara contaminaría el vector con la señal espuria del token `<pad>`.
  * **Normalización $L_2$:** Proyecta el vector sobre la hiperesfera unitaria $\mathbb{S}^{d-1}$. Esta propiedad matemática es crucial: cuando dos vectores son unitarios, su **similitud coseno se reduce idénticamente a un producto escalar directo**:
    $$\text{sim}(\hat{\mathbf{u}}, \hat{\mathbf{v}}) = \hat{\mathbf{u}} \cdot \hat{\mathbf{v}}^T$$

* **Operaciones matemáticas paso a paso:**
  1. **Codificación de tokens:** 
     $$T, \text{Mask} = \text{Tokenizer}(s)$$
  2. **Extracción de estados contextuales:**
     $$\mathbf{H} = \text{Encoder}(T) \quad \in \mathbb{R}^{B \times L \times d}$$
  3. **Expansión de máscara y suma ponderada:**
     Expandir la máscara a $\text{Mask}_{\text{exp}} \in \mathbb{R}^{B \times L \times d}$ y multiplicar elemento a elemento:
     $$\mathbf{s}_{\text{sum}} = \sum_{j=1}^{L} \left( \mathbf{H}_{:, j, :} \odot \text{Mask}_{\text{exp}, :, j, :} \right) \quad \in \mathbb{R}^{B \times d}$$
  4. **Promedio efectivo (Mean-Pooling):**
     $$\mathbf{v}_{\text{raw}} = \frac{\mathbf{s}_{\text{sum}}}{\text{clamp}\left(\sum_{j=1}^{L} \text{Mask}_{:, j}, \min=\epsilon\right)}$$
  5. **Normalización Euclidiana ($L_2$ Norm):**
     $$\hat{\mathbf{v}} = \frac{\mathbf{v}_{\text{raw}}}{\|\mathbf{v}_{\text{raw}}\|_2 + \epsilon} = \frac{\mathbf{v}_{\text{raw}}}{\sqrt{\sum_{k=1}^d (\mathbf{v}_{\text{raw}})_k^2} + \epsilon}$$

* **Finalidad:**
  Proyectar chunks heterogéneos y queries a un espacio vectorial continuo compartido de dimensión fija $d$, preservando relaciones semánticas donde la distancia angular refleje equivalencia temática.

* **Conexión y Contraste con el Módulo 01 (`01_transformer_llm`):**
  * **Máscara Causal vs. Máscara de Padding:**
    * En el Módulo 01 usábamos una **máscara triangular causal** para impedir que un token viera los tokens futuros (generación autoregresiva).
    * En el Bloque 2 de RAG el encoder es **bidireccional** (todos los tokens se ven entre sí). La máscara aquí es **exclusivamente de padding** (`1.0` para palabras reales, `0.0` para relleno), necesaria para que las secuencias cortas de un lote no alteren el promedio al rellenarse con ceros.
  * **Predicción Autoregresiva vs. Mean-Pooling:**
    * En el LLM (Módulo 01) tomábamos el último vector $x_L$ y lo proyectábamos al vocabulario ($W_U$) para responder: *"¿qué palabra viene a continuación?"*.
    * En el modelo de embeddings de RAG no queremos predecir la siguiente palabra, sino condensar la información completa del chunk o query: calculamos el **Mean-Pooling** (vector promedio de todas las palabras) para responder: *"¿qué vector representa globalmente a esta frase?"*.
  * **Diagrama Comparativo de Flujos:**
    * **Módulo 01 (Generador LLM):**
      $$\text{Tokens} \longrightarrow \text{Decoder Causal} \longrightarrow x_L [d] \xrightarrow{\times W_U} \text{Logits} [|V|] \longrightarrow \text{Siguiente Token}$$
    * **Módulo 02 (Embeddings RAG):**
      $$\text{Texto} \longrightarrow \text{Encoder Bidireccional} \longrightarrow \mathbf{H} [L, d] \xrightarrow{\text{Mean-Pooling}} \mathbf{v}_{\text{raw}} [d] \xrightarrow{\text{Norm } L_2} \hat{\mathbf{v}} [d]$$
    Este vector unitario $\hat{\mathbf{v}}$ es el que se almacena en el Vector Store (Bloque 3) y se compara con la consulta (Bloque 4) para seleccionar los chunks que se inyectarán en el prompt del LLM.

---

### Bloque 3: Base de Datos Vectorial en Memoria (Vector Store)

Almacenamiento e indexación tensorial de vectores y metadatos asociados.

* **Valores, Tensores y Dimensiones involucrados:**
  * **Matriz de Corpus ($M_{docs}$):** Tensor 2D continuo de dimensión $[N, d]$ donde cada fila $i$ es el vector normalizado $\hat{\mathbf{v}}_i$ del chunk $i$.
  * **Diccionario de Metadatos ($\mathcal{M}$):** Lista de $N$ diccionarios. La posición $i$ almacena `{chunk_id, text, start_idx, end_idx, doc_id}`.
  * **Vector Query ($\mathbf{q}$):** Tensor denso $1 \times d$ o $B_q \times d$.

* **Métricas de Distancia y Similitud:**
  1. **Similitud Coseno (Cosine Similarity):**
     $$\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2}$$
     * **Truco de optimización tensorial:** Con vectores normalizados en norma $L_2$ ($\|\mathbf{u}\|_2 = 1, \|\mathbf{v}\|_2 = 1$), la similitud se simplifica a la multiplicación de matrices:
       $$\mathbf{s}_{\text{cos}} = \mathbf{q} \cdot M_{docs}^T \quad \in \mathbb{R}^{1 \times N}$$
  2. **Distancia Euclidiana ($L_2$ Distance):**
     $$d_{L_2}(\mathbf{u}, \mathbf{v}) = \sqrt{\sum_{k=1}^d (u_k - v_k)^2}$$
     * Relación matemática directa para vectores unitarios:
       $$d_{L_2}^2 = \|\mathbf{u} - \mathbf{v}\|_2^2 = \|\mathbf{u}\|_2^2 + \|\mathbf{v}\|_2^2 - 2(\mathbf{u} \cdot \mathbf{v}) = 2 - 2\,\text{sim}_{\text{cos}}(\mathbf{u}, \mathbf{v})$$
       Por tanto, maximizar similitud coseno es estrictamente equivalente a minimizar distancia euclidiana al cuadrado.

* **Operaciones de la Clase `InMemoryVectorStore`:**
  * `add(embeddings: torch.Tensor, metadatas: List[Dict])`: Concatena o inicializa $M_{docs}$ a lo largo de la dimensión $0$ y extiende la lista de metadatos.
  * `size()`: Retorna el número de documentos indexados $N$.

---

### Bloque 4: Recuperación Top-$K$ (Retrieval)

Dada una consulta de usuario $q$, localiza de forma vectorizada los $K$ fragmentos con mayor relevancia semántica.

* **Valores y Tensores involucrados:**
  * **Vector Query normalizado ($\hat{\mathbf{q}}$):** Tensor $[1, d]$ con $\|\hat{\mathbf{q}}\|_2 = 1$.
  * **Tensor de Puntuaciones ($\mathbf{s}$):** Vector $[1, N]$ con los scores de afinidad contra cada documento.
  * **Hiperparámetro $K$:** Entero positivo ($K \le N$) que determina la cantidad de chunks a recuperar.
  * **Valores e Índices Top-$K$:**
    * $\mathbf{v}_{\text{topk}} \in \mathbb{R}^K$: Puntuaciones ordenadas de mayor a menor.
    * $\mathbf{idx}_{\text{topk}} \in \mathbb{Z}^K$: Índices de fila correspondientes en $M_{docs}$ y $\mathcal{M}$.

* **Operaciones matriciales paso a paso:**
  1. **Inferencia de Query:** Obtener $\hat{\mathbf{q}} = \text{EmbeddingModel}(q)$.
  2. **Score simultáneo (Dot-product vectorizado):**
     $$\mathbf{s} = \hat{\mathbf{q}} \cdot M_{docs}^T \quad \implies \quad \mathbf{s} \in \mathbb{R}^{1 \times N}$$
  3. **Extracción Top-$K$ con `torch.topk`:**
     $$\text{scores}, \text{indices} = \text{torch.topk}(\mathbf{s}, k=K, largest=True, sorted=True)$$
  4. **Enriquecimiento con Metadatos:**
     Mapear cada índice $idx_j$ a su registro de metadatos original:
     $$\mathcal{R}_j = \{\text{score}: \text{scores}_j, \text{metadata}: \mathcal{M}[idx_j]\} \quad \forall j \in \{1, \dots, K\}$$

---

### Bloque 5: Generación Aumentada (Prompt Construction & Pipeline)

Estructuración estricta del contexto recuperado para su inyección en un modelo generativo y orquestación unificada de extremo a extremo.

* **Valores, Componentes y Entradas involucradas:**
  * **Resultados Recuperados ($\mathcal{R}_{1..K}$):** Chunks de mayor puntuación devueltos por el `TopKRetriever` junto con sus scores y metadatos.
  * **Consulta del Usuario ($q$):** Cadena de texto con la pregunta original.
  * **Plantilla de Sistema / Instrucciones de Guarda:** Directrices que fuerzan al modelo a basarse exclusivamente en la evidencia explícita recuperada.
  * **Prompt Aumentado Ensamblado ($P_{\text{rag}}$):** Cadena de texto final delimitada y estructurada.

* **Mecanismos de Mitigación de Alucinaciones:**
  1. **Delimitación Explícita:** Uso de marcadores (`--- CONTEXTO RECUPERADO ---`) para separar claramente los hechos del conocimiento general del modelo.
  2. **Trazabilidad y Scoring:** Cada fragmento incluye su identificador de chunk y puntuación de similitud, permitiendo al evaluador inspeccionar la calidad del soporte.
  3. **Cláusula de Salvaguarda Negativa:** Si la evidencia es insuficiente o el score máximo queda por debajo de un umbral $\tau$, se estipula no conjeturar.

* **Plantilla Canónica:**
  ```text
  Usa exclusivamente el siguiente contexto verificado para responder la pregunta.
  Si la respuesta no se encuentra en el contexto, indica explícitamente que no se dispone de información suficiente.

  --- CONTEXTO RECUPERADO ---
  [Chunk 1 (Score: 0.9311)]
  El primer paso del pipeline es el chunking...

  [Chunk 2 (Score: 0.9165)]
  Al aplicar solapamiento (overlap), evitamos cortar oraciones...
  ---------------------------

  Pregunta: ¿Cuál es el primer paso del pipeline?
  Respuesta:
  ```

* **Orquestador `RAGPipeline` (Flujo Integral E2E):**
  $$\text{Documento} \xrightarrow{\text{Chunking}} \text{Corpus Chunks} \xrightarrow{\text{Embeddings}} M_{docs} \xrightarrow{\text{Indexación}} \text{VectorStore}$$
  $$\text{Query } q \xrightarrow{\text{Embedding}} \hat{\mathbf{q}} \xrightarrow{\hat{\mathbf{q}} \cdot M_{docs}^T} \text{Top-}K \xrightarrow{\text{PromptBuilder}} P_{\text{rag}} \xrightarrow{\text{LLM / Generador}} \text{Respuesta Fundamentada}$$

---

## 🔬 Hoja de Ruta de Implementación

1. **`chunker.py`**: Separador de texto por caracteres/párrafos con solapamiento configurable.
2. **`embeddings.py`**: Modelo/capa generadora de embeddings densos y normalización tensorial.
3. **`vector_store.py`**: Base de datos vectorial en memoria sobre PyTorch con búsqueda Top-$K$ vectorizada.
4. **`rag_pipeline.py`**: Orquestador que une Chunking $\rightarrow$ Ingesta $\rightarrow$ Query $\rightarrow$ Retrieval $\rightarrow$ Prompt Aumentado.
5. **`main.py` / `demo.py`**: Ejemplo reproducible con texto real y pruebas de queries semánticas.
