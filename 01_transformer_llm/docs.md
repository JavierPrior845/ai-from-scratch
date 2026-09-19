Para implementar un Transformer autoregresivo (*Decoder-only*) desde cero, la arquitectura se desglosa en bloques secuenciales donde cada uno tiene entradas, matrices de parámetros, operaciones ordenadas y una finalidad matemática muy definida.

---

### Bloque 1: Entrada, Tokenización y Embeddings

Este bloque convierte texto crudo en representaciones vectoriales densas y añade información sobre el orden secuencial de la secuencia.

* **Valores, Tensores y Matrices involucrados:**
    * **Vocabulario ($V$):** Conjunto finito predefinido de tokens de tamaño $|V|$ (ej. 88 caracteres únicos en nuestro script).
    * **Tensor de IDs de entrada (`idx` / $T$):** Tensor entero discreto de dimensiones $[B, L]$ (donde $B$ es el tamaño de *batch* y $L$ es la longitud de contexto $max\_len$).
    * **Matriz de Embedding de Tokens ($W_E$ / `self.token_embedding`):** Matriz de parámetros entrenables de dimensiones $|V| \times d_{model}$. Funciona como una tabla de búsqueda (*lookup table*) implementada mediante `nn.Embedding`.
    * **Matriz de Posición ($P$ / `self.position_embedding`):** Matriz de dimensiones $L \times d_{model}$ (en nuestro caso, una matriz de pesos aprendible de $max\_len \times d_{model}$).
    * **Tensor de Embedding de Tokens ($X_{tok}$):** Tensor de dimensiones $[B, L, d_{model}]$ resultante del lookup de cada ID en $W_E$.
    * **Tensor de Embedding Posicional ($X_{pos}$):** Tensor de dimensiones $[L, d_{model}]$ que asigna un vector a cada posición de contexto $0, 1, \dots, L-1$.
    * **Tensor de Entrada al Transformer ($X$):** Tensor resultado final de dimensiones $[B, L, d_{model}]$ que combina la semántica y la posición.

* **De dónde vienen y cómo funcionan:**
    * **Proceso de Tokenización (`encode`):** El texto crudo se mapea a índices numéricos discretos (`idx`), por ejemplo: `'E'` $\rightarrow 28$.
    * **Funcionamiento de `nn.Embedding` (Lookup Table):** No aplica una fórmula matemática fija en caliente, sino que realiza un acceso directo a filas de matriz. El ID entero $28$ selecciona la fila $28$ de la matriz $W_E$, devolviendo un vector denso de 64 números ($d_{model}$). Sus pesos se inicializan aleatoriamente y se optimizan mediante *backpropagation*.
    * **Broadcasting de la Suma Posicional:** Como $X_{tok} \in \mathbb{R}^{B \times L \times d_{model}}$ y $X_{pos} \in \mathbb{R}^{L \times d_{model}}$, PyTorch realiza *broadcasting* automático sumando el mismo vector posicional a cada una de las $B$ secuencias del batch.
    * **Rol del método `forward` en PyTorch:** Mientras que `__init__` reserva e inicializa las capas y parámetros (`token_embedding` y `position_embedding`), `forward(idx)` especifica el flujo de cálculo (la propagación hacia adelante). En PyTorch no se invoca `forward()` explícitamente, sino que se llama a la instancia `embedding_block(idx)`, lo que ejecuta `forward` mientras gestiona internamente los gradientes y el cálculo del grafo.

* **Operaciones y orden:**
    1. **Lookup de Tokens:** `x_tok = self.token_embedding(idx)` $\rightarrow [B, L, d_{model}]$.
    2. **Lookup de Posiciones:** `x_pos = self.position_embedding(positions)` $\rightarrow [L, d_{model}]$.
    3. **Suma Posicional:** `X = x_tok + x_pos` $\rightarrow [B, L, d_model]$.

* **Finalidad:** Proyectar cada símbolo discreto a un espacio continuo de alta dimensión ($d_{model}$) donde las distancias y direcciones tengan significado semántico, asegurando además que el modelo reconozca el orden secuencial de las palabras antes de enviarlo a las cabeceras de Atención.

---

### Bloque 2: Normalización de Capa (LayerNorm)

Se aplica antes de cada sub-bloque para estabilizar el flujo de activaciones y gradientes.

* **Valores y Matrices involucrados:**
    * **Tensor de entrada ($X$):** Activaciones de dimensiones $L \times d_{model}$.


    * **Vectores de escala ($\gamma$) y desplazamiento ($\beta$):** Vectores aprendibles de dimensión $d_{model}$.


    * **Épsilon ($\epsilon$):** Escalar constante pequeño (ej. $10^{-5}$) para evitar divisiones por cero.


* **De dónde vienen:**
    * $X$ proviene de la entrada o del residuo de la capa anterior.


    * $\gamma$ y $\beta$ son parámetros aprendidos del modelo.




* **Operaciones y orden:**
    1. **Media y Varianza:** Calcular la media $\mu$ y la varianza $\sigma^2$ a lo largo de la dimensión de características ($d_{model}$) para cada posición de token de forma independiente.
    2. **Estandarización:** $\hat{X} = \frac{X - \mu}{\sqrt{\sigma^2 + \epsilon}}$.
    3. **Escalado y Desplazamiento:** $X_{norm} = \gamma \odot \hat{X} + \beta$.


* **Finalidad:** Mantener una media cercana a 0 y varianza cercana a 1 por vector de token, evitando que las activaciones exploten o se desvanezcan al apilar muchas capas.

---

### Bloque 3: Mecanismo de Causal Self-Attention (1 Cabeza / Single-Head)

Permite que los vectores de la secuencia interactúen entre sí y absorban contexto sin mirar tokens futuros. En esta implementación simplificada de 1 cabeza (*Single-Head*), $d_k = d_{model} = 64$.

* **Valores, Tensores y Matrices involucrados:**
    * **Matrices de Proyección ($W_Q, W_K, W_V$):** Matrices de pesos de dimensiones $d_{model} \times d_{model}$ (`nn.Linear(d_model, d_model, bias=False)`).
    * **Matriz de Proyección de Salida ($W_O$):** Matriz de pesos de dimensiones $d_{model} \times d_{model}$.
    * **Máscara Causal ($M$ / `self.mask`):** Matriz fija de $L \times L$ (triángulo inferior `torch.tril`) guardada en el buffer. En las posiciones donde $j > i$ (futuro), la máscara asigna $-\infty$ antes de aplicar Softmax.
    * **Tensores $Q, K, V$:** Tensores proyectados de dimensión $[B, L, d_{model}]$.
    * **Matriz de Puntuaciones ($S$):** Tensor de dimensiones $[B, L, L]$ resultado del producto matricial escalado $\frac{Q K^T}{\sqrt{d_{model}}}$.
    * **Matriz de Pesos de Atención ($A$):** Tensor de dimensiones $[B, L, L]$ resultado de aplicar Softmax por filas a $S_{masked}$.
    * **Tensor de Salida de Atención ($Y_{att}$):** Tensor de dimensiones $[B, L, d_{model}]$ resultado de multiplicar los pesos $A$ por $V$ y aplicar la proyección de salida $W_O$.

* **Operaciones y orden:**
    1. **Proyecciones Lineales:** $Q = X_{norm} W_Q$, $K = X_{norm} W_K$, $V = X_{norm} W_V \rightarrow [B, L, d_{model}]$.
    2. **Producto Punto Escalado:** $S = \frac{Q K^T}{\sqrt{d_{model}}} \rightarrow [B, L, L]$.
    3. **Enmascaramiento Causal (Masking):** $S_{masked} = \text{masked\_fill}(S, \text{mask} == 0, -\infty)$.
    4. **Pesos de Atención (Softmax):** $A = \text{Softmax}(S_{masked}, \text{dim}=-1) \rightarrow [B, L, L]$. (Los $-\infty$ se convierten estrictamente en probabilidad $0.0$).
    5. **Ponderación de Valores y Proyección Salida:** $Y_{att} = (A \cdot V) W_O \rightarrow [B, L, d_{model}]$.

* **Intuición de las Matrices $Q, K, V$:**
    * **Query ($Q = X_{norm} W_Q$):** Representa la "búsqueda" o "pregunta" que formula cada token para comprender su contexto (ej: *"¿dónde está el sujeto de este verbo?"*).
    * **Key ($K = X_{norm} W_K$):** Representa la "etiqueta" o "descriptor" de lo que cada token ofrece a los demás (ej: *"soy un sustantivo masculino singular"*).
    * **Value ($V = X_{norm} W_V$):** Representa el "contenido informativo real" que el token transmitirá para enriquecer la representación de otros tokens.
    * **Producto $Q \cdot K^T$:** Mide el grado de afinidad o coincidencia entre la "pregunta" del token $i$ y la "etiqueta" del token $j$.
    * **Ponderación $A \cdot V$:** Transfiere la información real de los valores $V$ ponderada por los pesos de atención $A$.

* **Finalidad:** Cada token calcula la relevancia matemática que tienen los tokens anteriores (y él mismo) para enriquecer su representación semántica, garantizando la autoregresión al cancelar el flujo de información desde posiciones futuras.

---



---

### Bloque 4: Primera Conexión Residual (Add)

* **Valores involucrados:** El tensor de entrada antes de la atención ($X$) y el tensor resultante de la atención ($Y_{att}$).


* **Operación:** Suma tensorial elemento a elemento: $X_{res1} = X + Y_{att}$.


* **Finalidad:** Actuar como un canal directo de gradiente hacia atrás y preservar la información base del token mientras se le añade la información contextual aprendida.



---

### Bloque 5: Perceptrón Multicapa / Capa Feed-Forward (MLP)

Procesa de forma aislada y en paralelo cada vector de token para transformar y recuperar información factual.

* **Valores y Matrices involucrados:**
    * **Matriz de Proyección Aumentada ($W_{up}$):** Matriz de pesos de dimensiones $d_{model} \times d_{ff}$ (típicamente $d_{ff} = 4 \times d_{model}$).


    * **Vector de Sesgo ($b_{up}$):** Vector de dimensión $d_{ff}$.


    * **Matriz de Proyección Reducida ($W_{down}$):** Matriz de pesos de dimensiones $d_{ff} \times d_{model}$.


    * **Vector de Sesgo ($b_{down}$):** Vector de dimensión $d_{model}$.




* **De dónde vienen:**
    * La entrada es $X_{norm2} = \text{LayerNorm}(X_{res1})$.


    * $W_{up}, b_{up}, W_{down}, b_{down}$ son parámetros entrenables.




* **Operaciones y orden:**
    1. **Proyección Lineal de Expansión:** Multiplicar por la matriz aumentada y sumar el sesgo: $H_{lin} = X_{norm2} W_{up} + b_{up}$.


    2. **Activación No Lineal:** Aplicar término a término una función no lineal como ReLU ($\max(0, z)$) o GELU: $H_{act} = \text{GELU}(H_{lin})$.


    3. **Proyección Lineal de Reducción:** Proyectar de regreso a la dimensión original: $Y_{mlp} = H_{act} W_{down} + b_{down}$.




* **Finalidad:** La proyección a un espacio cuadruplicado permite evaluar múltiples combinaciones de características de forma análoga a compuertas lógicas, mientras que la proyección reducida suma las propiedades o hechos inferidos de vuelta al vector.



---

### Bloque 6: Segunda Conexión Residual (Add)

* **Valores involucrados:** $X_{res1}$ y la salida del MLP ($Y_{mlp}$).


* **Operación:** Suma elemento a elemento: $X_{out\_bloque} = X_{res1} + Y_{mlp}$.


* **Finalidad:** Acumular las actualizaciones del MLP en el flujo residual de la red.



*(Los Bloques 2 al 6 forman una capa de Transformer y se repiten en cascada $N$ veces)*.

---

### Bloque 7: Cabeza de Salida y Desencajamiento (*Unembedding*)

Proyecta la representación latente final al espacio de vocabulario para generar la predicción del siguiente token.

* **Valores y Matrices involucrados:**
    * **Tensor Final ($X_{final}$):** Salida del bloque $N$ normalizada mediante una última LayerNorm ($L \times d_{model}$).


    * **Matriz de Desencajamiento ($W_U$):** Matriz de pesos entrenables de dimensiones $d_{model} \times \vert{}V\vert{}$ (en muchas arquitecturas comparte pesos con $W_E^T$).


    * **Hiperparámetro de Temperatura ($T$):** Escalar positivo ($T > 0$) para controlar la entropía de la distribución.




* **De dónde vienen:**
    * $X_{final}$ es el vector final que contiene el contexto procesado por toda la red.
    * $W_U$ son pesos aprendidos.



* **Operaciones y orden:**
    1. **Selección del último vector:** Tomar la última posición $x_L \in \mathbb{R}^{d_{model}}$ correspondiente al último token procesado.


    2. **Cálculo de Logits:** Multiplicar por la matriz de des-embedding: $Z = x_L W_U \in \mathbb{R}^{\vert{}V\vert{}}$.


    3. **Escalado por Temperatura:** $Z_{scaled} = \frac{Z}{T}$.

    4. **Distribución de Probabilidad:** Aplicar Softmax para obtener probabilidades que sumen 1: $P(t_{L+1}) = \text{Softmax}(Z_{scaled})$.

* **Finalidad:** Evaluar la correlación del vector de contexto enriquecido contra todas las palabras del vocabulario y obtener una distribución categórica para muestrear el siguiente token autoregresivo.