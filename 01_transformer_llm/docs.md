Para implementar un Transformer autoregresivo (*Decoder-only*) desde cero, la arquitectura se desglosa en bloques secuenciales donde cada uno tiene entradas, matrices de parámetros, operaciones ordenadas y una finalidad matemática muy definida.

---

### Bloque 1: Entrada, Tokenización y Embeddings

Este bloque convierte texto crudo en representaciones vectoriales densas y añade información sobre el orden de la secuencia.

* **Valores y Matrices involucrados:**
    * **Vocabulario ($V$):** Conjunto finito predefinido de tokens de tamaño $\vert{}V\vert{}$ (por ejemplo, 50.000 tokens).


    * **Secuencia de IDs de entrada ($T$):** Vector discreto de enteros $[t_1, t_2, \dots, t_L]$ de longitud de contexto $L$.


    * **Matriz de Embedding de Tokens ($W_E$):** Matriz de parámetros entrenables con dimensiones $\vert{}V\vert{} \times d_{model}$.


    * **Matriz o Función de Posición ($P$):** Matriz de dimensiones $L \times d_{model}$ (pueden ser funciones sinusoidales fijas como en el paper original o una matriz de pesos aprendible).

* **De dónde vienen:**
    * Los IDs proceden del algoritmo de tokenización sobre el texto.


    * $W_E$ y $P$ se inicializan aleatoriamente y sus pesos se optimizan durante el entrenamiento.


* **Operaciones y orden:**
    1. **Lookup de Tokens:** Se busca la fila correspondiente a cada ID en $W_E$ para formar el tensor $X_{tok} \in \mathbb{R}^{L \times d_{model}}$.


    2. **Suma Posicional:** Se calcula la suma elemento a elemento: $X = X_{tok} + P$.


* **Finalidad:** Proyectar cada símbolo discreto a un espacio continuo de alta dimensión ($d_{model}$) donde las distancias y direcciones tengan significado semántico, asegurando además que el modelo reconozca el orden secuencial de las palabras.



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

### Bloque 3: Mecanismo de Multi-Head Causal Self-Attention

Permite que los vectores de la secuencia interactúen entre sí y absorban contexto sin mirar tokens futuros.

* **Valores y Matrices involucrados:**
* **Matrices de Proyección ($W_Q, W_K, W_V$):** Matrices de pesos de dimensiones $d_{model} \times d_{model}$ (divididas internamente en $h$ cabezas de dimensión $d_k = d_{model} / h$).


* **Matriz de Proyección de Salida ($W_O$):** Matriz de pesos de dimensiones $d_{model} \times d_{model}$.


* **Máscara Causal ($M$):** Matriz fija de $L \times L$ con valor $0$ en la diagonal y triángulo inferior, y $-\infty$ en el triángulo superior estricto.




* **De dónde vienen:**
* La entrada $X_{norm}$ proviene de la normalización de capa.


* $W_Q, W_K, W_V, W_O$ son parámetros entrenables.




* **Operaciones y orden:**
1. **Proyecciones Lineales:** Calcular $Q = X_{norm} W_Q$, $K = X_{norm} W_K$, $V = X_{norm} W_V$.


2. **División en Cabezas (*Multi-Head Split*):** Reestructurar las dimensiones de $Q, K, V$ a la forma $(h, L, d_k)$.
3. **Producto Punto Escalado:** Multiplicar Querys y Keys para medir afinidades: $S = \frac{Q K^T}{\sqrt{d_k}}$.


4. **Enmascaramiento Causal:** Aplicar la máscara sobre las puntuaciones: $S_{masked} = S + M$.


5. **Cálculo de Pesos de Atención:** Normalizar con Softmax por fila: $A = \text{Softmax}(S_{masked})$.


6. **Ponderación de Valores:** Multiplicar los pesos por los vectores Value: $\text{Head}_i = A \cdot V$.


7. **Concatenación y Proyección Final:** Unir todas las cabezas de nuevo en $(L, d_{model})$ y multiplicar por la matriz de salida: $Y_{att} = \text{Concat}(\text{Head}_1, \dots, \text{Head}_h) W_O$.


* **Finalidad:** $Q$ formula una "pregunta", $K$ describe de qué trata cada posición previa, el producto $Q K^T$ mide la relevancia mediante similitud, y $V$ aporta la información que se transfiere para enriquecer el vector del token.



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