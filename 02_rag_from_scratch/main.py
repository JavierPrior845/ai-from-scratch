"""
Implementación de RAG (Retrieval-Augmented Generation) desde cero.
Estructurado en bloques pedagógicos independientes con PyTorch.

Bloque 1: Estrategias de Chunking (Segmentación de Texto)
Bloque 2: Embeddings Semánticos y Normalización L2
"""

from typing import List, Dict, Any, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# BLOQUE 1: ESTRATEGIAS DE CHUNKING (SEGMENTACIÓN DE TEXTO)
# ==============================================================================
# Basado en docs.md (Bloque 1). Divide texto largo en fragmentos procesables
# controlando el tamaño máximo (chunk_size) y solapamiento (overlap).

def sliding_window_chunking(
    text: str, chunk_size: int = 200, overlap: int = 50
) -> List[Dict[str, Any]]:
    """Divide texto en fragmentos utilizando una ventana deslizante de caracteres.
    
    Fórmulas:
        step = chunk_size - overlap
        Rango chunk i: [i * step, i * step + chunk_size]
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor que 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap debe ser >= 0 y menor que chunk_size.")

    step = chunk_size - overlap
    chunks: List[Dict[str, Any]] = []
    text_len = len(text)

    start = 0
    chunk_id = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_text = text[start:end]
        chunks.append({
            "chunk_id": chunk_id,
            "text": chunk_text,
            "start_idx": start,
            "end_idx": end,
        })
        chunk_id += 1
        start += step
        if end == text_len:
            break

    return chunks


def semantic_paragraph_chunking(
    text: str, max_chunk_size: int = 300, overlap: int = 50
) -> List[Dict[str, Any]]:
    """Divide respetando saltos de línea dobles (\\n\\n) antes de truncar por tamaño.
    
    Si un párrafo individual excede max_chunk_size, se subdivide aplicando ventana deslizante.
    """
    raw_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[Dict[str, Any]] = []
    chunk_id = 0

    current_buffer = ""
    for para in raw_paragraphs:
        # Si un solo párrafo supera el tamaño máximo permitido, subdividirlo
        if len(para) > max_chunk_size:
            if current_buffer:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": current_buffer.strip(),
                })
                chunk_id += 1
                current_buffer = ""

            sub_chunks = sliding_window_chunking(para, chunk_size=max_chunk_size, overlap=overlap)
            for sc in sub_chunks:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": sc["text"],
                })
                chunk_id += 1
            continue

        # Acumular párrafos mientras quepan en el tamaño máximo
        potential_text = f"{current_buffer}\n\n{para}".strip() if current_buffer else para
        if len(potential_text) <= max_chunk_size:
            current_buffer = potential_text
        else:
            if current_buffer:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": current_buffer,
                })
                chunk_id += 1
            current_buffer = para

    if current_buffer:
        chunks.append({
            "chunk_id": chunk_id,
            "text": current_buffer,
        })

    return chunks


# ==============================================================================
# BLOQUE 2: EMBEDDINGS SEMÁNTICOS (VECTORIZACIÓN & NORMALIZACIÓN L2)
# ==============================================================================
# Basado en docs.md (Bloque 2).
#
# Convierte cadenas de texto en vectores densos unitarios en R^d.
# Implementa:
#   1. Tokenización por sub-palabras/términos y generación de máscaras de atención.
#   2. Extracción de estados latentes contextuales (H in R^[B, L, d]).
#   3. Mean-Pooling ponderado por máscara (elimina contaminación por padding).
#   4. Normalización euclidiana L2 (||v||_2 = 1) para reducir Similitud Coseno
#      a un simple producto escalar directo: sim(u, v) = u · v^T.

class SimpleTokenizer:
    """Tokenizador léxico con vocabulario dinámico para propósitos pedagógicos.
    
    Separa texto en palabras/tokens, asigna IDs y genera tensores con padding
    y máscara de atención binaria (1 = token real, 0 = relleno).
    """
    def __init__(self):
        # Tokens especiales canónicos
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.token_to_id: Dict[str, int] = {self.pad_token: 0, self.unk_token: 1}
        self.id_to_token: Dict[int, str] = {0: self.pad_token, 1: self.unk_token}

    def build_vocab(self, texts: List[str]) -> None:
        """Construye el vocabulario a partir de una lista de textos."""
        for text in texts:
            words = self._tokenize(text)
            for w in words:
                if w not in self.token_to_id:
                    idx = len(self.token_to_id)
                    self.token_to_id[w] = idx
                    self.id_to_token[idx] = w

    def _tokenize(self, text: str) -> List[str]:
        """Limpia caracteres de puntuación simples y separa por espacios."""
        clean_text = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
        return [w for w in clean_text.split() if w]

    def encode(self, texts: List[str], max_len: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convierte una lista de textos en tensores por lotes:
        
        Returns:
            input_ids: Tensor de dimensión [B, L] con IDs de tokens.
            attention_mask: Tensor de dimensión [B, L] (1 para tokens reales, 0 para padding).
        """
        tokenized_seqs = [self._tokenize(t) for t in texts]
        if not tokenized_seqs:
            return torch.empty((0, 0), dtype=torch.long), torch.empty((0, 0), dtype=torch.float32)

        actual_max_len = max(len(seq) for seq in tokenized_seqs) if max_len is None else max_len
        actual_max_len = max(actual_max_len, 1)

        batch_ids = []
        batch_masks = []

        pad_id = self.token_to_id[self.pad_token]
        unk_id = self.token_to_id[self.unk_token]

        for seq in tokenized_seqs:
            ids = [self.token_to_id.get(w, unk_id) for w in seq[:actual_max_len]]
            mask = [1.0] * len(ids)

            # Relleno con padding hasta actual_max_len
            padding_len = actual_max_len - len(ids)
            ids.extend([pad_id] * padding_len)
            mask.extend([0.0] * padding_len)

            batch_ids.append(ids)
            batch_masks.append(mask)

        return (
            torch.tensor(batch_ids, dtype=torch.long),
            torch.tensor(batch_masks, dtype=torch.float32),
        )

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)


class SemanticEmbeddingModel(nn.Module):
    """Modelo de embeddings con pooling con máscara y normalización L2.
    
    Flujo matemático:
      1. T, Mask = Tokenizer(texts)
      2. H = W_E(T) + P(pos)  --> Estados densos contextuales [B, L, d]
      3. s_sum = sum_j (H_j * Mask_j)  --> Suma ponderada [B, d]
      4. v_raw = s_sum / clamp(sum_j Mask_j, min=1e-9) --> Mean-Pooling [B, d]
      5. v_hat = v_raw / (||v_raw||_2 + eps) --> Proyección a hiperesfera unitaria S^{d-1}
    """
    def __init__(self, vocab_size: int, d_model: int = 64, max_seq_len: int = 128):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Tabla de embeddings de tokens (W_E)
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=0,
        )

        # Embedding posicional (P)
        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=d_model,
        )

        # Proyección lineal interna para interacción de características
        self.proj = nn.Linear(d_model, d_model)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Args:
            input_ids: Tensor [B, L] con índices de tokens.
            attention_mask: Tensor [B, L] con 1.0 en tokens reales y 0.0 en padding.
            
        Returns:
            normalized_embeddings: Tensor [B, d_model] con norma L2 = 1.0.
        """
        B, L = input_ids.shape
        device = input_ids.device

        # 1. Lookup de tokens: [B, L, d_model]
        x_tok = self.token_embedding(input_ids)

        # 2. Lookup de posiciones: [1, L, d_model]
        positions = torch.arange(0, L, device=device).unsqueeze(0)
        positions = positions.clamp(max=self.max_seq_len - 1)
        x_pos = self.position_embedding(positions)

        # 3. Suma de token + posición y paso por proyección: [B, L, d_model]
        h = F.relu(self.proj(x_tok + x_pos))

        # 4. Mean-Pooling ponderado por la máscara:
        #    Expandimos la máscara de [B, L] a [B, L, d_model]
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(h)
        
        #    Suma de las representaciones únicamente en tokens válidos
        sum_embeddings = torch.sum(h * mask_expanded, dim=1)  # [B, d_model]
        
        #    Cantidad de tokens reales por secuencia (evitando división por cero)
        sum_mask = attention_mask.sum(dim=1, keepdim=True).clamp(min=1e-9)  # [B, 1]
        
        #    Promedio de embeddings (v_raw)
        v_raw = sum_embeddings / sum_mask  # [B, d_model]

        # 5. Normalización Euclidiana L2:
        #    ||v_raw||_2 = sqrt(sum(v_j^2))
        #    v_norm = v_raw / ||v_raw||_2
        v_norm = F.normalize(v_raw, p=2, dim=-1, eps=1e-9)

        return v_norm


def compute_cosine_similarity(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Calcula la similitud coseno entre dos conjuntos de vectores normalizados.
    
    Si ambos tensores están normalizados en norma L2, la similitud es
    simplemente la multiplicación matricial (producto escalar):
        sim(u, v) = u · v^T
    """
    return torch.matmul(u, v.T)


# ==============================================================================
# BLOQUE 3: BASE DE DATOS VECTORIAL EN MEMORIA (IN-MEMORY VECTOR STORE)
# ==============================================================================
# Basado en docs.md (Bloque 3).
#
# Almacena una matriz continua M_docs de dimensiones [N, d] y una lista de
# metadatos paralela de tamaño N. Permite indexar, añadir y persistir en RAM.

class InMemoryVectorStore:
    """Base de datos vectorial en memoria respaldada por tensores PyTorch."""

    def __init__(self, d_model: int):
        self.d_model = d_model
        # Matriz M_docs [N, d]
        self.vectors: torch.Tensor = torch.empty((0, d_model), dtype=torch.float32)
        # Metadatos paralelos correspondientes a cada fila i
        self.metadata: List[Dict[str, Any]] = []

    def add(self, embeddings: torch.Tensor, metadatas: List[Dict[str, Any]]) -> None:
        """Añade un lote de embeddings [B, d] y sus metadatos asociados a M_docs.
        
        Args:
            embeddings: Tensor [B, d_model] de vectores unitarios (norma L2 = 1.0).
            metadatas: Lista de diccionarios con metadatos de los chunks.
        """
        if embeddings.shape[1] != self.d_model:
            raise ValueError(f"Dimensión esperada {self.d_model}, recibida {embeddings.shape[1]}")
        if len(embeddings) != len(metadatas):
            raise ValueError("La cantidad de embeddings debe coincidir con la de metadatos.")

        # Asegurar que los vectores estén en CPU para almacenamiento continuo
        cpu_embeddings = embeddings.detach().cpu()
        
        if self.vectors.shape[0] == 0:
            self.vectors = cpu_embeddings
        else:
            # Concatenación a lo largo de la dimensión de documentos (dim=0)
            self.vectors = torch.cat([self.vectors, cpu_embeddings], dim=0)

        self.metadata.extend(metadatas)

    def __len__(self) -> int:
        return self.vectors.shape[0]


# ==============================================================================
# BLOQUE 4: RECUPERACIÓN TOP-K (RETRIEVAL)
# ==============================================================================
# Basado en docs.md (Bloque 4).
#
# Calcula de forma vectorizada las puntuaciones de afinidad s in R^[1, N]
# entre la query y el corpus mediante producto escalar matricial, y extrae
# los K documentos más relevantes con torch.topk().

class TopKRetriever:
    """Motor de búsqueda y recuperación semántica sobre un InMemoryVectorStore."""

    def __init__(
        self,
        vector_store: InMemoryVectorStore,
        tokenizer: SimpleTokenizer,
        embedding_model: SemanticEmbeddingModel,
    ):
        self.vector_store = vector_store
        self.tokenizer = tokenizer
        self.embedding_model = embedding_model

    def retrieve(
        self,
        query: str,
        k: int = 2,
        metric: str = "cosine",
    ) -> List[Dict[str, Any]]:
        """Recupera los K chunks más relevantes para una consulta de texto.
        
        Args:
            query: Pregunta o texto del usuario.
            k: Número de fragmentos a recuperar (Top-K).
            metric: Métrica de similitud ('cosine' o 'l2').
            
        Returns:
            Lista de diccionarios con el rank, score y metadatos de los chunks recuperados.
        """
        if len(self.vector_store) == 0:
            return []

        k = min(k, len(self.vector_store))

        # 1. Inferencia del embedding de la query: q_hat in R^[1, d] (L2 norm = 1.0)
        q_ids, q_mask = self.tokenizer.encode([query])
        with torch.no_grad():
            q_emb = self.embedding_model(q_ids, q_mask).cpu()  # [1, d]

        m_docs = self.vector_store.vectors  # [N, d]

        # 2. Operación matricial de similitud según la métrica elegida
        if metric == "cosine":
            # s = q · M_docs^T  --> [1, N]
            scores = torch.matmul(q_emb, m_docs.T).squeeze(0)  # [N]
            # Mayor score de coseno = mayor relevancia (largest=True)
            top_values, top_indices = torch.topk(scores, k=k, largest=True, sorted=True)
        elif metric == "l2":
            # Distancia Euclidiana: d = sqrt(sum((q - v)^2))
            # Gracias a broadcasting: (q_emb - m_docs) es [N, d]
            diff = m_docs - q_emb  # [N, d]
            distances = torch.norm(diff, p=2, dim=-1)  # [N]
            # Menor distancia euclidiana = mayor relevancia (largest=False)
            top_values, top_indices = torch.topk(distances, k=k, largest=False, sorted=True)
        else:
            raise ValueError(f"Métrica desconocida: {metric}. Usa 'cosine' o 'l2'.")

        # 3. Enriquecer con los metadatos correspondientes
        results = []
        for rank, (score_val, idx) in enumerate(zip(top_values.tolist(), top_indices.tolist()), start=1):
            idx_int = int(idx)
            results.append({
                "rank": rank,
                "score": score_val,
                "metric": metric,
                "metadata": self.vector_store.metadata[idx_int],
            })

        return results


# ==============================================================================
# PRUEBAS Y DEMOSTRACIÓN INTEGRADA (BLOQUES 1, 2, 3 Y 4)
# ==============================================================================
if __name__ == "__main__":
    sample_text = (
        "El Retrieval-Augmented Generation (RAG) combina búsqueda de información y generación de lenguaje.\n\n"
        "El primer paso del pipeline es el chunking. Un texto largo no cabe de manera eficiente o pierde granularidad "
        "en los embeddings si se procesa como un único bloque.\n\n"
        "Al aplicar solapamiento (overlap), evitamos cortar oraciones o ideas clave en los bordes de cada fragmento. "
        "El chunking semántico por párrafos respeta la estructura natural del documento antes de considerar el tamaño."
    )

    print("=" * 75)
    print("DEMO BLOQUE 1: ESTRATEGIAS DE CHUNKING")
    print("=" * 75)
    
    print("\n--- 1. Ventana Deslizante (chunk_size=120, overlap=30) ---")
    window_chunks = sliding_window_chunking(sample_text, chunk_size=120, overlap=30)
    for c in window_chunks:
        print(f"[{c['chunk_id']}] ({c['start_idx']}:{c['end_idx']}) -> {repr(c['text'])}")

    print("\n--- 2. Chunking por Párrafos (max_chunk_size=180, overlap=30) ---")
    para_chunks = semantic_paragraph_chunking(sample_text, max_chunk_size=180, overlap=30)
    for c in para_chunks:
        print(f"[{c['chunk_id']}] -> {repr(c['text'])}")

    print("\n" + "=" * 75)
    print("DEMO BLOQUE 2: GENERACIÓN DE EMBEDDINGS Y NORMALIZACIÓN L2")
    print("=" * 75)

    corpus_texts = [c["text"] for c in para_chunks]
    
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(corpus_texts)
    
    test_queries = [
        "El primer paso del pipeline es el chunking",
        "Generación de lenguaje y búsqueda de información",
    ]
    tokenizer.build_vocab(test_queries)
    
    print(f"Tamaño del vocabulario: {tokenizer.vocab_size} tokens")

    d_model = 64
    embedding_model = SemanticEmbeddingModel(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        max_seq_len=64,
    )
    embedding_model.eval()

    chunk_ids, chunk_mask = tokenizer.encode(corpus_texts)
    with torch.no_grad():
        doc_embeddings = embedding_model(chunk_ids, chunk_mask)

    print(f"Dimensión del tensor M_docs: {list(doc_embeddings.shape)} [N, d]")
    print(f"Norma L2 de cada embedding: {torch.norm(doc_embeddings, p=2, dim=-1).tolist()}")

    print("\n" + "=" * 75)
    print("DEMO BLOQUE 3: INDEXACIÓN EN IN-MEMORY VECTOR STORE")
    print("=" * 75)

    vector_store = InMemoryVectorStore(d_model=d_model)
    vector_store.add(doc_embeddings, para_chunks)
    print(f"Documentos indexados en VectorStore: {len(vector_store)}")
    print(f"Dimensiones de la matriz interna de vectores: {list(vector_store.vectors.shape)}")

    print("\n" + "=" * 75)
    print("DEMO BLOQUE 4: RECUPERACIÓN TOP-K (SIMILITUD COSENO & L2)")
    print("=" * 75)

    retriever = TopKRetriever(
        vector_store=vector_store,
        tokenizer=tokenizer,
        embedding_model=embedding_model,
    )

    for query in test_queries:
        print(f"\nConsulta: '{query}'")
        
        # Recuperación por Similitud Coseno (Top-2)
        top_cosine = retriever.retrieve(query, k=2, metric="cosine")
        print("  [Top-2 por Similitud Coseno (Mayor score es mejor)]:")
        for res in top_cosine:
            print(f"    Rank {res['rank']} (Score: {res['score']:.4f}) -> {repr(res['metadata']['text'][:70])}...")

        # Recuperación por Distancia Euclidiana L2 (Top-2)
        top_l2 = retriever.retrieve(query, k=2, metric="l2")
        print("  [Top-2 por Distancia Euclidiana L2 (Menor distancia es mejor)]:")
        for res in top_l2:
            print(f"    Rank {res['rank']} (Distancia: {res['score']:.4f}) -> {repr(res['metadata']['text'][:70])}...")

