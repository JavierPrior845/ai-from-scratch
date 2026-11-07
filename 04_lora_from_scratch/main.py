import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# BLOQUE 1: FUNDAMENTOS MATEMÁTICOS Y FORWARD PASS DE LoRA (LOW-RANK ADAPTATION)
# ==============================================================================
# Basado en la documentación de `docs.md` (Sección 1)
# En este script abordamos el mecanismo fundamental de LoRA:
# 1. Congelar los pesos pre-entrenados W_0 de una proyección lineal (ej. W_q, W_k, W_v).
# 2. Descomponer la actualización Delta W en dos matrices de bajo rango: A (r x k) y B (d x r).
# 3. Computar el forward pass de forma asociativa: h = X W_0^T + (alpha / r) * ((X A^T) B^T).
# 4. Analizar el recuento de parámetros y el número de operaciones (FLOPs).

# ------------------------------------------------------------------------------
# 1. Hiperparámetros y Dimensiones del Bloque 1
# ------------------------------------------------------------------------------
# b (batch_size): Número de secuencias por lote.
# s (seq_len): Longitud de contexto (número de tokens).
# k (in_features): Dimensión de entrada del vector de activación.
# d (out_features): Dimensión proyectada de salida.
# r (rank): Rango intrínseco de adaptación (r << min(k, d)).
# alpha: Escalar constante para controlar la magnitud de la adaptación.

batch_size = 2      # b
seq_len = 16        # s
in_features = 512   # k (ej. d_model en una proyección de atención)
out_features = 512  # d
r = 8               # r (rango bajo)
alpha = 16.0        # alpha (comúnmente 2 * r)

print("=" * 75)
print("--- 1. HIPERPARÁMETROS Y DIMENSIONES (BLOQUE 1) ---")
print(f"Batch size (b): {batch_size} | Longitud de secuencia (s): {seq_len}")
print(f"Dimensión de entrada (k): {in_features} | Dimensión de salida (d): {out_features}")
print(f"Rango LoRA (r): {r} | Hyperparámetro alpha: {alpha}")
print(f"Factor de escala (alpha / r): {alpha / r:.2f}")
print("=" * 75 + "\n")


# ------------------------------------------------------------------------------
# 2. Clase PyTorch: LoRALinear (Enfoque Bloque 1: Forward Pass de Bajo Rango)
# ------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """
    Capa Lineal con Adaptador de Bajo Rango (LoRA) para el Forward Pass.

    Matemática:
        h = X W_0^T + (alpha / r) * ((X A^T) B^T) + bias

    Donde:
        - W_0: Matriz pre-entrenada congelada [out_features, in_features]
        - A: Proyección descendente entrenable [r, in_features]
        - B: Proyección ascendente entrenable [out_features, r]
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: float = 16.0,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0

        # 1. Matriz de pesos base pre-entrenada W_0 (Congelada: requires_grad = False)
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features), requires_grad=False
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features), requires_grad=False)
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

        # 2. Matrices de bajo rango A y B (Entrenables)
        # A proyecta hacia abajo: in_features (k) -> r
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        # B proyecta hacia arriba: r -> out_features (d)
        self.lora_B = nn.Parameter(torch.empty(out_features, r))

        self.reset_parameters()

    def reset_parameters(self):
        """
        Inicialización asimétrica de LoRA:
        - A se inicializa aleatoriamente (Kaiming uniform) para romper simetría.
        - B se inicializa estrictamente a ceros.
        Garantía: Al paso 0, B @ A = 0, por lo que Delta W = 0 y la salida
        coincide exactamente con la del modelo base original.
        """
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calcula la salida combinada de la capa lineal base y la rama LoRA.

        Args:
            x: Tensor de entrada [b, s, in_features]

        Returns:
            h: Tensor de salida [b, s, out_features]
        """
        # Paso 1: Salida de la matriz base pre-entrenada: h_base = X W_0^T + bias
        base_out = F.linear(x, self.weight, self.bias)

        # Paso 2: Rama adaptadora con multiplicación asociativa:
        # 2.1 Proyección descendente: (X A^T) -> [b, s, r]
        down_projected = F.linear(x, self.lora_A)

        # 2.2 Proyección ascendente: ((X A^T) B^T) -> [b, s, out_features]
        up_projected = F.linear(down_projected, self.lora_B)

        # 2.3 Escalado por (alpha / r)
        delta_h = up_projected * self.scaling

        # Paso 3: Combinación lineal final
        return base_out + delta_h


# ------------------------------------------------------------------------------
# 3. Demostración y Verificación Paso a Paso
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(42)

    # 1. Simulación de un lote de activaciones de entrada (X)
    # Por ejemplo, las activaciones de entrada a la proyección Query (W_q)
    x = torch.randn(batch_size, seq_len, in_features)
    print(f"Tensor de entrada X: dimensiones = {list(x.shape)} [b, s, k]")

    # 2. Instanciación de la capa LoRALinear
    lora_linear = LoRALinear(
        in_features=in_features,
        out_features=out_features,
        r=r,
        lora_alpha=alpha,
        bias=True,
    )

    # 3. Verificación de dimensiones de tensores internos
    print("\n--- 2. DIMENSIONES DE MATRICES INTERNAS ---")
    print(f"W_0 (base congelada): {list(lora_linear.weight.shape)} [d, k]")
    print(f"Matriz A (bajada a r): {list(lora_linear.lora_A.shape)} [r, k]")
    print(f"Matriz B (subida a d): {list(lora_linear.lora_B.shape)} [d, r]")

    # 4. Traza paso a paso del flujo de cálculo
    print("\n--- 3. TRAZA PASO A PASO DEL FORWARD PASS ---")
    # Base:
    h_base = F.linear(x, lora_linear.weight, lora_linear.bias)
    print(f"1. Base path: X @ W_0^T + bias          -> shape: {list(h_base.shape)} [b, s, d]")

    # Proyección descendente:
    down = F.linear(x, lora_linear.lora_A)
    print(f"2. Proyección A: X @ A^T               -> shape: {list(down.shape)} [b, s, r]")

    # Proyección ascendente:
    up = F.linear(down, lora_linear.lora_B)
    print(f"3. Proyección B: (X @ A^T) @ B^T        -> shape: {list(up.shape)} [b, s, d]")

    # Escalado y suma:
    delta_h = up * lora_linear.scaling
    h_total = h_base + delta_h
    print(f"4. Escalado y suma: h_base + (alpha/r)*up -> shape: {list(h_total.shape)} [b, s, d]")

    # 5. Comprobación del Paso 0 (B = 0 => h_total == h_base)
    diff = (h_total - h_base).abs().max().item()
    print("\n--- 4. VERIFICACIÓN DE IDENTIDAD EN PASO 0 ---")
    print(f"Diferencia máxima |h_total - h_base|: {diff:.10f}")
    if diff == 0.0:
        print("✓ CORRECTO: Dado que B = 0, Delta W = 0 exactamente al inicializar.")

    # 6. Comparativa de Parámetros y FLOPs (Líneas 33-34 de docs.md)
    print("\n--- 5. COMPARATIVA DE PARÁMETROS Y CÓMPUTO (FLOPs) ---")
    base_params = in_features * out_features
    lora_params = (r * in_features) + (out_features * r)
    dense_flops_per_token = in_features * out_features
    lora_flops_per_token = r * (in_features + out_features)

    print(f"Parámetros matriz densa completa (W): {base_params:,}")
    print(f"Parámetros adaptadores LoRA (A + B):  {lora_params:,} ({lora_params / base_params * 100:.2f}%)")
    print(f"FLOPs por token (caso denso Delta W): {dense_flops_per_token:,}")
    print(f"FLOPs por token (rama asociativa LoRA): {lora_flops_per_token:,}")
    print(f"Reducción computacional en la rama adaptadora: {dense_flops_per_token / lora_flops_per_token:.1f}x menos operaciones")
    print("=" * 75 + "\n")

    # ==============================================================================
    # BLOQUE 2: DINÁMICA DE GRADIENTES, AISLAMIENTO Y OPTIMIZACIÓN (BACKPROPAGATION)
    # ==============================================================================
    # Basado en la documentación de `docs.md` (Sección 2)
    # En este bloque verificamos empíricamente:
    # 1. Que W_0 no recibe gradientes (grad is None).
    # 2. La asimetría del paso 0: grad(B) != 0 mientras grad(A) == 0 (porque B=0).
    # 3. La propagación hacia atrás a la entrada X (nabla_X L).
    # 4. La actualización con AdamW y rotura orgánica de simetría en el paso 1.
    # 5. El análisis de ahorro masivo de memoria VRAM en el optimizador.

    print("=" * 75)
    print("--- 6. BLOQUE 2: DINÁMICA DE GRADIENTES Y BACKPROPAGATION ---")

    # 1. Entrada con tracking de gradientes para verificar gradiente hacia capas anteriores (nabla_X L)
    x_train = torch.randn(batch_size, seq_len, in_features, requires_grad=True)
    target = torch.randn(batch_size, seq_len, out_features)

    # 2. Forward pass y cálculo de la función de pérdida (MSE como ejemplo de L)
    output = lora_linear(x_train)
    loss = F.mse_loss(output, target)
    print(f"Pérdida inicial en paso 0 (L): {loss.item():.6f}")

    # 3. Retropropagación (Backpropagation)
    loss.backward()

    # 4. Inspección de gradientes en el paso 0
    print("\n[Diagnóstico de Gradientes al Paso 0]:")
    print(f"  - Gradiente en W_0 base (congelado):       {lora_linear.weight.grad} (requires_grad={lora_linear.weight.requires_grad})")
    print(f"  - Gradiente en Bias base (congelado):      {lora_linear.bias.grad}")
    print(f"  - Gradiente en B (up-proj):                Presente, norma = {lora_linear.lora_B.grad.norm().item():.6f} (NO nulo)")
    print(f"  - Gradiente en A (down-proj):              Norma = {lora_linear.lora_A.grad.norm().item():.6f} (Estrictamente 0 por B=0)")
    print(f"  - Gradiente hacia la entrada X (nabla_X):  Presente, norma = {x_train.grad.norm().item():.6f} (fluye a capas anteriores)")

    assert lora_linear.weight.grad is None, "ERROR: ¡Los pesos base W_0 no deben recibir gradientes!"
    assert lora_linear.lora_B.grad is not None and lora_linear.lora_B.grad.norm() > 0, "ERROR: B debe recibir gradiente no nulo al paso 0."
    assert lora_linear.lora_A.grad.norm() == 0, "ERROR: A debe tener gradiente 0 en el paso 0 debido a B=0."
    assert x_train.grad is not None and x_train.grad.norm() > 0, "ERROR: X debe recibir gradientes para las capas anteriores."
    print("✓ CORRECTO: Aislamiento perfecto de W_0 y confirmación de la asimetría de inicialización.")

    # 5. Paso de Optimización con AdamW y Rotura de Simetría
    print("\n--- 7. OPTIMIZACIÓN CON AdamW Y ROTURA ORGÁNICA DE SIMETRÍA ---")
    optimizer = torch.optim.AdamW([lora_linear.lora_A, lora_linear.lora_B], lr=1e-2)

    # Paso 1 del optimizador: actualiza B con su gradiente no nulo
    optimizer.step()
    optimizer.zero_grad()

    # En el paso 1, B ya no es cero:
    norm_B_step1 = lora_linear.lora_B.norm().item()
    print(f"Norma de B tras el paso 1: {norm_B_step1:.6f} (B ya no es cero)")

    # Ahora ejecutamos un segundo forward y backward pass
    output_step1 = lora_linear(x_train)
    loss_step1 = F.mse_loss(output_step1, target)
    loss_step1.backward()

    norm_grad_A_step1 = lora_linear.lora_A.grad.norm().item()
    norm_grad_B_step1 = lora_linear.lora_B.grad.norm().item()
    print(f"[Gradientes al Paso 1]:")
    print(f"  - Gradiente en B: Norma = {norm_grad_B_step1:.6f}")
    print(f"  - Gradiente en A: Norma = {norm_grad_A_step1:.6f} (¡Ahora es NO nulo! Simetría rota)")
    assert norm_grad_A_step1 > 0, "ERROR: A debe recibir gradientes tan pronto como B != 0."
    print("✓ CORRECTO: La simetría se ha roto de forma natural en el paso 1.")

    # 6. Mini bucle de entrenamiento (5 pasos adicionales)
    print("\n--- 8. MINI-BUCLE DE ENTRENAMIENTO (CONVERGENCIA DE L) ---")
    print(f"Paso 0: Pérdida = {loss.item():.6f}")
    print(f"Paso 1: Pérdida = {loss_step1.item():.6f}")

    # Guardamos copia del W_0 original para verificar que nunca cambia
    w0_original = lora_linear.weight.clone()

    for step in range(2, 6):
        optimizer.step()
        optimizer.zero_grad()
        out = lora_linear(x_train)
        l = F.mse_loss(out, target)
        l.backward()
        print(f"Paso {step}: Pérdida = {l.item():.6f}")

    # Comprobar que W_0 no cambió en absoluto tras entrenar
    w0_diff = (lora_linear.weight - w0_original).abs().max().item()
    print(f"\nDiferencia máxima en W_0 tras 5 pasos de entrenamiento: {w0_diff:.10f}")
    assert w0_diff == 0.0, "ERROR: W_0 ha sido modificado durante el entrenamiento."
    print("✓ CORRECTO: W_0 se ha mantenido 100% inalterado durante todo el entrenamiento.")

    # 7. Comparativa de Memoria VRAM en el Optimizador (Sección 2.3 de docs.md)
    print("\n--- 9. HUELLA DE MEMORIA VRAM EN EL OPTIMIZADOR (AdamW) ---")
    bytes_per_param_adam = 8  # 4 bytes (m_t) + 4 bytes (v_t)

    vram_full_adam = base_params * bytes_per_param_adam
    vram_lora_adam = lora_params * bytes_per_param_adam

    print(f"Memoria estados AdamW en Full Fine-Tuning de la capa: {vram_full_adam / 1024:.2f} KB ({vram_full_adam:,} bytes)")
    print(f"Memoria estados AdamW en LoRA (r={r}):                 {vram_lora_adam / 1024:.2f} KB ({vram_lora_adam:,} bytes)")
    print(f"Reducción de VRAM del optimizador:                    {vram_full_adam / vram_lora_adam:.1f}x menos memoria")
    print("=" * 75)
