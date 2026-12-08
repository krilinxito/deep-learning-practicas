---
titulo: Referencia rápida de código — PyTorch y Hugging Face (P3–P7)
tags: [referencia, codigo, pytorch, defensa]
categoria: referencia
---

# Referencia rápida de código — PyTorch y Hugging Face (P3–P7)

> Guía de bolsillo para **defensa oral rápida** cuando el profesor señala una línea al azar en los notebooks de **P3 (`RedDNN`), P4 (`RedCNN`), P5 (`RedRecurrente`), P6 (`Seq2SeqTorch`, `TransformerTorch`, `BiLSTMTorch`, `TransformerClasificadorTorch`, `BertClasificador`) y P7 (`CNNCifar`, `BiLSTMAtencion`, `BERT mini` + XAI)**.

---

## 1. Los 10 mandamientos de PyTorch (si solo recuerdas esto, no repruebas)

1. **Imágenes en NCHW `(N, C, H, W)`:** Keras usa NHWC `(N, H, W, C)`; PyTorch exige canales en el eje `1`. Se cambia con `.transpose(0, 3, 1, 2)` + `np.ascontiguousarray`, **nunca** con `.reshape(...)`.
2. **`optimizador.zero_grad()` en cada lote:** PyTorch **acumula** gradientes (`+=`) por defecto; si lo olvidas, los gradientes se suman lote tras lote y el entrenamiento diverge.
3. **`modelo.eval()` Y `with torch.no_grad():` no son redundantes:** `eval()` apaga `Dropout` y congela `BatchNorm`; `no_grad()` desactiva `autograd` (ahorra RAM y tiempo). En validación/prueba van **los dos**.
4. **Logits crudos + pérdida fusionada:** `forward()` devuelve **logits** (sin `Softmax` ni `Sigmoid`), porque `nn.CrossEntropyLoss` y `nn.BCEWithLogitsLoss` los aplican internamente con mayor estabilidad numérica.
5. **`batch_first=True` siempre en RNN y Atención:** Sin `batch_first=True`, `nn.RNN`/`LSTM`/`GRU` y `nn.MultiheadAttention` esperan `(pasos, lote, features)` y mezclan muestras con tiempo.
6. **`copy.deepcopy(modelo.state_dict())` en Early Stopping:** Sin `deepcopy`, solo guardas referencias a los tensores del modelo, que se sobreescriben en la siguiente época.
7. **Todo en el mismo dispositivo (`.to(dispositivo)`):** Modelo, tensores de entrada, etiquetas y el vector `weight` de la pérdida deben vivir todos en `"cuda"` o todos en `"cpu"`.
8. **`float32` para datos/pesos, `torch.long` (`int64`) para índices:** `nn.CrossEntropyLoss` (etiquetas) y `nn.Embedding` (IDs de tokens) exigen `torch.long`; pasar `float64` de NumPy a capas `float32` da error de tipo.
9. **`key_padding_mask=~mascara` en `nn.MultiheadAttention`:** En PyTorch `True` = **ignorar** (al revés de `tokens != 0` y del `attention_mask` de Hugging Face donde `1/True` = token real).
10. **`.detach().cpu().numpy()` (y `.item()` para escalares):** Para sacar datos a NumPy/Python sin retener el grafo de gradientes en RAM ni fallar cuando el tensor está en GPU.

---

## 2. Tensores, tipos (`dtype`) y formas (`shape`)

### Crear tensores desde NumPy
| Función | ¿Copia memoria? | Cuándo la usas en P3–P7 |
|---|---|---|
| `torch.tensor(arr)` | **Sí, siempre copia** | Constantes pequeñas (`codificacion_posicional` en P6, vector `weight` en P5/P7). |
| `torch.from_numpy(arr)` | **No** (comparte RAM en CPU) | P3–P4 al crear `TensorDataset` y lotes `X_nchw` en CPU sin duplicar memoria. |
| `torch.as_tensor(arr, dtype=...)` | Solo si cambia `dtype` o dispositivo | P6–P7 (`entrenar_pytorch`, `grad_cam`, `gradientes_integrados`): acepta NumPy o tensor sin copia innecesaria. |

### `dtype`: `float32` vs `torch.long` (`int64`)
- **Pesos y entradas continuas → `torch.float32`:** NumPy suele producir `float64` al operar; si entra `float64` a un `nn.Linear`/`nn.Conv2d` (`float32`), PyTorch lanza `RuntimeError: expected scalar type Float but found Double`. Por eso en P3–P7 se hace `.astype("float32")`.
- **Etiquetas de `CrossEntropyLoss` e índices de `nn.Embedding` → `torch.long` (`int64`):** Ambas operaciones **indexan** filas/clases (no hacen multiplicación flotante); en P3–P7 verás `.long()` o `dtype=torch.long`. *(En P7 ECG5000 además se resta `1`: `1..5 → 0..4`, o lanza `IndexError`.)*
- **Etiquetas de `BCEWithLogitsLoss` y `MSELoss` → `torch.float32`:** En P5 (IMDB binaria y Jena regresión), `y` va en `float32` porque se opera matemáticamente contra la salida escalar.

### Operaciones clave de forma y extracción
| Operación | Qué hace exactamente | Uso real en tus notebooks |
|---|---|---|
| `.view(...)` vs `.reshape(...)` | Cambian la forma sin alterar el orden de elementos. `view` exige memoria **contigua**; `reshape` copia solo si hace falta (más seguro). | P6: `logits.reshape(-1, logits.shape[-1])` y `y.reshape(-1)` para `CrossEntropyLoss`. |
| `.permute(...)` | Reordena ejes (equivalente a `np.transpose`). **No** mezcla datos entre ejes. | Equivalente en tensor a `X.transpose(0, 3, 1, 2)` (NHWC → NCHW). |
| `.unsqueeze(d)` / `.squeeze(d)` | Inserta o quita un eje de tamaño `1` en la dimensión `d`. | P5: `salida.squeeze(1)` (`(N,1)→(N,)`) en Jena/IMDB. P7: `x.unsqueeze(-1)` (`(N,140)→(N,140,1)`) en `BiLSTMAtencion`. |
| `.to(dispositivo)` | Mueve modelo o tensor a `"cuda"` o `"cpu"`. **Nota:** en tensores devuelve una copia nueva (`x = x.to(d)`); en `nn.Module` muta *in-place*. | P5–P7: `modelo = modelo.to(dispositivo)`. |
| `.item()` | Extrae un número escalar nativo de Python (`float`/`int`) y **desconecta autograd**. | P3–P7: `perdida.item() * len(etiquetas)` (sin `.item()`, guardarías el grafo entero de cada lote → fuga de RAM). |
| `.detach().cpu().numpy()` | `detach()` corta gradientes → `cpu()` baja de GPU → `numpy()` convierte a `ndarray`. | P6: `self.pesos_atencion = pesos.detach()`. P7: `grad_cam` devuelve `.detach().cpu().numpy()`. |

### Convención NCHW (PyTorch) vs NHWC (Keras / Matplotlib)
- **Keras / Matplotlib:** `(N, H, W, C)` → en CIFAR-10 `(N, 32, 32, 3)`.
- **PyTorch (`nn.Conv2d`):** `(N, C, H, W)` → en CIFAR-10 `(N, 3, 32, 32)`.
- **Conversión correcta (P4 Celda 34, P7 Celda 12):**
  ```python
  X_nchw = np.ascontiguousarray(X_nhwc.transpose(0, 3, 1, 2))
  ```
- **Trampa mortal:** usar `.reshape(-1, 3, 32, 32)` en vez de `.transpose(0, 3, 1, 2)` **no da error**, pero rebana los píxeles RGB secuencialmente destruyendo por completo las imágenes. Si pasas NHWC directo a `Conv2d(3, 32, ...)`, PyTorch falla con `expected input[..., 32, 32, 3] to have 3 channels, but got 32 channels instead`.

---

## 3. Anatomía de `nn.Module`

```python
class RedDNN(nn.Module):                      # 1. Heredar de nn.Module
    def __init__(self, tasa_dropout):
        super().__init__()                    # 2. Obligatorio antes de asignar capas
        self.oculta1 = nn.Linear(784, 256)    # 3. Capas con pesos registradas aquí
        self.relu = nn.ReLU()                 #    (sin pesos: se puede reutilizar)
        self.dropout = nn.Dropout(tasa_dropout)
        self.salida = nn.Linear(256, 10)
        # self.register_buffer("pos", tensor) #    Tensor fijo (no entrenable) que viaja con .to()

    def forward(self, x):                     # 4. Flujo real de los datos
        x = self.dropout(self.relu(self.oculta1(x)))
        return self.salida(x)                 #    Siempre logits (sin Softmax)
```

- **¿Por qué heredar de `nn.Module`?** Registra automáticamente todas las subcapas y tensores entrenables para que funcionen `modelo.parameters()`, `modelo.state_dict()`, `modelo.to(dispositivo)`, `modelo.train()`/`eval()` y el conteo `sum(p.numel() for p in modelo.parameters())`.
- **¿Por qué `super().__init__()`?** Inicializa los diccionarios internos (`_modules`, `_parameters`, `_buffers`); si lo omites, PyTorch lanza `AttributeError` en la primera línea `self.capa = ...`.
- **`__init__` vs `forward`:**
  - En `__init__` **creas y registras** capas con pesos (y listas de capas con `nn.ModuleList`, nunca una `list` normal de Python porque sus pesos quedarían invisibles al optimizador; y tensores fijos con `register_buffer`, como `self.posiciones` en P6 `EmbeddingPosicionalTorch`).
  - En `forward` **defines el cómputo** paso a paso (permite `if`, bucles y salidas múltiples como `CNNCifar.mapas_y_logits` en P7).
- **¿Por qué llamar `modelo(x)` y NO `modelo.forward(x)`?** `modelo(x)` ejecuta `nn.Module.__call__`, que dispara todos los **hooks** (`register_forward_hook`, `register_full_backward_hook`) antes y después de llamar a `forward(x)`. Llamar `modelo.forward(x)` se salta los hooks.

---

## 4. Catálogo de capas reales usadas en tus prácticas (P3–P7)

| Capa | Argumentos clave | Entrada → Salida | Dónde la usas | Trampa típica |
|---|---|---|---|---|
| `nn.Linear` | `in_features, out_features` | `(..., in) → (..., out)` | Todas (P3–P7): ocultas, FF de Transformer y cabezas de salida | En PyTorch debes calcular `in_features` a mano (ej. `128 * 4 * 4` en P4); si cambia un `padding` o `pool`, falla con `mat1 and mat2 shapes cannot be multiplied`. |
| `nn.ReLU` | *(sin pesos)* | Misma forma | P3–P7 (`nn.ReLU()` o `torch.relu`) | Misma instancia se puede reutilizar en varias capas porque no tiene parámetros. |
| `nn.Dropout` | `p` (`0.1`–`0.5`) | Misma forma | P3 (`0.3`), P4 (`0.25`/`0.5`), P5 (`0.3`), P6 (`0.1`/`0.3`), P7 (`0.3`) | Sigue encendido si olvidas `modelo.eval()`, dando predicciones aleatorias y más bajas en validación. |
| `nn.Sequential` | Capas ordenadas | Flujo secuencial | P7 (`bloque_convolucional` y `MLPCifar`) | Solo sirve para flujos de 1 entrada → 1 salida sin ramificaciones ni máscaras. |
| `nn.Conv2d` | `in_channels, out_channels, kernel_size, stride=1, padding=0` | `(N, C_in, H, W) → (N, C_out, H', W')` | P4 (`RedCNN`: `3→32→64→128`, `K=3, P=1`), P7 (`CNNCifar`) | Exige **NCHW**. Para `padding="same"` con $S=1$, pon `padding=(K - 1) // 2` (`1` para `K=3`, `2` para `K=5`). |
| `nn.MaxPool2d` | `kernel_size, stride=None` | `(N, C, H, W) → (N, C, H/k, W/k)` | P4 (`MaxPool2d(2)`), P7 (`F.max_pool2d(x, 2)`) | Si omites `stride`, PyTorch usa `stride = kernel_size` (bloques sin solaparse). `0` parámetros entrenables. |
| `nn.BatchNorm2d` | `num_features` (= canales `C`) | `(N, C, H, W) → (N, C, H, W)` | P7 (`CNNCifar`, tras cada `Conv2d` y antes de `ReLU`) | Si olvidas `modelo.eval()`, usa media/varianza del lote de prueba (con lote=1 falla o se corrompe) en vez de las estadísticas móviles. |
| `nn.AdaptiveAvgPool2d` *(y GAP)* | `output_size` (ej. `1` para GAP) | `(N, C, H, W) → (N, C, 1, 1)` | P7 (`CNNCifar` usa el equivalente exacto `mapas.mean(dim=(2, 3))` → `(N, 128)`) | Sustituye `Flatten` + densa gigante: acepta cualquier `H×W`, reduce brutalmente los parámetros y alinea cada canal con Grad-CAM. |
| `nn.Embedding` | `num_embeddings, embedding_dim, padding_idx=None` | `(N, T)` `long` → `(N, T, d)` `float32` | P5 IMDB (`20000, 64`), P6 Tatoeba/SNLI (`8000/10000, 256` + segmentos `2, 256`) | **Bug real P6:** inicializa con $\mathcal{N}(0, 1)$; al multiplicar por $\sqrt{d}=16$ tapa la codificación posicional ($\pm 1$). Fix: `nn.init.normal_(self.embedding.weight, 0.0, d ** -0.5)`. Con `padding_idx=0` congela el vector del pad en ceros. |
| `nn.RNN` / `nn.GRU` | `input_size, hidden_size, batch_first=True, bidirectional=False` | `(N, T, F) → (salidas, h_n)` | P5 (`RedRecurrente`), P6 (`Seq2SeqTorch` GRU) | Sin `batch_first=True` invierte ejes. Devuelve **tupla de 2**; en P5 usamos `salidas[:, -1, :]` (con pre-padding). |
| `nn.LSTM` | `input_size, hidden_size, num_layers, batch_first=True, bidirectional=False, dropout` | `(N, T, F) → (salidas, (h_n, c_n))` | P5 (`RedRecurrente`), P6 (`BiLSTMTorch`), P7 (`BiLSTMAtencion` 2 capas) | El 2.º retorno es una **tupla `(h_n, c_n)`** (no solo `h_n`). Con `bidirectional=True`, la salida tiene `2 * hidden_size` y concatenas `torch.cat([h_n[0], h_n[1]], dim=1)`. |
| `nn.MultiheadAttention` | `embed_dim, num_heads, dropout, batch_first=True` | `Q, K, V: (N, T, d) → (salida, pesos)` | P6 (`BloqueCodificadorTorch`, `BloqueDecodificadorTorch`) | `embed_dim % num_heads == 0` obligatorio. **`key_padding_mask=True` = ignorar** (`~mascara`). **`attn_mask` causal** con `torch.triu(..., diagonal=1)` (`True` = prohibido). |
| `nn.LayerNorm` | `normalized_shape` (`d`) | `(N, T, d) → (N, T, d)` | P6 (`BloqueCodificadorTorch`, `BloqueDecodificadorTorch`, norma final) | **Pre-LN** (P6): `x + drop(sub(ln(x)))` + `LayerNorm` final (estable sin warmup delicado). **Post-LN** (2017): `ln(x + drop(sub(x)))` (más inestable sin warmup). |

### Fórmula espacial de `Conv2d` / `MaxPool2d` (memoriza esto para P4 y P7)
$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} - K + 2P}{S} \right\rfloor + 1$$
- Ejemplo P4 (`32×32`, `K=3`, `P=1`, `S=1`): `(32 - 3 + 2)/1 + 1 = 32` → `MaxPool2d(2)` → `16 → 8 → 4` → `Flatten` = `128 * 4 * 4 = 2048`.
- Si cambias a `padding=0` (`valid`): `32 → 30 → 15 → 13 → 6 → 4 → 2` → hay que actualizar `nn.Linear(128 * 2 * 2, 128)`.

### Empaquetado de secuencias con post-padding (P6 `Seq2SeqTorch` y `BiLSTMTorch`)
```python
largos = (tokens != 0).sum(dim=1).cpu()   # longitudes reales en CPU (requisito de PyTorch)
empaquetado = nn.utils.rnn.pack_padded_sequence(emb, largos, batch_first=True, enforce_sorted=False)
estados, ultimo_estado = self.codificador(empaquetado)
estados, _ = nn.utils.rnn.pad_packed_sequence(estados, batch_first=True, total_length=tokens.shape[1])
```
- **¿Por qué?** En P5 había **pre-padding** y bastaba `salidas[:, -1, :]`. En P6 hay **post-padding** (ceros al final): sin `pack_padded_sequence`, la GRU/LSTM leería ceros al final y corrompería `ultimo_estado`. `enforce_sorted=False` evita ordenar manualmente el lote por longitud; `total_length` asegura alinear con `mascara_fuente`.

---

## 5. Datos y lotes (`DataLoader` vs slicing manual)

### Forma 1: `TensorDataset` + `DataLoader` (P3 y P4)
```python
conjunto = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
cargador = DataLoader(conjunto, batch_size=128, shuffle=True,
                      generator=torch.Generator().manual_seed(SEMILLA))
```
- `shuffle=True` en train (con `generator` para barajado reproducible); `shuffle=False` y `batch_size=1000` en validación/prueba.

### Forma 2: Slicing manual + recorte dinámico de padding (P5, P6 y P7)
```python
def lotes_pytorch(entradas, y, tamano, mezclar, generador):
    orden = torch.randperm(len(y), generator=generador).to(y.device) if mezclar else torch.arange(len(y), device=y.device)
    for inicio in range(0, len(y), tamano):
        idx = orden[inicio:inicio + tamano]
        lote = [t[idx] for t in entradas]
        # P6/P7: recorte dinámico al largo real del lote (ahorra 2–3× en CPU sin cambiar resultados)
        largo = largo_real(lote[0])
        lote = [t[:, :largo] for t in lote]
        yield lote, y[idx]
```
- **¿Por qué se dejó `DataLoader` en P5–P7?** Cuando el dataset ya cabe en RAM/VRAM, indexar tensores por bloques evita el overhead de Python muestra a muestra de `DataLoader` (2.5–19× más rápido en Colab T4 en P5) y facilita el recorte dinámico de `[PAD]` en P6–P7.
- **Inferencia por lotes (`predecir_pytorch`, P4):** en SVHN (`26 032` fotos), pasar todo de golpe crea ~3.4 GB solo en `conv1`; se itera `range(0, len(X), 1000)` dentro de `torch.no_grad()` y se concatena con `np.concatenate`.

---

## 6. Los 5 pasos sagrados del bucle de entrenamiento + Evaluación

### Plantilla exacta (P3–P7)
```python
modelo.train()                                          # activa Dropout y stats móviles de BatchNorm
for X_lote, y_lote in cargador:
    optimizador.zero_grad()                             # 1. Limpia gradientes acumulados
    logits = modelo(X_lote)                             # 2. Forward pass (logits crudos)
    perdida = funcion_perdida(logits, y_lote)           # 3. Calcula pérdida escalar
    perdida.backward()                                  # 4. Backpropagation (calcula .grad)
    torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)  # (P5–P7) Recorte L2 opcional
    optimizador.step()                                  # 5. Actualiza los pesos con .grad
```

### ¿Qué se rompe si borras o cambias el orden de cada paso?
| Error | Qué pasa exactamente |
|---|---|
| Borrar `optimizador.zero_grad()` | Los gradientes se **suman** lote tras lote (`+=`) → pasos gigantes y entrenamiento inestable/divergente. |
| Poner `zero_grad()` **después** de `backward()` y antes de `step()` | Borras los gradientes recién calculados antes de aplicarlos → `step()` actualiza `0`, la red **no aprende nada**. |
| Borrar `perdida.backward()` | Todos los `.grad` quedan `None`/`0` → los pesos nunca cambian (accuracy queda al azar). |
| Borrar `optimizador.step()` | Calcula gradientes pero jamás modifica los pesos → la red no aprende nada. |
| Poner `clip_grad_norm_` **antes** de `backward()` o **después** de `step()` | Antes de `backward()` los gradientes están en `0` (no recorta nada); después de `step()` los pesos ya recibieron el gradiente explosivo. **Siempre va entre `backward()` y `step()`.** |

### `modelo.train()` vs `modelo.eval()` vs `with torch.no_grad():`
| Instrucción | Qué controla | Si la olvidas… |
|---|---|---|
| `modelo.train()` | Activa `Dropout` y actualiza media/varianza móviles de `BatchNorm`. | Desde la **época 2** (tras evaluar validación), entrenarías con Dropout apagado y BatchNorm congelado. |
| `modelo.eval()` | Apaga `Dropout` y usa media/varianza congeladas de `BatchNorm`. | En validación/prueba el Dropout sigue apagando neuronas → métricas más bajas y distintas en cada ejecución. |
| `with torch.no_grad():` | Apaga el motor `autograd` (no construye grafo de derivadas). | Mismos números, pero consumes mucha más RAM/VRAM y evalúas más lento. |

### Precisión mixta AMP (P6 `entrenar_bert` en GPU)
```python
usar_amp = dispositivo == "cuda"
escalador = torch.amp.GradScaler("cuda", enabled=usar_amp)

optimizador.zero_grad()
with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):
    logits = modelo(*lote)
    perdida = funcion_perdida(logits, y_lote)
escalador.scale(perdida).backward()                     # escala pérdida para evitar underflow en fp16
escalador.unscale_(optimizador)                         # desescala ANTES de recortar gradientes
torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
escalador.step(optimizador)                             # salta el paso si hubo NaN/Inf
escalador.update()                                      # ajusta el factor de escala para el próximo lote
programador.step()                                      # warmup/decay POR LOTE
```
- En CPU `enabled=False` vuelve todo no-op automáticamente; en validación se asegura `.float()` por si hubo `float16`.

---

## 7. Funciones de pérdida, optimizadores y schedulers

### Funciones de pérdida usadas en P3–P7
| Pérdida | Qué exige en `pred` y `target` | Argumentos clave en tus prácticas | Trampa típica |
|---|---|---|---|
| `nn.CrossEntropyLoss` | `pred`: **logits** `(N, C)` `float32` · `target`: índices `0..C-1` `(N,)` **`torch.long`** | `ignore_index=0` (P6 Tatoeba para ignorar `[PAD]`) · `weight=pesos` (P5 ICBHI, P7 ECG5000) | **1)** Poner `Softmax` antes → bug silencioso de *doble softmax* que hunde la accuracy. **2)** Usar `ignore_index=0` en SNLI borraría la clase `0 = Implicación`. **3)** En validación medir **sin `weight`** (P5) para paridad con Keras. |
| `nn.BCEWithLogitsLoss` | `pred`: **logits** `(N,)` `float32` · `target`: `0.0/1.0` `(N,)` **`float32`** | P5 IMDB (`salida.squeeze(1)`) | Poner `torch.sigmoid` en `forward()` → doble sigmoide silenciosa. En inferencia sí aplicas `torch.sigmoid(logits)`. |
| `nn.MSELoss` / `nn.L1Loss` | `pred` y `target` continuos misma forma `float32` | P5 Jena (`MSELoss`, `salida.squeeze(1)`). `L1Loss` = MAE (menos sensible a outliers). | Olvidar `.squeeze(1)` provoca broadcasting `(N, 1)` vs `(N,)` → matriz `(N, N)` (bug silencioso gravísimo). |

### Optimizadores y schedulers
- **`torch.optim.Adam` (P3–P7 desde cero):** tasas adaptativas por parámetro (`lr=1e-3`; en Transformer desde cero P6 se bajó a `5e-4` por sensibilidad de los productos punto sin warmup).
- **`torch.optim.AdamW` (P6–P7 BERT mini, `lr=1e-4, weight_decay=0.01`):** desacopla el *weight decay* (regularización L2) del denominador adaptativo de Adam. En `Adam` clásico con `weight_decay`, la penalización se distorsiona al dividirse por la varianza del gradiente; `AdamW` es el estándar obligatorio en Transformers.
- **`get_linear_schedule_with_warmup(optimizador, int(0.1 * pasos_totales), pasos_totales)` (P6–P7 BERT):**
  - Sube `lr` linealmente `0 → 1e-4` durante el primer **10 %** de los pasos para que la cabeza aleatoria recién inicializada no destruya los pesos preentrenados (**olvido catastrófico**), y luego decae linealmente a `0`.
  - **Trampa clave:** `programador.step()` se llama **en cada lote**, no al final de la época.

---

## 8. Guardado, carga y Early Stopping

### Early Stopping correcto (P5, P6 y P7)
```python
if val_loss < mejor_perdida:
    mejor_perdida = val_loss
    mejores_pesos = copy.deepcopy(modelo.state_dict())   # ¡DEEP COPY obligatorio!
    epocas_sin_mejora = 0
else:
    epocas_sin_mejora += 1
    if epocas_sin_mejora >= PACIENCIA:
        break
modelo.load_state_dict(mejores_pesos)
```
- **¿Por qué `copy.deepcopy(...)`?** `modelo.state_dict()` devuelve un diccionario cuyos valores son **referencias** a los mismos tensores de pesos del modelo. Sin `deepcopy`, el siguiente `optimizador.step()` modifica esos tensores *in-place* y al final restaurarías los pesos de la **última** época, no de la mejor.

### Guardar y cargar en disco (`.pt`)
```python
# Guardar solo los pesos (seguro, liviano y portable)
torch.save(modelo.state_dict(), "salidas/modelo.pt")

# Cargar: 1) instanciar arquitectura, 2) cargar pesos, 3) poner en eval()
modelo = RedCNN(DROPOUT_CONV, DROPOUT_DENSA).to(dispositivo)
modelo.load_state_dict(torch.load("salidas/modelo.pt", map_location=dispositivo, weights_only=True))
modelo.eval()
```
- **¿Por qué `state_dict()` y no `torch.save(modelo, ...)`?** Guardar el objeto completo depende de `pickle` y se rompe si mueves/renombras la clase; `state_dict()` guarda solo tensores.
- **¿Por qué `map_location=dispositivo`?** Permite abrir en CPU local un `.pt` entrenado en GPU (Colab); sin él, lanza `RuntimeError` si no hay CUDA.
- **¿Por qué `weights_only=True`?** Desactiva la ejecución arbitraria de código de `pickle` al cargar archivos `.pt` (recomendación de seguridad de PyTorch).

---

## 9. Autograd avanzado, XAI y Hugging Face (P6–P7)

### Autograd directo para explicabilidad (P7)
- **`tensor.requires_grad_(True)`:** activa el rastreo de gradientes sobre una **entrada** (no sobre pesos) para saliency maps y Gradientes Integrados (`punto = (...).requires_grad_(True)` en P7 Celda 39).
- **`torch.autograd.grad(puntajes.sum(), objetivo)[0]`:** calcula $\partial \text{puntajes}/\partial \text{objetivo}$ y devuelve el tensor directamente **sin acumular basura en `.grad`** de los parámetros del modelo. Usado en:
  - `grad_cam` (P7 Celda 19): `torch.autograd.grad(puntajes.sum(), mapas)[0]` sobre los mapas `(N, 128, 8, 8)` de `CNNCifar.mapas_y_logits`.
  - `gradientes_integrados` (P7 Celda 39): suma gradientes a lo largo de `pasos=64` puntos interpolados entre línea plana `0` y la señal ECG.
- **Hooks en modelos preentrenados (si preguntan cómo hacer Grad-CAM en una ResNet sin editar `forward`):**
  ```python
  h_fwd = capa.register_forward_hook(lambda m, inp, out: cache.update(mapas=out))
  h_bwd = capa.register_full_backward_hook(lambda m, gin, gout: cache.update(grads=gout[0]))
  # ... forward + puntajes.sum().backward() ...
  h_fwd.remove(); h_bwd.remove()   # ¡OBLIGATORIO! Sin .remove() se acumulan y fugan RAM
  ```
- **Truco cuDNN para RNN en `eval()` (P7 Celda 39):**
  ```python
  with torch.backends.cudnn.flags(enabled=False):
      # Gradientes Integrados sobre BiLSTMAtencion en modo eval()
  ```
  En GPU, cuDNN lanza `RuntimeError: cudnn RNN backward can only be called in training mode` si pides derivadas de una LSTM en `eval()`. Desactivar cuDNN temporalmente usa el kernel estándar de PyTorch manteniendo el Dropout apagado.

### Puente con Hugging Face `transformers` y `tokenizers` (P6–P7)
- **Carga de BERT mini (`google/bert_uncased_L-4_H-256_A-4`):**
  ```python
  tokenizador = AutoTokenizer.from_pretrained(NOMBRE_BERT)
  modelo_bert = AutoModelForSequenceClassification.from_pretrained(
      NOMBRE_BERT, num_labels=5, attn_implementation="eager"   # P7: eager para extraer atenciones
  )
  ```
  - Los avisos `UNEXPECTED` (`cls.predictions.*`) y `MISSING` (`classifier.weight/bias`) son **normales**: se descartan las cabezas MLM/NSP y se crea una cabeza nueva aleatoria `256 → num_labels`.
  - **Obligatorio usar SU tokenizador** (`30 522` piezas): pasar IDs de un vocabulario propio (como el WordPiece 10k de P6) indexaría palabras aleatorias y colapsaría el modelo.
- **Los 3 tensores de entrada y salida:**
  - `input_ids`: IDs WordPiece (`[CLS] ... [SEP] ... [SEP]`, `torch.long`).
  - `attention_mask`: **`1` = token real, `0` = `[PAD]`** (¡opuesto al `key_padding_mask` de PyTorch!).
  - `token_type_ids`: `0` para premisa + primer `[SEP]`, `1` para hipótesis + segundo `[SEP]` (usado en P6 SNLI; innecesario para frases sueltas en P7 PubMed).
  - Salida: `salida = modelo_bert(..., output_attentions=True)` → `salida.logits` `(N, C)` y `salida.attentions` (tupla de 4 tensores `(N, cabezas, T, T)`).
- **¿Por qué `attn_implementation="eager"` en P7?** Las implementaciones rápidas por defecto (`sdpa`/FlashAttention) **no materializan** la matriz $T \times T$ de atención; sin `"eager"`, `output_attentions=True` falla o devuelve `None`.
- **Alineación por palabra (`codificado.word_ids(0)` en P7):** mapea cada subpalabra WordPiece (`##`) al índice de su palabra original para sumar sus pesos de atención y comparar BERT contra LIME en la misma unidad.

---

## 10. Simulador de preguntas relámpago del profe (15 preguntas de 100 o 0)

1. **¿Por qué tu `forward()` NO tiene `Softmax` ni `Sigmoid` al final?**
   Porque `nn.CrossEntropyLoss` y `nn.BCEWithLogitsLoss` esperan **logits** crudos y aplican `LogSoftmax`/`Sigmoid` internamente con mayor estabilidad numérica; ponerlos antes crea un bug silencioso de doble activación que hunde la accuracy.
2. **¿Qué pasa si borras `optimizador.zero_grad()` del bucle de entrenamiento?**
   PyTorch acumula gradientes (`+=`) en cada `.backward()`, así que los gradientes de todos los lotes previos se suman sin limpiarse y los pasos se vuelven erráticos o explotan.
3. **Si ya llamaste `modelo.eval()`, ¿para qué sirve `with torch.no_grad():`?**
   No hacen lo mismo: `eval()` apaga `Dropout` y congela las estadísticas de `BatchNorm`, mientras `no_grad()` apaga `autograd` para no construir el grafo de derivadas y ahorrar RAM y tiempo.
4. **¿Por qué usaste `transpose(0, 3, 1, 2)` en CIFAR-10/SVHN y no `reshape(-1, 3, 32, 32)`?**
   `transpose` mueve el eje de canales a la posición `1` (NCHW) conservando la geometría `(H, W)` de cada canal; `reshape` reempaqueta bytes consecutivos sin reordenar ejes y destruye la imagen sin lanzar error.
5. **¿Por qué llamas `modelo(x)` en vez de `modelo.forward(x)`?**
   `modelo(x)` invoca `nn.Module.__call__`, que ejecuta los *hooks* registrados (`register_forward_hook`, etc.) antes y después de `forward(x)`; llamar `forward()` directo se los salta.
6. **¿Por qué `nn.CrossEntropyLoss` falla si le pasas etiquetas `float32` o *one-hot*?**
   Exige índices de clase enteros `0..C-1` en tipo **`torch.long` (`int64`)** (en P7 ECG5000 además restamos `1` a `1..5`) porque indexa directamente la clase correcta en `LogSoftmax`.
7. **¿Por qué hiciste `copy.deepcopy(modelo.state_dict())` en Early Stopping en vez de `mejores = modelo.state_dict()`?**
   `state_dict()` devuelve referencias a los tensores internos del modelo; sin `deepcopy`, el siguiente `optimizador.step()` los sobreescribe *in-place* y pierdes los mejores pesos.
8. **En P4 `RedCNN`, ¿qué se rompe si cambias `padding=1` por `padding=0` en las 3 `Conv2d`?**
   Tras 3 bloques (`32→30→15→13→6→4→2`) el mapa queda `2×2` (`512` valores) y `nn.Linear(128 * 4 * 4, 128)` lanza `RuntimeError: mat1 and mat2 shapes cannot be multiplied`.
9. **¿Qué pasa si quitas `batch_first=True` en `nn.LSTM` o `nn.MultiheadAttention`?**
   PyTorch asume formato `(pasos, lote, features)` en lugar de `(lote, pasos, features)`, interpretando el tamaño del lote como longitud temporal y corrompiendo las dimensiones o el aprendizaje.
10. **¿Por qué `clip_grad_norm_` va después de `backward()` y antes de `step()` (y tras `unscale_` en AMP)?**
    Antes de `backward()` no existen gradientes que recortar; después de `step()` los pesos ya explotaron; y con AMP hay que desescalar antes para que el umbral `1.0` esté en la escala real.
11. **En P6, ¿por qué pasas `key_padding_mask=~mascara` con virgulilla `~` en `nn.MultiheadAttention`?**
    Porque en PyTorch `True` significa *ignorar posición* (al revés de `tokens != 0` y del `attention_mask` de Hugging Face); quitar `~` hace que el Transformer ignore las palabras reales y atienda solo al `[PAD]`.
12. **¿Por qué en P6 reinicializaste `nn.Embedding` con `std = dimension ** -0.5`?**
    PyTorch inicia `nn.Embedding` con $\sigma = 1$; al multiplicar por $\sqrt{d}=16$ los embeddings quedaban en $\pm 16$ tapando la codificación posicional ($\pm 1$). Con $\sigma = d^{-1/2}$, `emb * √d` queda en $\pm 1$.
13. **¿Por qué en P6 Tatoeba usas `CrossEntropyLoss(ignore_index=0)` pero en SNLI NO?**
    En Tatoeba `0` es el token `[PAD]` y no debe aportar pérdida ni gradientes; en SNLI `0` es la clase válida **`Implicación`** — poner `ignore_index=0` haría que el modelo jamás la aprendiera.
14. **¿Por qué en P7 `gradientes_integrados` envuelves el bucle en `with torch.backends.cudnn.flags(enabled=False):`?**
    Porque cuDNN en GPU prohíbe hacer `backward`/`autograd.grad` sobre una `LSTM` en modo `eval()`; apagar cuDNN en ese bloque evita el `RuntimeError` manteniendo el Dropout desactivado.
15. **¿Por qué cargaste BERT mini en P7 con `attn_implementation="eager"` y entrenaste con `AdamW` + *warmup*?**
    `"eager"` fuerza a calcular y devolver las matrices $T \times T$ cuando pasas `output_attentions=True` (SDPA no las expone); `AdamW` desacopla el *weight decay* y el *warmup* lineal (10 %) protege los pesos preentrenados del olvido catastrófico al inicio.
