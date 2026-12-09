---
titulo: Tutorial desde 0 — PyTorch y Hugging Face (P3–P7)
tags: [referencia, codigo, pytorch, defensa]
categoria: referencia
---

# Tutorial desde 0: PyTorch y Hugging Face (P3–P7)

> **Cómo usar esta guía:** este es un **tutorial desde cero**. No asume que ya sabes qué es un tensor, qué hace `autograd`, por qué existe `zero_grad()` ni cómo funciona un `nn.Module`. Empieza explicando PyTorch con un ejemplo de 5 líneas con números chiquititos, luego recorre cada pieza que usas en **P3–P7** (`RedDNN`, `RedCNN`, `RedRecurrente`, `Seq2SeqTorch`, `TransformerTorch`, `BiLSTMTorch`, `BertClasificador`, `CNNCifar`, `BiLSTMAtencion`, XAI y BERT mini), y termina con un **⚡ Resumen exprés de 2 minutos**.
> **¿Ya la leíste?** Salta directo al [[#⚡ Resumen exprés (chuleta de 2 minutos antes de entrar)]].

---

## Capítulo 0 — ¿Qué es PyTorch? (tensores + `autograd` en 5 líneas)

Si **Keras** es un **auto automático** (`.fit()` hace todo solo), **PyTorch** es un **auto con caja manual**: tú ves y controlas cada pieza. Por eso es el estándar mundial en investigación, Transformers y Explicabilidad (P6–P7).

Todo PyTorch descansa sobre **una sola idea**: el **`torch.Tensor`**.
Un **tensor** es exactamente igual que un array de NumPy, pero con **dos superpoderes**:
1. **Puede vivir en la GPU** (`.to("cuda")`) para multiplicar millones de números en paralelo.
2. **Graba todas las cuentas matemáticas que haces con él (`autograd`)** para poder calcular derivadas (gradientes) hacia atrás automáticamente con `.backward()`.

### Ejemplo mínimo desde 0: ver `autograd` y `.grad` con tus propios ojos
Imagina que tienes una sola "perilla" `w = 2.0`, la multiplicas por `3` (`pred = 6.0`) y querías llegar a `10.0`:
```python
import torch

w = torch.tensor(2.0, requires_grad=True)   # requires_grad=True: "graba las cuentas sobre w"
pred = w * 3                                # pred = 6.0
error = (pred - 10.0) ** 2                  # error = (6 - 10)^2 = 16.0

error.backward()                            # PyTorch deriva d(error)/dw automáticamente hacia atrás!
print(w.grad)                               # -> tensor(-24.)  (dice: "sube w para bajar el error!")
```
- **Mira qué pasa si corres `error.backward()` una segunda vez sin limpiar:** `w.grad` pasa de `-24.` a **`-48.`** porque PyTorch **SUMA (`+=`)** los gradientes por defecto (útil para acumular varios lotes chicos en modelos gigantes). **¡Por eso existe `optimizador.zero_grad()` en cada lote!**

---

## Capítulo 1 — Tu primera red (`nn.Module`) y el bucle de 5 pasos

### 1.1. Anatomía de `nn.Module`: el plano (`__init__`) + la receta (`forward`)
En PyTorch toda red es una clase que hereda de `nn.Module`:
- **`__init__`**: compras y registras las piezas que tienen pesos (si no las pones en `self.`, PyTorch no sabe que existen).
- **`forward`**: defines la receta paso a paso cuando entra un lote `x`.

```python
import torch.nn as nn

class RedDNN(nn.Module):                      # 1. Heredar de nn.Module ("red oficial de PyTorch")
    def __init__(self, tasa_dropout):
        super().__init__()                    # 2. OBLIGATORIO: arranca la libreta interna de nn.Module
        self.oculta1 = nn.Linear(784, 256)    # 3. Capas con pesos registradas automáticamente
        self.relu = nn.ReLU()                 #    Sin pesos: puedes reutilizar la misma instancia
        self.dropout = nn.Dropout(tasa_dropout)
        self.salida = nn.Linear(256, 10)
        # self.register_buffer("pos", tensor) #    Tensor fijo (sin gradiente) que viaja con .to(gpu)

    def forward(self, x):                     # 4. Flujo de datos
        x = self.dropout(self.relu(self.oculta1(x)))
        return self.salida(x)                 #    Siempre LOGITS crudos (SIN Softmax!)
```
- **¿Por qué heredar de `nn.Module`?** Porque registra todo automáticamente para que funcionen `modelo.parameters()`, `modelo.state_dict()`, `modelo.to(dispositivo)`, `modelo.train()`/`eval()` y `sum(p.numel() for p in modelo.parameters())`.
- **Dos errores típicos dentro de `__init__`:**
  1. Olvidar `super().__init__()` → `AttributeError` en la primera capa.
  2. Guardar capas en una `list` normal de Python (`self.capas = [...]`) → el optimizador **no ve sus pesos**; usa siempre `nn.ModuleList(...)`.
- **¿Por qué llamas `modelo(x)` y NO `modelo.forward(x)`?** `modelo(x)` pasa por `nn.Module.__call__`, que dispara todos los *hooks* registrados antes y después de `forward(x)`.

### 1.2. Los 5 pasos del bucle de entrenamiento (analogía de lanzar dardos)
No memorices el orden; piensa en aprender a tirar dardos:
1. **`optimizador.zero_grad()`** → borras la nota del tiro anterior (si no, los gradientes se suman `+=` y diverge).
2. **`logits = modelo(X_lote)`** → lanzas el dardo (*forward pass*, saca puntajes crudos).
3. **`perdida = funcion_perdida(logits, y_lote)`** → mides qué tan lejos caíste del centro.
4. **`perdida.backward()`** → averiguas qué peso tuvo la culpa y hacia dónde moverlo (llena `.grad`).
   - *(En P5–P7 secuencias: `torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)` frena volantazos si el gradiente salió gigante — siempre entre `backward()` y `step()`!)*
5. **`optimizador.step()`** → mueves las perillas (pesos) un poquito usando `.grad`.

```python
modelo.train()                                          # prende Dropout y stats móviles de BatchNorm
for X_lote, y_lote in cargador:
    optimizador.zero_grad()                             # 1. Limpia gradientes viejos
    logits = modelo(X_lote)                             # 2. Forward (logits crudos)
    perdida = funcion_perdida(logits, y_lote)           # 3. Calcula error escalar
    perdida.backward()                                  # 4. Backpropagation (.grad)
    torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)  # (P5–P7) Recorte L2
    optimizador.step()                                  # 5. Actualiza los pesos
```
- **Qué se rompe si tocas el orden:**
  - Borrar `zero_grad()` → gradientes acumulados, entrenamiento inestable/diverge.
  - Poner `zero_grad()` entre `backward()` y `step()` → borras las correcciones justo antes de aplicarlas (`step()` mueve `0`, no aprende).
  - Borrar `backward()` o `step()` → pesos congelados, accuracy al azar.
  - Poner `clip_grad_norm_` antes de `backward()` (recorta ceros) o después de `step()` (tarde, ya explotó).

---

## Capítulo 2 — Tensores, tipos (`dtype`), NCHW y dispositivos

### 2.1. Crear tensores desde NumPy (¿copia o comparte memoria?)
| Función | ¿Copia RAM? | Cuándo la usas en P3–P7 |
|---|---|---|
| `torch.tensor(arr)` | **Sí, siempre copia** | Constantes chicas (`codificacion_posicional` en P6, vector `weight` en P5/P7). |
| `torch.from_numpy(arr)` | **No** (comparte RAM CPU) | P3–P4 al armar `TensorDataset` y lotes `X_nchw` grandes sin duplicar RAM. |
| `torch.as_tensor(arr, dtype=...)` | Solo si cambia `dtype`/dispositivo | P6–P7 (`entrenar_pytorch`, `grad_cam`, `gradientes_integrados`): acepta NumPy o tensor. |

### 2.2. Reglas de `dtype`, `.to(dispositivo)` y extracción
- **Entradas continuas y pesos → `torch.float32`:** NumPy produce `float64` al dividir si no haces `.astype("float32")`, y PyTorch falla (`expected Float but found Double`).
- **Etiquetas de `CrossEntropyLoss` e IDs de `nn.Embedding` → `torch.long` (`int64`):** están indexando filas/clases (`0..C-1`). *(En P7 ECG5000 restamos `1` a `1..5 → 0..4` o da `IndexError`.)*
- **Etiquetas de `BCEWithLogitsLoss` y `MSELoss` → `torch.float32`** (P5 IMDB y Jena).
- **Todo en la misma mesa (`.to(dispositivo)`):** modelo, entradas, etiquetas y vector `weight` deben vivir todos en `"cuda"` o todos en `"cpu"`. *(En tensores devuelve copia nueva `x = x.to(d)`; en `nn.Module` muta en el lugar.)*
- **Sacar datos fuera de PyTorch:**
  - `.item()` → saca 1 número nativo de Python (`float`/`int`) y **suelta el grafo de autograd** (sin `.item()` en `perdida.item() * len(y)`, acumularías grafos en RAM hasta llenar la memoria).
  - `.detach().cpu().numpy()` → corta derivadas → baja de GPU → convierte a NumPy (P6 atención, P7 `grad_cam`).
- **Formas:** `.view(...)` exige memoria contigua; `.reshape(...)` es más seguro (copia solo si hace falta). `.permute(...)` reordena ejes como `np.transpose`. `.unsqueeze(d)` agrega eje `1`; `.squeeze(d)` quita eje `1` (`salida.squeeze(1)` en P5; `x.unsqueeze(-1)` en P7 ECG).

### 2.3. Imágenes en NCHW `(N, C, H, W)` vs Keras NHWC `(N, H, W, C)`
PyTorch exige canales en el eje `1` (`(N, 3, 32, 32)` en CIFAR-10). Conversión correcta (P4 Celda 34, P7 Celda 12):
```python
X_nchw = np.ascontiguousarray(X_nhwc.transpose(0, 3, 1, 2))
```
**Trampa mortal:** usar `.reshape(-1, 3, 32, 32)` **no da error**, pero rebana píxeles RGB secuencialmente destruyendo la foto. Pasar NHWC directo a `Conv2d(3, 32, ...)` falla: `expected input[...] to have 3 channels, but got 32 channels instead`.

---

## Capítulo 3 — Catálogo de capas reales de P3–P7 (entendiendo cada pieza)

| Capa | Qué hace y forma (`Entrada → Salida`) | Dónde la usas | Trampa clave |
|---|---|---|---|
| `nn.Linear(in, out)` | Capa densa clásica · `(..., in) → (..., out)` | P3–P7 | Tú calculas `in` a mano (`128 * 4 * 4` en P4); si cambia `padding`/`pool` falla con `mat1 and mat2 shapes cannot be multiplied`. |
| `nn.ReLU()` | Aplasta negativos a `0` (sin pesos, reutilizable). | P3–P7 | — |
| `nn.Dropout(p)` | Apaga `%` neuronas entrenando. | P3 (`0.3`), P4 (`0.25/0.5`), P5 (`0.3`), P6 (`0.1/0.3`), P7 (`0.3`) | Si olvidas `modelo.eval()`, sigue prendido en prueba. |
| `nn.Sequential(...)` | Tubo recto 1 entrada → 1 salida. | P7 (`bloque_convolucional`, `MLPCifar`) | No sirve si hay ramificaciones o salidas múltiples. |
| `nn.Conv2d(C_in, C_out, K, stride=1, padding=0)` | Desliza lupas `K×K` · `(N, C_in, H, W) → (N, C_out, H', W')` | P4 (`3→32→64→128`, `K=3, P=1`), P7 (`CNNCifar`) | Exige **NCHW**. Para `"same"` con $S=1$, pon `padding=(K-1)//2` (`1` para `K=3`, `2` para `K=5`). |
| `nn.MaxPool2d(K, stride=None)` | Máximo por bloque (`0` pesos) · `H, W → H/K, W/K` | P4, P7 | Por defecto `stride = K`. |
| `nn.BatchNorm2d(C)` | Recalibra cada canal tras `Conv2d` (antes de `ReLU`). | P7 (`CNNCifar`) | Sin `modelo.eval()`, usa media del lote de prueba (con lote=1 se corrompe). |
| `nn.AdaptiveAvgPool2d(1)` / GAP | Promedia cada mapa `H×W` a 1 número (`(N, C, H, W) → (N, C)`). | P7 (`CNNCifar`: `mapas.mean(dim=(2, 3))`) | Reemplaza `Flatten`+densa gigante, recorta 6× pesos y alinea cada canal con Grad-CAM. |
| `nn.Embedding(V, d, padding_idx=None)` | Diccionario ID entero (`long`) → vector denso `(N, T, d)`. | P5 IMDB (`20k, 64`), P6 (`8k/10k, 256` + segmentos `2, 256`) | **Bug real P6:** inicia con $\mathcal{N}(0, 1)$; al multiplicar por $\sqrt{d}=16$ tapa la codificación posicional ($\pm 1$). Fix: `nn.init.normal_(self.embedding.weight, 0.0, d ** -0.5)`. |
| `nn.RNN` / `nn.GRU` / `nn.LSTM` | Recurrentes (`input_size, hidden_size, batch_first=True, bidirectional=False`). | P5, P6 (`Seq2SeqTorch`, `BiLSTMTorch`), P7 (`BiLSTMAtencion`) | **Siempre `batch_first=True`** (si no espera `(T, N, F)`). `LSTM` devuelve `(salidas, (h_n, c_n))` (tupla anidada!). Con `bidirectional=True`, salida es `2 * hidden` y unes `torch.cat([h_n[0], h_n[1]], dim=1)`. |
| `nn.MultiheadAttention(d, heads, batch_first=True)` | Auto-atención / atención cruzada multi-cabeza (`Q, K, V`). | P6 (`BloqueCodificadorTorch`, `BloqueDecodificadorTorch`) | `d % heads == 0` obligatorio. **`key_padding_mask=True` = IGNORAR** (usa `~mascara`!). **`attn_mask` causal** con `torch.triu(..., diagonal=1)` (`True` = futuro prohibido). |
| `nn.LayerNorm(d)` | Estabiliza cada token en Transformers. | P6 | **Pre-LN** (`x + drop(sub(ln(x)))` + `LayerNorm` final) es más estable que Post-LN (2017) sin warmup delicado. |

### Cómo deducir el tamaño de salida de `Conv2d` / `MaxPool2d` (sin memorizar)
Una regla de tamaño $K$ sobre una mesa con bordes $H_{\text{in}} + 2P$ avanzando de a $S$ cabe $H_{\text{out}} = \lfloor \frac{H_{\text{in}} - K + 2P}{S} \rfloor + 1$ veces:
- `K=3, P=1, S=1` → tamaño igual (`32 → 32`); `MaxPool2d(2)` → divide entre 2 (`32 → 16 → 8 → 4` → `Flatten = 128 * 4 * 4 = 2048`).
- Si cambias a `padding=0` (`valid`): `32 → 30 → 15 → 13 → 6 → 4 → 2` → hay que actualizar `nn.Linear(128 * 2 * 2, 128)`.

### Empaquetar secuencias con post-padding (P6 `Seq2SeqTorch` y `BiLSTMTorch`)
En P5 pusiste ceros al principio (*pre-padding*), así que la RNN acababa en palabra real (`[:, -1, :]`). En P6 los ceros van al final (*post-padding*): para que la GRU/LSTM **frene justo en la última palabra real** sin leer ceros, empaquetas:
```python
largos = (tokens != 0).sum(dim=1).cpu()   # longitudes reales (PyTorch exige este vector en CPU)
empaquetado = nn.utils.rnn.pack_padded_sequence(emb, largos, batch_first=True, enforce_sorted=False)
estados, ultimo_estado = self.codificador(empaquetado)
estados, _ = nn.utils.rnn.pad_packed_sequence(estados, batch_first=True, total_length=tokens.shape[1])
```

---

## Capítulo 4 — Lotes (`DataLoader` vs slicing manual)

- **Forma 1 (`TensorDataset` + `DataLoader`, P3 y P4):** repartidor estándar con `shuffle=True` + `generator=torch.Generator().manual_seed(SEMILLA)` en train; `shuffle=False, batch_size=1000` en val/test.
- **Forma 2 (slicing manual + recorte dinámico, P5–P7):** cuando el dataset cabe en RAM/VRAM, cortar tensores en bloques evita el overhead de Python muestra a muestra (2.5–19× más rápido en Colab T4 en P5) y en P6–P7 permite recortar `[PAD]` al largo real de cada lote (`lote = [t[:, :largo] for t in lote]`, ahorra 2–3× en CPU con resultado exacto).
- **Inferencia por lotes (`predecir_pytorch`, P4):** en SVHN (`26 032` fotos), pasar todo junto crea ~3.4 GB solo en `conv1`; se itera de `1000` en `1000` dentro de `torch.no_grad()`.

---

## Capítulo 5 — `eval()` vs `no_grad()`, logits, pérdidas, `AdamW` y AMP

### 5.1. Dos interruptores distintos en evaluación
- **`modelo.train()`:** prende `Dropout` y actualiza medias móviles de `BatchNorm` (si lo olvidas, desde época 2 entrenas con Dropout apagado!).
- **`modelo.eval()`:** apaga `Dropout` y congela `BatchNorm` (si lo olvidas, métricas más bajas y aleatorias en prueba).
- **`with torch.no_grad():`:** apaga `autograd` para no guardar derivadas (ahorra RAM y tiempo). En validación/prueba van **los dos**.

### 5.2. Pérdidas fusionadas (por qué NO va `Softmax`/`Sigmoid` en `forward`)
Un **logit** es el puntaje crudo antes de probabilidades. PyTorch pide logits crudos porque sus pérdidas fusionan la conversión por estabilidad numérica:
- **`nn.CrossEntropyLoss(ignore_index=..., weight=...)`:** `pred` logits `(N, C)` `float32`, `target` enteros `0..C-1` `torch.long`. Poner `Softmax` antes causa **doble softmax silencioso**. En P6 Tatoeba usa `ignore_index=0` (`[PAD]`); en SNLI **NO** porque `0 = Implicación`. En P5 val se mide **sin `weight`** para paridad con Keras.
- **`nn.BCEWithLogitsLoss()`:** `pred` logits `(N,)` `float32` (`salida.squeeze(1)`), `target` `0.0/1.0` `float32` (P5 IMDB). En inferencia sí llamas `torch.sigmoid(logits)`.
- **`nn.MSELoss()` / `nn.L1Loss()`:** P5 Jena (`salida.squeeze(1)` obligatorio para no crear broadcasting `(N, N)`).

### 5.3. Optimizadores, warmup y precisión mixta AMP (P6–P7)
- **`Adam` (`lr=1e-3`, `5e-4` en Transformer desde cero P6)** vs **`AdamW` (`lr=1e-4, weight_decay=0.01`, BERT P6–P7):** `AdamW` desacopla la regularización L2 del denominador adaptativo (estándar obligatorio en Transformers).
- **`get_linear_schedule_with_warmup(..., int(0.1 * pasos_totales), pasos_totales)`:** sube `lr` suavemente de `0 → 1e-4` en el primer 10 % de pasos para que la cabeza aleatoria nueva no borre los pesos preentrenados (**olvido catastrófico**), y decae a `0`. `programador.step()` va **en cada lote**.
- **AMP en GPU (P6 `entrenar_bert`):** `torch.autocast("cuda", dtype=torch.float16)` + `GradScaler` (`scale(perdida).backward()` → `unscale_(optimizador)` → `clip_grad_norm_` → `scaler.step` → `scaler.update`); en CPU `enabled=False` lo desactiva solo.

---

## Capítulo 6 — Early Stopping (`deepcopy`) y guardado `.pt`

```python
# Early Stopping correcto (P5, P6, P7)
if val_loss < mejor_perdida:
    mejor_perdida = val_loss
    mejores_pesos = copy.deepcopy(modelo.state_dict())  # ¡Fotocopia real! Sin deepcopy, step() los pisa encima
    epocas_sin_mejora = 0
...
modelo.load_state_dict(mejores_pesos)

# Guardar y cargar solo pesos (.pt es seguro y portable; no usa pickle de la clase)
torch.save(modelo.state_dict(), "salidas/modelo.pt")

modelo = RedCNN(DROPOUT_CONV, DROPOUT_DENSA).to(dispositivo)
modelo.load_state_dict(torch.load("salidas/modelo.pt", map_location=dispositivo, weights_only=True))
modelo.eval()
```
- `map_location=dispositivo`: permite abrir en CPU local un `.pt` entrenado en GPU (Colab).
- `weights_only=True`: seguridad contra ejecución de código en `pickle`.

---

## Capítulo 7 — Autograd para XAI (P7) y Hugging Face BERT (P6–P7)

### 7.1. Usar derivadas para explicar en vez de entrenar (P7)
- **`tensor.requires_grad_(True)`:** activa gradientes sobre la **entrada** (saliency maps / Gradientes Integrados).
- **`torch.autograd.grad(puntajes.sum(), objetivo)[0]`:** calcula $\partial \text{puntajes}/\partial \text{objetivo}$ limpio sin ensuciar `.grad` de los pesos (usado en `grad_cam` sobre mapas `(N, 128, 8, 8)` y en `gradientes_integrados` sobre 64 puntos interpolados).
- **Hooks en modelos de terceros (ej. ResNet sin editar `forward`):** `register_forward_hook` + `register_full_backward_hook`, y **siempre llamar `.remove()`** al final o fugan RAM.
- **Truco cuDNN (P7 Celda 39):** `with torch.backends.cudnn.flags(enabled=False):` evita que cuDNN en GPU lance error al derivar una LSTM en `eval()` (manteniendo el Dropout apagado).

### 7.2. Hugging Face `transformers` (BERT mini `google/bert_uncased_L-4_H-256_A-4`)
```python
tokenizador = AutoTokenizer.from_pretrained(NOMBRE_BERT)    # OBLIGATORIO usar SU vocabulario de 30 522 piezas
modelo_bert = AutoModelForSequenceClassification.from_pretrained(
    NOMBRE_BERT, num_labels=5, attn_implementation="eager"  # P7: eager materializa matrices T×T para output_attentions=True
)
```
- Avisos `UNEXPECTED` (`cls.predictions.*`) y `MISSING` (`classifier.*`) son **normales** (se reemplaza la cabeza de preentrenamiento por una cabeza nueva).
- 3 tensores de entrada: `input_ids` (`long`), `attention_mask` (**`1` = real, `0` = `[PAD]`**, opuesto a PyTorch!), `token_type_ids` (`0` premisa, `1` hipótesis en P6 SNLI).
- `codificado.word_ids(0)` (P7): agrupa subpalabras `##` de vuelta a su palabra original para comparar BERT contra LIME.

---

## Capítulo 8 — Simulador de 15 preguntas relámpago

1. **Sin `Softmax`/`Sigmoid` en `forward()`:** `CrossEntropyLoss`/`BCEWithLogitsLoss` ya los aplican internamente; ponerlos antes crea doble activación silenciosa.
2. **Borrar `optimizador.zero_grad()`:** acumula gradientes (`+=`) lote tras lote y diverge.
3. **`modelo.eval()` vs `with torch.no_grad():`:** `eval()` apaga Dropout y congela BatchNorm; `no_grad()` apaga autograd (ahorra RAM/tiempo). Van ambos.
4. **`transpose(0, 3, 1, 2)` vs `reshape(-1, 3, 32, 32)`:** `transpose` mueve canales respetando píxeles RGB; `reshape` revuelve bytes y destruye la imagen sin error.
5. **`modelo(x)` vs `modelo.forward(x)`:** `modelo(x)` pasa por `__call__` y dispara *hooks*; `forward()` directo se los salta.
6. **`CrossEntropyLoss` con `float32` o one-hot:** exige índices enteros `0..C-1` en `torch.long` (`int64`).
7. **`copy.deepcopy(modelo.state_dict())` en Early Stopping:** sin `deepcopy`, `step()` sobrescribe los tensores referenciados y pierdes la mejor época.
8. **`padding=1 → 0` en P4 `RedCNN`:** el mapa cae a `2×2` (`512`) y `nn.Linear(128 * 4 * 4, 128)` lanza `RuntimeError`.
9. **Quitar `batch_first=True` en LSTM/Atención:** PyTorch espera `(pasos, lote, features)` y mezcla muestras con tiempo.
10. **Posición de `clip_grad_norm_`:** siempre entre `backward()` y `step()` (y tras `unscale_` en AMP).
11. **`key_padding_mask=~mascara` en P6:** en PyTorch `True` = ignorar (opuesto a `tokens != 0` y HF); quitar `~` atiende solo al `[PAD]`.
12. **Reinicializar `nn.Embedding` con `std = d ** -0.5` en P6:** evita que `emb * √256` (±16) tape la señal posicional (±1).
13. **`ignore_index=0` en Tatoeba sí y en SNLI no:** en Tatoeba `0` es `[PAD]`; en SNLI `0` es la clase válida `Implicación`.
14. **`cudnn.flags(enabled=False)` en P7 IG:** cuDNN en GPU prohíbe derivar LSTM en `eval()`; apagarlo evita el error manteniendo Dropout apagado.
15. **`attn_implementation="eager"` + `AdamW` + warmup en BERT:** `eager` expone matrices `T×T` (SDPA no); `AdamW` desacopla L2 y warmup 10 % evita olvido catastrófico.

---

## ⚡ Resumen exprés (chuleta de 2 minutos antes de entrar)

- **Núcleo:** tensor = NumPy + GPU (`.to(d)`) + derivadas (`autograd`). Red = `class M(nn.Module)` con `super().__init__()` + `forward(x)` devolviendo **logits crudos**.
- **Los 5 pasos:** `zero_grad()` → `logits = modelo(x)` → `loss(logits, y)` → `loss.backward()` → *(opcional `clip_grad_norm_`)* → `optimizador.step()`.
- **Evaluar:** siempre **`modelo.eval()` + `with torch.no_grad():`**. Volver a entrenar: **`modelo.train()`**.
- **Ejes y tipos:** fotos en **NCHW** (`transpose(0, 3, 1, 2)` + `ascontiguousarray`); entradas `float32`; etiquetas `CrossEntropyLoss` e IDs `Embedding` en **`torch.long` (`int64`)**; `batch_first=True` en RNN/Atención; `salida.squeeze(1)` en binaria/regresión.
- **Máscaras opuestas:** PyTorch `key_padding_mask` usa **`True` = ignorar** (`~mascara`); Hugging Face `attention_mask` usa **`1` = real**. Causal = `torch.triu(..., diagonal=1)`.
- **Seguridad y extracción:** `copy.deepcopy(modelo.state_dict())` en Early Stopping; `.item()` para pérdidas; `.detach().cpu().numpy()` para sacar tensores; cargar `.pt` con `map_location=dispositivo, weights_only=True`.
- **XAI y BERT:** `torch.autograd.grad(...)` + `cudnn.flags(enabled=False)` en LSTM; hooks siempre con `.remove()`; BERT con `attn_implementation="eager"`, `AdamW(lr=1e-4)` y `warmup` 10 % por lote.
