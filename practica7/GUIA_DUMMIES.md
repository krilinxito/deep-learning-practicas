---
titulo: Guía para dummies — Práctica 7
tags: [practica, guia]
categoria: practica
practica: practica7
conceptos: [explicabilidad, grad-cam, gradientes-integrados, attention-rollout, lime, shap, tf-idf, arbol-de-decision, random-forest, xgboost, sesgo-y-equidad, roc-auc, batch-normalization, clasificacion, desbalance-de-clases, pesos-de-clase, train-test-split, conjunto-de-validacion, fuga-de-informacion, sobreajuste, metricas-de-clasificacion, matriz-de-confusion, correlacion-de-pearson, valores-faltantes, one-hot-encoding, estandarizacion-z-score, column-transformer, imagenes-como-datos, orden-de-ejes-nchw-nhwc, aumento-de-datos, series-de-tiempo, tokenizacion-subword, padding-de-secuencias, mascaras-de-atencion, mlp, cnn, convolucion, mapa-de-caracteristicas, max-pooling, lstm, rnn-bidireccional, mecanismo-de-atencion, auto-atencion, transformer, layer-norm-y-residuales, fine-tuning, transfer-learning, dropout, early-stopping, optimizador-adam, funcion-de-perdida, epocas-y-lotes, curvas-de-aprendizaje, pytorch, funciones-de-activacion]
---

# Guía para dummies — Práctica 7: Explicabilidad de la IA (XAI) en 4 dominios

> Acompaña al notebook `practica7_explicabilidad.ipynb` y se complementa con la [[practica7/GUIA_CODIGO|Guía línea por línea del código de la Práctica 7]] (si necesitas defender cualquier celda o línea en detalle). Sigue el orden del notebook. Los conceptos enlazados [[explicabilidad|así]] tienen su nota en `../conceptos/`. Lo ya explicado en prácticas anteriores (bucle de PyTorch, CNN, BiLSTM, BERT, one-hot, *early stopping*) se enlaza y no se repite.

---

## 0. Antes de empezar

### ¿Qué pide la práctica, en cristiano?
Hasta la [[practica6/GUIA_DUMMIES|Práctica 6]] nos preocupaba que los modelos **acertaran** lo más posible. En la Práctica 7 el foco cambia: **acertar no alcanza**. En medicina, banca o justicia hay que poder responder **por qué** el modelo decidió algo y comprobar que no hizo trampa usando un **atajo** (el cielo azul para reconocer un avión, la posición de la frase sin leerla, o el sexo de una persona).

La práctica exige:
1. Trabajar **4 dominios distintos**: visión por computadora, series temporales médicas, texto biomédico y datos tabulares.
2. En cada dominio, comparar modelos simples / interpretables con una “caja negra” más potente, e incorporar o aplicar técnicas de **[[explicabilidad]] (XAI)** acordes al dominio.
3. Evaluar con métricas uniformes: **accuracy**, **F1 macro** ([[metricas-de-clasificacion]]) y **[[roc-auc]]** (BLEU no aplica porque no hay traducción).
4. **No creerse los dibujos bonitos a ciegas:** medir si las explicaciones son **fieles** con una misma **prueba de borrado** en los 4 dominios, auditar errores críticos y medir **[[sesgo-y-equidad]]**.
5. **Entrega:** notebook ejecutado + informe de 2–3 páginas con el enlace del notebook, análisis transversal entre dominios, errores/sesgos y justificación en decisiones críticas.

### Los 11 modelos en 4 dominios
| Dominio | Dataset | Modelos (base → principal) | Explicabilidad y auditoría |
|---|---|---|---|
| **A. Visión** | CIFAR-10 (60 000 fotos, 10 clases) | MLP → **CNN** (BatchNorm + GAP) | **[[grad-cam|Grad-CAM]]**, mapa de gradientes, prueba de “tapar el centro / borde” |
| **B. Series** | ECG5000 (5 000 latidos, 5 clases) | Reg. logística, Random Forest → **BiLSTM + atención** | **[[gradientes-integrados|Gradientes integrados]]**, oclusión, pesos de atención, 3 falsos normales |
| **C. Texto** | PubMed 20k RCT (240 k frases, 5 secciones) | Solo-posición, TF-IDF + Reg. logística → **BERT mini** | Atención `[CLS]`, ***[[attention-rollout|Attention rollout]]***, **[[lime|LIME]]** |
| **D. Tabular** | Adult Census Income (48 842 personas) | Árbol prof. 4, Reg. logística, Random Forest → **XGBoost** | Árbol dibujado, **[[shap|SHAP]]**, **[[lime|LIME]]**, contrafactual de sexo, equidad y XGBoost “ciego” |

### Archivos
| Archivo | Qué es |
|---|---|
| `PRACTICA7.docx` | Enunciado |
| `practica7_explicabilidad.ipynb` | Notebook final ejecutado, con todas las salidas, gráficas y lecturas |
| `salidas/` | Los 4 modelos PyTorch (`.pt`), sus historiales (`.csv`), 12 figuras (`.png`), `resultados_prueba.csv` y `fidelidad_explicaciones.csv` |
| `datos/` | CIFAR-10, `ECG5000.zip`, archivos de PubMed 20k RCT y `adult.zip` (BERT queda en el caché de Hugging Face) |
| `requirements.txt` | Versiones exactas del entorno (`.venv`) |
| `GUIA_DUMMIES.md` | Esta guía conceptual y de resultados |
| `GUIA_CODIGO.md` | [[practica7/GUIA_CODIGO|Guía línea por línea]] de las 48 celdas de código |

### Cómo se ejecutó (CPU local, 56.69 min)
El notebook está preparado para detectar GPU automáticamente (`dispositivo = "cuda"`), pero la corrida final completa se ejecutó en **CPU local (12 hilos)** con `MODO_PRUEBA = False` en **56.69 minutos** totales:
- **Reanudación automática:** igual que en la P6, las 4 redes PyTorch (MLP, CNN, BiLSTM, BERT mini) se guardan en `salidas/modelo_*.pt` + `historial_*.csv`. Si ya existen, al re-ejecutar se cargan directo sin reentrenar.
- **Modo rápido de depuración:** `PRACTICA7_PRUEBA=1` recorta datos, épocas y muestras de fidelidad para probar el flujo completo en pocos minutos antes de lanzar la corrida real.
- **Detalle de BERT en CPU:** con GPU entrena con las 180 040 frases de PubMed; en CPU usa una submuestra estratificada de **60 000 frases** (y evalúa sobre las 30 135 de prueba completas).

Para reproducirlo:
```bash
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
```
*(Con GPU NVIDIA, cambiar `/whl/cpu` por `/whl/cu126`.)*

| Etapa | Tiempo real (CPU 12 hilos) |
|---|---|
| CIFAR-10: MLP (19 épocas) / CNN (19 épocas) | 1.33 min / 19.91 min |
| ECG5000: RegLog + RF / BiLSTM + atención (25 épocas) | ~1.4 s / 4.25 min |
| PubMed RCT: TF-IDF + RegLog / BERT mini (2 épocas, 60 k frases) | 0.99 min / 24.80 min |
| Adult: RegLog + Árbol + RF + XGBoost | ~2.3 s en total |
| Explicabilidad + pruebas de fidelidad (4 dominios) + figuras | ~5.4 min |
| **Total corrida completa** | **56.69 min** |

---

## 1. Configuración y piezas comunes (secciones 0 y 0.1)

| Pieza | Explicación |
|---|---|
| `MODO_PRUEBA` | Se lee de `PRACTICA7_PRUEBA == "1"`. Recorta épocas y tamaños de muestra para pruebas rápidas |
| `SEMILLA = 42` | Fija `numpy`, `torch` y splits para reproducibilidad |
| `HF_HUB_DISABLE_SYMLINKS_WARNING` | Silencia el aviso inofensivo de caché de Hugging Face en Windows |
| Entorno probado | PyTorch 2.15.0+cpu, torchvision 0.29.2, transformers 5.24.1, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1, LIME 0.2.0.1 |

### 1.1 Piezas comunes (sección 0.1)
Tres funciones que unifican evaluación, entrenamiento y auditoría de explicaciones en todo el notebook:

| Pieza | Qué hace | Por qué importa |
|---|---|---|
| `metricas(y_real, probs)` + `registrar(...)` | Calcula **accuracy**, **F1 macro** y **[[roc-auc|ROC-AUC]]** (binario si hay 2 clases; multiclase *One-vs-Rest* promediado `ovr`/`macro` si hay >2) y guarda la fila en `resultados` | Mismas 3 métricas en los 11 modelos; F1 macro impide que la clase mayoritaria tape a las minoritarias (vital en ECG) |
| `entrenar_pytorch(...)` | Bucle estándar de [[pytorch]]: [[optimizador-adam]], [[early-stopping]] por `val_loss`, soporte opcional para [[pesos-de-clase]], [[aumento-de-datos]] y recorte de gradiente. Guarda/carga `.pt` y `.csv` | Evita repetir 80 líneas de bucle en Visión y Series y permite reanudar sin perder minutos |
| `prueba_de_borrado(...)` | Toma entradas, una importancia por elemento (píxel, instante, palabra, columna) y una función `borrar` que los pone en un valor neutro. Mide la **caída de probabilidad** de la clase predicha al borrar lo más importante vs. borrar la misma cantidad **al azar** (3 repeticiones) | Es el “detector de humo” común a los 4 dominios: si borrar lo que marca la explicación baja mucho más la confianza que borrar al azar, la explicación es **fiel** |

**¿Por qué no basta con mirar un mapa de calor?** Porque nuestro cerebro siempre le encuentra sentido a una mancha roja sobre una foto o a unas palabras subrayadas (sesgo de confirmación). La `prueba_de_borrado` ([[explicabilidad]]) convierte la fidelidad en un número objetivo comparable entre métodos y dominios: el cociente **`veces_mejor_que_azar = caída_explicación / caída_azar`**.

---

## 2. Parte A — Visión por computadora (CIFAR-10)

### A.1 Exploración
- **Dataset:** 50 000 fotos de entrenamiento y 10 000 de prueba, tamaño `32×32×3` (`uint8`, [[imagenes-como-datos]]), **perfectamente balanceado**: 5 000 fotos por clase en entrenamiento y 1 000 en prueba (avión, auto, pájaro, gato, ciervo, perro, rana, caballo, barco, camión).
- **Trampa oculta en el borde:** antes de entrenar nada, medimos el color medio de los bordes de cada clase:
  - `barco` (`B - R = +0.091`) y `avión` (`+0.076`) tienen bordes muy **azulados** (agua y cielo).
  - `ciervo` (`G - B = +0.090`), `rana` (`+0.085`), `pájaro` (`+0.071`) y `caballo` (`+0.067`) tienen bordes **verdosos/terrosos**.
  - Medias globales RGB: `[0.491, 0.482, 0.447]`, desviaciones: `[0.247, 0.243, 0.262]`.
- Esto anticipa un caso clásico de explicabilidad: **¿reconoce la red el objeto o solo el color del fondo?**

### A.2 Preprocesamiento
| Paso | Qué se hace | Por qué |
|---|---|---|
| División | 45 000 train / 5 000 validación (estratificada); los 10 000 oficiales quedan intactos como prueba | Validación controla el [[early-stopping]]; prueba solo se toca al final |
| Escala | `/ 255` + [[estandarizacion-z-score]] por canal con media y desviación de train | Deja media ~0 y desv ~1; además **0 equivale a “gris medio”**, ideal para tapar/borrar píxeles sin meter un color extremo |
| Ejes | `(N, 32, 32, 3)` → `(N, 3, 32, 32)` | PyTorch usa canales primero ([[orden-de-ejes-nchw-nhwc]]) |
| [[aumento-de-datos]] | Solo en entrenamiento y solo para la CNN: volteo horizontal al azar + recorte aleatorio con 4 píxeles de relleno | Reduce [[sobreajuste]] y obliga a la CNN a reconocer el objeto desplazado; un MLP no aprovecha desplazamientos |
| Copia `uint8` | Se guardan las fotos originales sin normalizar | Grad-CAM se calcula con la imagen normalizada, pero se dibuja sobre la original |

### A.3 Los dos modelos → [[mlp]], [[cnn]], [[batch-normalization]]
- **MLP (línea base):** aplana los `32×32×3 = 3 072` números → `Linear(512)` → `Linear(256)` → `Linear(10)` con ReLU y [[dropout]]. Tiene **1 707 274 parámetros**, pero destruye la geometría 2D: no sabe qué píxeles son vecinos.
- **CNN (principal):** 3 bloques de dos convoluciones `3×3` (32, 64 y 128 filtros) con **[[batch-normalization|BatchNorm2d]]** y ReLU, separados por [[max-pooling]] (`32×32 → 16×16 → 8×8`). Al final, en vez de aplanar `128 × 8 × 8 = 8 192` números en una capa densa enorme, aplica **Global Average Pooling (GAP)**: promedia cada mapa de `8×8` en un solo número (`128` valores) y pasa directo a `Linear(128 → 10)`.
  - Tiene solo **289 194 parámetros** (**casi 6× menos que el MLP**).
  - Su método `mapas_y_logits` devuelve los 128 [[mapa-de-caracteristicas|mapas de características]] de `8×8` antes del GAP. Con GAP + una capa lineal, **[[grad-cam|Grad-CAM]] coincide matemáticamente con el CAM original** y cada mapa conserva *dónde* vio cada patrón.

### A.4 Entrenamiento y resultados
Adam (`lr=0.001`), lotes de 128, paciencia 4. Ambos modelos activan *early stopping* en la **época 19**:

| Modelo | Parámetros | Épocas | Tiempo | **Accuracy** | **F1 macro** | **ROC-AUC** |
|---|---|---|---|---|---|---|
| MLP | 1 707 274 | 19 | 1.33 min | 0.5223 | 0.5209 | 0.8913 |
| **CNN (BatchNorm + GAP)** | **289 194** | 19 | 19.91 min | **0.8390** | **0.8407** | **0.9866** |

Con casi 6 veces menos parámetros, la CNN le saca **+31.7 puntos** de accuracy al MLP. Por clase, la CNN brilla en vehículos con siluetas y contextos nítidos (`barco` F1 **0.921**, `auto` **0.918**, `camión` **0.891**) y sufre más con animales peludos parecidos (`gato` F1 **0.688**, `perro` **0.749**).

### A.4.1 Grad-CAM y mapa de gradientes → [[grad-cam]]
Grad-CAM se implementa a mano en 6 líneas aprovechando `mapas_y_logits`:
```python
mapas, logits = modelo.mapas_y_logits(imagenes)
puntajes = logits[torch.arange(len(clases), device=dispositivo), clases]
gradientes = torch.autograd.grad(puntajes.sum(), mapas)[0]        # (N, 128, 8, 8)
pesos = gradientes.mean(dim=(2, 3), keepdim=True)                 # un peso alpha_k por mapa
cam = torch.relu((pesos * mapas).sum(dim=1, keepdim=True))        # solo aporte positivo
cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
```
- **Grad-CAM** (`gradcam_aciertos.png`, `gradcam_errores.png`) produce manchas limpias y coherentes sobre el objeto (en los errores delata cuándo la red miró una parte confusa o el entorno).
- **Mapa de gradientes** (*saliency*): calcula $|\partial y^c / \partial x|$ directo sobre cada píxel de entrada. Tiene resolución `32×32`, pero se ve como estática ruidosa porque los gradientes individuales por píxel oscilan mucho.

### A.4.2 ¿Usa el fondo? Prueba de “tapar el centro” (`cifar_tapar_centro.png`)
Se tapan exactamente **256 píxeles** (un cuarto de la foto, puestos a gris medio `0`) de dos formas: el cuadrado **central `16×16`** (donde suele estar el objeto) vs. un **marco en el borde** de 256 píxeles.

| Clase | Foto completa | Sin borde | **Sin centro** | Lectura |
|---|---|---|---|---|
| `perro` | 0.676 | 0.623 | **0.065** | Depende casi por completo del objeto |
| `ciervo` | 0.834 | 0.669 | **0.089** | Depende del objeto |
| `rana` | 0.859 | 0.690 | **0.135** | Depende del objeto |
| `caballo` | 0.849 | 0.781 | 0.211 | Mayormente objeto |
| `gato` | 0.799 | 0.815 | 0.359 | Objeto + algo de entorno |
| `barco` | 0.914 | 0.743 | **0.563** | Fuerte apoyo en el agua azul |
| `camión` | 0.835 | 0.848 | **0.591** | Usa asfalto / bordes grandes |
| `auto` | 0.981 | 0.976 | **0.665** | Usa contorno / carretera |
| `avión` | 0.850 | 0.741 | **0.719** | El cielo azul casi basta |
| `pájaro` | 0.793 | 0.659 | **0.758** | Sigue acertando 3 de cada 4 sin ver el centro |

Y hay un sesgo extra al tapar el centro: sobre **todas** las 10 000 fotos sin centro, la CNN predice **`pájaro` el 34.4 %** de las veces y **`avión` el 18.6 %** (más de la mitad de las predicciones se van a esas dos clases de cielo/fondo).

### A.4.3 Prueba de borrado: ¿por qué el azar supera a Grad-CAM en 32×32?
En 1 000 fotos de prueba (`p_original = 0.867`), al poner píxeles en gris medio:

| Fracción borrada | Caída **Grad-CAM** | Caída **Gradientes** | Caída **al azar** | Veces mejor que azar |
|---|---|---|---|---|
| 10 % (102 píxeles) | 0.316 | 0.350 | **0.380** | 0.83× / 0.92× |
| 20 % (205 píxeles) | 0.536 | 0.550 | **0.615** | 0.87× / 0.89× |

**¡Hallazgo crítico (no es un bug)!** ¿Por qué borrar píxeles **al azar** hunde más a la CNN que borrar lo que señala Grad-CAM? Por dos razones combinadas:
1. **Artefacto de resolución y ruido fuera de distribución:** en una foto minúscula de `32×32`, borrar 102 o 205 píxeles *salpicados por toda la foto* inyecta ruido de sal y pimienta gris que rompe los filtros convolucionales `3×3` en casi todas las posiciones (algo que la red nunca vio entrenando).
2. **Parche contiguo + fondo útil:** Grad-CAM viene de un mapa `8×8` reescalado, así que tapa **un bloque contiguo** en el centro y deja intactos los bordes/fondo (que, como vimos en A.4.2, ya le bastan a la CNN en clases como pájaro, avión o barco).

Lección de examen: **la prueba de borrado con reemplazo constante no es infalible en imágenes pequeñas**; medir la fidelidad también tiene artefactos que hay que saber diagnosticar.

---

## 3. Parte B — Series temporales médicas (ECG5000)

### B.1 Exploración
- **Dataset:** `ECG5000` (de PhysioNet BIDMC *Congestive Heart Failure*, paciente `chf07`), **5 000 latidos** de **140 instantes** cada uno ([[series-de-tiempo]]), sin valores faltantes y ya estandarizados por latido (media `0.0`, desviación `0.996`). Aquí el valor `0` representa la **línea plana** del ECG.
- **[[desbalance-de-clases]] severo:**
  - `Normal`: 2 919 (58.4 %)
  - `R-on-T`: 1 767 (35.3 %)
  - `SP` (contracción supraventricular prematura): 194 (3.9 %)
  - `PVC` (contracción ventricular prematura): 96 (1.9 %)
  - `UB` (latido no clasificable): **24 (0.5 %)** — ¡solo 24 ejemplos en todo el dataset!

### B.2 Preprocesamiento
- **Re-división estratificada 70 / 15 / 15 %:** la división oficial de UCR deja solo 500 latidos para entrenar (y apenas 2 latidos `UB`). Aquí juntamos los 5 000 latidos y estratificamos en **3 500 train / 750 val / 750 prueba**, garantizando presencia de las 5 clases en los tres conjuntos (`UB`: 17 / 4 / 3; `PVC`: 67 / 14 / 15; `SP`: 136 / 29 / 29).
- **[[pesos-de-clase]] inversos a la frecuencia:** para que la pérdida no ignore los latidos raros pero peligrosos: `Normal: 0.34`, `R-on-T: 0.57`, `SP: 5.15`, `PVC: 10.45`, `UB: 41.18`.
- La BiLSTM recibe cada latido con forma `(N, 140, 1)` (140 pasos temporales, 1 canal).

### B.3 Los tres modelos
- **Regresión logística** (con `class_weight="balanced"`): combinación lineal de los 140 instantes; sus coeficientes ya dicen qué instantes empujan a cada clase.
- **[[random-forest|Random Forest]]** (300 árboles): trata cada instante `t` como una columna independiente (funciona muy bien porque los latidos de ECG5000 ya vienen **alineados** en fase).
- **BiLSTM con atención** (principal, **142 598 parámetros**): [[rnn-bidireccional]] de 2 capas (64 unidades por dirección → 128 dimensiones por instante, [[lstm]]) + capa de [[mecanismo-de-atencion]] que calcula un peso $\alpha_t$ para cada uno de los 140 instantes y resume el latido como $\sum_t \alpha_t h_t$.

### B.4 Resultados: multiclase vs. sensibilidad clínica
La BiLSTM entrena 25 épocas (4.25 min en CPU, paciencia 8, recorte de gradiente a 1.0):

| Modelo | Tiempo | Accuracy (5 clases) | F1 macro | ROC-AUC (5 clases) | **Sensibilidad anormal** | Especificidad | **Falsos normales (de 312)** |
|---|---|---|---|---|---|---|---|
| Regresión logística | 0.5 s | 0.8987 | 0.5520 | 0.8117 | 0.978 | 0.973 | 7 |
| **Random Forest** | 0.9 s | **0.9507** | **0.6129** | **0.9688** | 0.984 | **0.998** | 5 |
| **BiLSTM + atención** | 4.25 min | 0.8947 | 0.5219 | 0.9314 | **0.990** | 0.968 | **3** |

**Lectura clave:**
- En las 5 clases, **Random Forest** gana en todo (el F1 macro bajo en los tres modelos se debe a que `UB` tiene solo 3 latidos en prueba —F1 0.00 en la BiLSTM— y `PVC`/`SP` son escasos).
- Pero en el **escenario clínico crítico** (¿el latido es **anormal** —clases 2 a 5— o normal?), los pesos de clase empujan a la **BiLSTM + atención** a alcanzar **99.0 % de sensibilidad** (ROC-AUC binario **0.9978**): solo se le escapan **3 latidos anormales de 312**, menos que a Random Forest (5) y Regresión logística (7). En un monitor cardíaco, un falso normal puede costar una vida; una falsa alarma solo pide revisión médica.

### B.4.1 Gradientes Integrados, Oclusión y Atención → [[gradientes-integrados]]
Comparamos tres formas de ver qué instantes del latido pesaron en la BiLSTM:
1. **Gradientes Integrados (IG):** camina en línea recta desde una referencia neutra (la **línea plana** de ceros) hasta el latido real en $m$ pasos (`64` para el test, `200` para comprobar completitud), promedia los gradientes y multiplica por `(latido - referencia)`:
```python
referencia = torch.zeros_like(senales)
with torch.backends.cudnn.flags(enabled=False):   # truco cuDNN para GPU en modo eval
    for paso in range(1, pasos + 1):
        punto = (referencia + paso / pasos * (senales - referencia)).requires_grad_(True)
        puntajes = modelo(punto)[torch.arange(len(clases), device=dispositivo), clases]
        suma_gradientes = suma_gradientes + torch.autograd.grad(puntajes.sum(), punto)[0]
return ((senales - referencia) * suma_gradientes / pasos).cpu().numpy()
```
- **¿Para qué sirve `torch.backends.cudnn.flags(enabled=False)`?** En GPU con CUDA, la implementación cuDNN de LSTM **prohíbe hacer `backward` / `autograd.grad` en modo `eval()`** (suelta `RuntimeError`). Pero en explicabilidad *necesitamos* `eval()` para apagar el [[dropout]] y que las atribuciones sean deterministas. Ese `with` desactiva cuDNN solo durante el cálculo de IG y fuerza el kernel nativo de PyTorch.
- **Comprobación de completitud (propiedad teórica de IG):** en 5 latidos de prueba, la suma de las 140 atribuciones da `[0.215, 5.096, 1.733, 0.881, 4.810]` frente a `puntaje(latido) - puntaje(línea plana) = [0.206, 5.097, 1.729, 0.896, 4.801]`. ¡Cuadra al segundo/tercer decimal!
2. **Oclusión:** desliza una ventana de 10 instantes puesta a `0` (paso 2) y mide cuánto cae la probabilidad. Agnóstica al modelo, muy intuitiva.
3. **Pesos de atención $\alpha_t$:** salen gratis de la propia BiLSTM.

A nivel global (`ecg_importancia_global.png`), la importancia media `|IG|` concuerda moderadamente con los instantes que elige Random Forest (**correlación `r = 0.433`**) y bastante menos con la atención media de la propia BiLSTM (**`r = 0.296`**).

### B.4.2 Auditoría de los 3 falsos normales
Abrir el modelo en los 3 errores críticos revela dos situaciones completamente distintas:
- **Latido 576 (real `SP`):** la red dice `Normal` con **96 %** de confianza (`SP: 0.01`) — un fallo silencioso y confiado.
- **Latido 680 (real `PVC`):** `Normal: 0.38`, `UB: 0.29`, `SP: 0.14`, `R-on-T: 0.12`, `PVC: 0.07` — **la probabilidad acumulada de anomalía es 0.62**, solo ganó `Normal` por repartirse la anomalía entre 4 clases.
- **Latido 738 (real `R-on-T`):** `Normal: 0.54`, `SP: 0.18`, `UB: 0.18` — otro caso en la frontera de incertidumbre.

Basta un umbral clínico conservador (alertar si `P(Normal) < 0.70`) para atrapar 2 de los 3 fallos sin cambiar el modelo.

### B.4.3 Fidelidad en ECG5000 (prueba de borrado)
Poniendo a `0` (línea plana) el 10 % y el 20 % más importante en los 750 latidos de prueba (`p_original = 0.800`):

| Método | Borrando 10 % (caída) | Azar 10 % | **Veces mejor** | Borrando 20 % (caída) | Azar 20 % | **Veces mejor** |
|---|---|---|---|---|---|---|
| **Gradientes Integrados** | **0.590** | 0.059 | **9.92×** | **0.587** | 0.132 | **4.46×** |
| Oclusión | 0.516 | 0.059 | 8.68× | 0.446 | 0.132 | 3.39× |
| Atención (interna BiLSTM) | 0.183 | 0.059 | 3.08× | 0.300 | 0.132 | 2.28× |

**Gradientes Integrados aplasta a la atención interna** (casi 10× mejor que el azar al 10 %, frente a 3× de la atención). ¿Por qué? Porque el estado oculto $h_t$ de una BiLSTM ya mezcló información de todo el latido (pasado y futuro): la atención puede poner mucho peso en un instante “resumen” que no coincide con el instante donde estaba el rasgo fisiológico original.

---

## 4. Parte C — Texto biomédico (PubMed 20k RCT)

### C.1 Exploración
- **Dataset:** resúmenes de ensayos clínicos aleatorizados (*PubMed 20k RCT*). Cada frase tiene su sección: `METHODS` (33.0 %), `RESULTS` (32.2 %), `CONCLUSIONS` (15.1 %), `BACKGROUND` (12.1 %) y `OBJECTIVE` (7.7 %).
- **División oficial por resumen** (sin [[fuga-de-informacion]]): 180 040 frases en train (15 000 resúmenes, media **12.0 frases/resumen**), 30 212 en validación (`dev`) y 30 135 en prueba (`test`). Largo medio: 22–31 palabras por frase (máximo 296).
- **Línea base “solo posición” (sin leer una sola palabra):** un árbol de decisión que solo recibe `(linea, total_lineas, posicion_relativa)` saca **69.41 % de accuracy** (F1 macro **0.6258**). Igual que la línea base “solo hipótesis” en SNLI de la P6, esto fija el **piso honesto**: en un resumen científico el orden casi dicta la sección (`BACKGROUND`/`OBJECTIVE` arriba, `CONCLUSIONS` abajo), así que cualquier modelo de texto tiene que superar claramente ese 69.4 %.

### C.2 Preprocesamiento
- **Para la línea base lineal:** [[tf-idf|TF-IDF]] de uni y bigramas presentes en ≥ 3 frases con frecuencia logarítmica (`sublinear_tf=True`) → vocabulario de **190 137** términos.
- **Para BERT mini:** [[tokenizacion-subword|WordPiece]] propio de BERT (30 522 piezas, `[CLS] frase [SEP]`), longitud máxima **64 piezas** con [[padding-de-secuencias]] y [[mascaras-de-atencion]] (media 35.4 piezas, percentil 95 = 73; se trunca el **7.85 %** de las frases). En CPU entrena con **60 000** frases de train y **5 000** de validación, y evalúa en las **30 135** de prueba.
- **Alineación por palabra:** BERT parte palabras largas en piezas `##` mientras LIME trabaja sobre palabras completas; usando `word_ids` sumamos la atención de todas las piezas de cada palabra para comparar los tres métodos en la misma unidad.

### C.3 y C.4 Modelos y resultados → [[tf-idf]], [[transformer]], [[fine-tuning]]
- **TF-IDF + regresión logística (~1.0 min):** totalmente transparente. Sus coeficientes globales muestran de inmediato el vocabulario de cada sección:
  - `OBJECTIVE`: *compare, whether, evaluate, to compare, to investigate, to test, determine*
  - `METHODS`: *were, included, received, randomly, group, we used*
  - `RESULTS`: *ci, significantly, showed, vs, respectively, mean, increased, decreased*
  - `CONCLUSIONS`: *should, improved, may, future, further, comparable*
- **BERT mini (`google/bert_uncased_L-4_H-256_A-4`, 11.17 M parámetros):** el mismo modelo de la P6, cargado con `attn_implementation="eager"` para poder extraer las matrices de [[auto-atencion]] de sus **4 capas × 4 cabezas = 16 cabezas**. *Fine-tuning* de **2 épocas**, AdamW (`lr=1e-4`, *weight decay* 0.01), calentamiento lineal del 10 %, lotes de 32 recortados (24.8 min en CPU).

| Modelo | Tiempo | **Accuracy** | **F1 macro** | **ROC-AUC** |
|---|---|---|---|---|
| Solo posición (sin leer texto) | < 1 s | 0.6941 | 0.6258 | — |
| TF-IDF + regresión logística | 0.99 min | 0.8228 | 0.7603 | 0.9586 |
| **BERT mini (fine-tuning)** | 24.80 min | **0.8395** | **0.7794** | **0.9668** |

BERT mini supera a TF-IDF en las tres métricas (+1.7 pts accuracy, +1.9 pts F1 macro), aunque TF-IDF queda muy cerca en menos de un minuto y es interpretable por diseño. En la [[matriz-de-confusion]] (`pubmed_confusion.png`), `METHODS` (F1 **0.914**) y `RESULTS` (**0.896**) casi no fallan, mientras `OBJECTIVE` (F1 **0.621**, recall **0.536**) se confunde a menudo con `BACKGROUND`.

### C.4.1 y C.4.2 Atención `[CLS]` vs. Attention Rollout vs. LIME — *“Attention is not explanation”*
Comparamos tres explicadores sobre BERT mini (`pubmed_explicaciones.png`):
1. **Atención `[CLS]` (última capa):** mira la fila del token `[CLS]` en la capa 4 promediando las 4 cabezas. Problema: en la capa 4 los vectores ya se mezclaron en las 3 capas previas.
2. ***[[attention-rollout|Attention Rollout]]* (Abnar y Zuidema, 2020):** multiplica las matrices de atención de las 4 capas sumando la matriz identidad por las [[layer-norm-y-residuales|conexiones residuales]] ($0.5\,A_l + 0.5\,I$, renormalizado por filas) para rastrear el flujo real desde las palabras de entrada hasta `[CLS]`.
3. **[[lime|LIME]] (Ribeiro et al., 2016):** genera cientos de versiones de la frase quitando palabras al azar, consulta a BERT y ajusta una regresión lineal local. Agnóstico al modelo.

**Prueba de borrado en 150 frases de prueba** (quitando las **3 palabras** top de cada método; `p_original = 0.893`, 87 s):

| Método | Caída al quitar 3 palabras | Caída al azar | **Veces mejor que azar** |
|---|---|---|---|
| Atención `[CLS]` (última capa) | 0.190 | 0.039 | 4.92× |
| *Attention Rollout* | 0.210 | 0.039 | 5.43× |
| **LIME** | **0.339** | 0.039 | **8.77×** |

*Rollout* mejora ligeramente a la atención de la última capa (5.43× vs 4.92×), pero **LIME es casi 1.8× más fiel que ambos**. Es una confirmación directa del célebre debate ***“Attention is not explanation”*** (Jain y Wallace, 2019): los pesos de atención sirven para enrutar información dentro del Transformer (y a menudo se concentran en signos de puntuación o `[SEP]`), pero no equivalen a importancia causal sobre la predicción final.

---

## 5. Parte D — Datos tabulares y equidad (Adult Census Income)

### D.1 Exploración
- **Dataset:** Censo de EE. UU. de 1994 (`Adult`), 32 561 filas de train y 16 281 de prueba. Tarea binaria: predecir si una persona gana **`> 50K`** al año (~24 % positivos: 24.1 % train, 23.6 % prueba).
- **Limpieza detectada:** faltantes codificados como `?` en `clase_trabajo` (1 836), `ocupacion` (1 843) y `pais` (583). Además, `educacion` y `anios_educacion` son 100 % redundantes (cada nivel educativo corresponde exactamente a un único número de años).
- **Sesgos históricos enormes ya presentes en los datos:**
  - **Por sexo:** gana `>50K` el **30.6 % de los hombres** frente a solo el **10.9 % de las mujeres** (casi 3× más), y además hay el doble de hombres en el dataset (21 790 vs. 10 771).
  - **Por raza:** `Asian-Pac-Islander` (26.6 %) y `White` (25.6 %) más que duplican a `Black` (12.4 %) y `Amer-Indian-Eskimo` (11.6 %).
  - **Proxy casi perfecto `relacion × sexo`:** **13 192 de 13 193** personas con `relacion = Husband` son hombres, y **1 566 de 1 568** `Wife` son mujeres. Guarda este dato: será clave en D.4.3.

### D.2 Preprocesamiento
- Del train oficial se separa un **15 % de validación estratificada** (27 676 train / 4 885 val / 16 281 prueba) para el *early stopping* de XGBoost.
- Se eliminan `fnlwgt` (peso muestral del censo, no es un rasgo de la persona) y `educacion` (redundante).
- [[valores-faltantes]] (`?`) → categoría explícita `"Desconocido"` (en datos tabulares, que falte ocupación puede indicar desempleo).
- [[one-hot-encoding]] con `handle_unknown="ignore"` → **91 columnas**. Numéricas sin escalar para árboles y estandarizadas solo para la regresión logística, todo dentro de un [[column-transformer]] ajustado únicamente en train.

### D.3 y D.4 Los cuatro modelos → [[arbol-de-decision]], [[random-forest]], [[xgboost]]
| Modelo | Tiempo | Interpretabilidad | **Accuracy** | **F1 macro** | **ROC-AUC** |
|---|---|---|---|---|---|
| **Árbol de decisión (prof. 4)** | 0.04 s | **Intrínseca** (reglas “si… entonces”) | 0.8447 | 0.7562 | 0.8705 |
| Regresión logística | 0.17 s | **Intrínseca** (coeficientes) | 0.8524 | 0.7816 | 0.9049 |
| Random Forest (300 árboles) | 0.98 s | Importancia global | 0.8659 | 0.7961 | 0.9162 |
| **XGBoost** (ronda 429 / 2000) | 1.17 s | Caja negra → **SHAP / LIME** | **0.8736** | **0.8149** | **0.9278** |

**El gran trade-off tabular:** XGBoost gana en todo en apenas **1.2 segundos**, pero un árbol de profundidad 4 que se dibuja y se lee entero en 10 segundos cede solo **2.9 puntos** de accuracy (y la regresión logística, 2.1 puntos). En aplicaciones reguladas, a veces esa pequeña diferencia no justifica perder transparencia intrínseca.

### D.4.2 SHAP, aditividad, contrafactual de sexo y LIME → [[shap]], [[lime]]
Usamos `shap.TreeExplainer` sobre XGBoost (exacto y rapidísimo para árboles, en escala *log-odds*):
- **Propiedad de aditividad comprobada:** $\text{valor base} + \sum_j \text{SHAP}_j = \text{log-odds exacto}$, con una discrepancia máxima de apenas **`1.24 × 10⁻⁵`** en toda la muestra. Sumamos los valores SHAP de las columnas *one-hot* de cada atributo original para leerlo limpio (`shap_beeswarm.png`, `shap_cascada.png`).
- **Importancia global (`|SHAP|` medio en log-odds):** `estado_civil` (**1.007**), `edad` (0.746), `anios_educacion` (0.489), `ganancia_capital` (0.483), `ocupacion` (0.370), `horas_semana` (0.365), `relacion` (0.335), `perdida_capital` (0.160), `sexo` (**0.149**, noveno), `clase_trabajo` (0.093), `raza` (0.048), `pais` (0.040).
- **Contrafactual de sexo (el ejemplo más impactante del notebook):** aunque `sexo` aparezca noveno en el promedio global, elegimos una persona real de prueba que **sí gana `>50K`**: mujer de 41 años, 15 años de educación, `Prof-specialty`, `State-gov`, 52 horas/semana, viuda (`Widowed`).
  - **Tal cual (`Female`):** XGBoost predice **`0.342`** (`<=50K`; SHAP de `sexo_Female = -0.370`).
  - **Cambiando únicamente `sexo` a `Male`:** la probabilidad salta a **`0.607`** (`>50K`). **Cambia la decisión solo por el sexo.**
- **SHAP vs. LIME en tabular (prueba de borrado en 300 personas, reemplazando los 3 atributos top por mediana/moda; `p_original = 0.879`):**
  - **SHAP:** caída **`0.335`** (**`6.43×` mejor que el azar** `0.052`).
  - **LIME:** caída **`0.151`** (**`2.90×` mejor que el azar**).
  - ¿Por qué pierde tanto LIME en tabular? Porque discretiza columnas *one-hot* rarísimas (`pais_Outlying-US=0`, `estado_civil_Married-AF-spouse=0`, `pais_Trinadad&Tobago=0`) y asigna pesos ruidosos a ausencias irrelevantes, mientras TreeSHAP usa la estructura exacta del árbol.

### D.4.3 Equidad y la falacia del modelo “ciego” → [[sesgo-y-equidad]]
Auditamos a XGBoost por sexo (`adult_sesgo_sexo.png`) y luego entrenamos un **XGBoost “ciego”** quitando por completo las columnas `sexo` y `raza`:

| Modelo | Grupo | Tasa real (`>50K`) | **Tasa de selección** (paridad demogr.) | **TPR** (igualdad oport.) | **FPR** | Accuracy | ROC-AUC global |
|---|---|---|---|---|---|---|---|
| **XGBoost completo** | Female (5 421) | 0.109 | **0.083** | **0.600** | 0.020 | 0.939 | **0.9278** |
| | Male (10 860) | 0.300 | **0.260** | **0.668** | 0.085 | 0.841 | |
| **XGBoost “ciego”** (sin sexo ni raza) | Female (5 421) | 0.109 | **0.086** | **0.598** | 0.023 | 0.936 | **0.9275** |
| | Male (10 860) | 0.300 | **0.254** | **0.662** | 0.080 | 0.842 | |

**Resultado demoledor:** quitar `sexo` y `raza` **no cambia casi nada**. El ROC-AUC pasa de `0.9278` a `0.9275`, la tasa de selección sigue en 8.6 % vs. 25.4 % y la brecha de igualdad de oportunidades (diferencia de TPR) apenas pasa de **6.8 puntos** (`0.668 - 0.600`) a **6.4 puntos** (`0.662 - 0.598`).

**¿Cómo lo hizo el modelo sin ver `sexo`?** La tabla de **SHAP medio por sexo** lo demuestra con números:
- En el modelo completo, `sexo` aportaba una brecha `hombres - mujeres` de **0.368** log-odds y `estado_civil` de **0.878**.
- En el modelo “ciego”, al desaparecer `sexo`, **la brecha absorbida por `estado_civil` sube de `0.878` a `1.004`**, y junto con `edad` (`0.242`), `horas_semana` (`0.195`), `ganancia_capital` (`0.165`) y `relacion` (`0.072`) reconstruyen casi el mismo sesgo usando **variables proxy** (`Husband`/`Wife`, roles laborales e ingresos históricos).

Lección fundamental: **“ceguera al atributo” (*fairness through unawareness*) NO garantiza equidad** cuando el resto de las columnas delatan el atributo protegido.

---

## 6. Parte E — Consolidado entre los 4 dominios

### E.1 Todos los modelos (`resultados_prueba.csv` / `comparacion_modelos.png`)
| Dominio | Modelo | Accuracy | F1 macro | ROC-AUC | Tiempo (CPU) |
|---|---|---|---|---|---|
| Visión (CIFAR-10) | MLP | 0.5223 | 0.5209 | 0.8913 | 1.33 min |
| Visión (CIFAR-10) | **CNN (BatchNorm + GAP)** | **0.8390** | **0.8407** | **0.9866** | 19.91 min |
| Series (ECG5000) | Regresión logística | 0.8987 | 0.5520 | 0.8117 | 0.5 s |
| Series (ECG5000) | **Random Forest** | **0.9507** | **0.6129** | **0.9688** | 0.9 s |
| Series (ECG5000) | BiLSTM + atención | 0.8947 | 0.5219 | 0.9314 | 4.25 min |
| Texto (PubMed RCT) | TF-IDF + reg. logística | 0.8228 | 0.7603 | 0.9586 | 0.99 min |
| Texto (PubMed RCT) | **BERT mini (fine-tuning)** | **0.8395** | **0.7794** | **0.9668** | 24.80 min |
| Tabular (Adult) | Árbol de decisión (prof. 4) | 0.8447 | 0.7562 | 0.8705 | 0.04 s |
| Tabular (Adult) | Regresión logística | 0.8524 | 0.7816 | 0.9049 | 0.17 s |
| Tabular (Adult) | Random Forest | 0.8659 | 0.7961 | 0.9162 | 0.98 s |
| Tabular (Adult) | **XGBoost** | **0.8736** | **0.8149** | **0.9278** | 1.17 s |

### E.2 Fidelidad de todas las explicaciones (`fidelidad_explicaciones.csv` / `fidelidad_explicaciones.png`)
| Dominio | Modelo | Método | Borrado | `p` original | Caída explicación | Caída azar | **Veces mejor que azar** |
|---|---|---|---|---|---|---|---|
| Visión (CIFAR-10) | CNN | Grad-CAM | 10 % | 0.867 | 0.316 | 0.380 | 0.83× |
| Visión (CIFAR-10) | CNN | Gradientes | 10 % | 0.867 | 0.350 | 0.380 | 0.92× |
| Visión (CIFAR-10) | CNN | Grad-CAM | 20 % | 0.867 | 0.536 | 0.615 | 0.87× |
| Visión (CIFAR-10) | CNN | Gradientes | 20 % | 0.867 | 0.550 | 0.615 | 0.89× |
| Series (ECG5000) | BiLSTM + atención | **Gradientes integrados** | 10 % | 0.800 | **0.590** | 0.059 | **9.92×** |
| Series (ECG5000) | BiLSTM + atención | Oclusión | 10 % | 0.800 | 0.516 | 0.059 | 8.68× |
| Series (ECG5000) | BiLSTM + atención | Atención | 10 % | 0.800 | 0.183 | 0.059 | 3.08× |
| Series (ECG5000) | BiLSTM + atención | **Gradientes integrados** | 20 % | 0.800 | **0.587** | 0.132 | **4.46×** |
| Series (ECG5000) | BiLSTM + atención | Oclusión | 20 % | 0.800 | 0.446 | 0.132 | 3.39× |
| Series (ECG5000) | BiLSTM + atención | Atención | 20 % | 0.800 | 0.300 | 0.132 | 2.28× |
| Texto (PubMed RCT) | BERT mini | Atención `[CLS]` | 3 palabras | 0.893 | 0.190 | 0.039 | 4.92× |
| Texto (PubMed RCT) | BERT mini | *Rollout* | 3 palabras | 0.893 | 0.210 | 0.039 | 5.43× |
| Texto (PubMed RCT) | BERT mini | **LIME** | 3 palabras | 0.893 | **0.339** | 0.039 | **8.77×** |
| Tabular (Adult) | XGBoost | **SHAP** | 3 atributos | 0.879 | **0.335** | 0.052 | **6.43×** |
| Tabular (Adult) | XGBoost | LIME | 3 atributos | 0.879 | 0.151 | 0.052 | 2.90× |

---

## 7. Resumen visual de resultados clave

```
A. VISIÓN (CIFAR-10, 32×32)                    B. SERIES MÉDICAS (ECG5000, 140 pasos)
   MLP 52.2 % → CNN (BN+GAP) 83.9 % (AUC .987)    RF 95.1 % (5 clases) · BiLSTM+At. 89.5 %
   Tapar centro: perro 6.5 % vs pájaro 75.8 %     Caso clínico: BiLSTM 99.0 % sens. (3/312 fallos)
   Borrado 32×32: azar > Grad-CAM (artefacto      Fidelidad (10 %): IG 9.92× > Ocl. 8.68× > At. 3.08×
   de ruido disperso + uso del fondo)             Completitud IG OK · truco cuDNN en eval()

C. TEXTO BIOMÉDICO (PubMed 20k RCT)            D. TABULAR + EQUIDAD (Adult Census Income)
   Solo-posición 69.4 % (sin leer)                Árbol p.4 84.5 % · RegLog 85.2 % · RF 86.6 %
   TF-IDF+RegLog 82.3 % → BERT mini 84.0 %        XGBoost 87.4 % (AUC .928, 1.2 s)
   Fidelidad (3 pal.): LIME 8.77× > Rollout       Fidelidad (3 atr.): SHAP 6.43× > LIME 2.90×
   5.43× > At. [CLS] 4.92× ("Attention ≠ XAI")    Contrafactual sexo: 0.342 → 0.607
                                                  XGBoost "ciego": TPR 0.598 vs 0.662 (proxies!)
```

---

## 8. Preguntas que te pueden hacer

- **¿Qué diferencia hay entre interpretabilidad intrínseca y explicabilidad *post-hoc*?** La **intrínseca** viene de fábrica en modelos sencillos cuyas reglas o pesos se leen directo (árbol de profundidad 4, regresión logística, TF-IDF lineal). La ***post-hoc*** entrena primero una caja negra (CNN, BiLSTM, BERT, XGBoost) y luego le aplica una herramienta externa para explicar por qué decidió (Grad-CAM, Gradientes Integrados, SHAP, LIME).
- **¿Local vs. global y específico vs. agnóstico?** **Local** explica *un* caso concreto (ej. la mujer del contrafactual o una foto de perro); **global** resume cómo razona el modelo en todo el dataset (ej. `|SHAP|` medio o coeficientes TF-IDF). **Específico** aprovecha la arquitectura interna (Grad-CAM usa mapas conv, TreeSHAP usa árboles); **agnóstico** solo consulta entradas y salidas (LIME, oclusión, prueba de borrado).
- **¿Cómo funciona Grad-CAM y por qué usamos Global Average Pooling (GAP)?** Grad-CAM calcula el gradiente del puntaje de la clase respecto a los últimos 128 mapas conv de `8×8`, promedia ese gradiente en los 64 píxeles para obtener un peso $\alpha_k$ por mapa, hace $\mathrm{ReLU}(\sum_k \alpha_k A^k)$ y reescala a `32×32`. Con GAP + una sola capa lineal reducimos parámetros (289 k vs 1.71 M del MLP) y Grad-CAM coincide exactamente con CAM.
- **¿Por qué en CIFAR-10 borrar píxeles al azar bajó más la probabilidad que borrar lo de Grad-CAM?** En fotos de `32×32`, borrar 10–20 % de píxeles **dispersos** inyecta ruido de alta frecuencia fuera de distribución que rompe los filtros `3×3` en toda la foto; Grad-CAM tapa un **parche contiguo** y deja intactos los bordes/fondo, que en clases como `pájaro` (75.8 % sin centro) o `avión` (71.9 %) bastan para acertar. Demuestra que la prueba de borrado con gris constante tiene artefactos en baja resolución.
- **En ECG5000, si Random Forest sacó 95.1 % de accuracy y la BiLSTM 89.5 %, ¿por qué sirve la BiLSTM?** Porque en la decisión clínica crítica (**anormal vs. normal**), gracias a los [[pesos-de-clase]], la BiLSTM + atención consigue la mayor **sensibilidad: 99.0 %**, dejando escapar solo **3 latidos anormales de 312** (frente a 5 en RF y 7 en RegLog). Además, 2 de esos 3 tenían probabilidades muy dudosas (`Normal 0.38` y `0.54`), detectables con un umbral conservador.
- **¿Qué es la completitud de Gradientes Integrados y por qué desactivaste cuDNN?** La completitud garantiza que la suma de las atribuciones de los 140 instantes iguala exactamente `puntaje(latido) - puntaje(referencia)` (lo comprobamos: `[0.215, 5.096, ...]` vs `[0.206, 5.097, ...]`). Se usa `torch.backends.cudnn.flags(enabled=False)` porque en GPU la LSTM de cuDNN prohíbe calcular gradientes en modo `eval()`, y necesitamos `eval()` para congelar el dropout.
- **¿Por qué pusiste una línea base “solo posición” en PubMed?** Porque en resúmenes estructurados el orden ya da **69.41 %** de accuracy sin leer una sola palabra. Igual que “solo hipótesis” en SNLI (62.6 %), sirve para no engañarse creyendo que un modelo entiende texto cuando solo está memorizando la posición.
- **¿Qué demuestra *“Attention is not explanation”* en tu práctica?** Que la atención interna de un modelo no equivale a importancia causal. Tanto en ECG5000 (Atención `3.08×` azar vs. Gradientes Integrados `9.92×`) como en PubMed (Atención `[CLS]` `4.92×` y *Rollout* `5.43×` vs. LIME `8.77×`), borrar lo que señalan los métodos de atribución/perturbación tumba mucho más la confianza que borrar lo más atendido.
- **¿Qué hace *Attention Rollout* frente a la atención de la última capa?** En la última capa de BERT los tokens ya se mezclaron en las capas anteriores y además existe una conexión residual ($x + \text{Atención}(x)$). *Rollout* multiplica $0.5\,A_l + 0.5\,I$ en todas las capas para rastrear el flujo real desde cada palabra hasta `[CLS]`. Mejora la fidelidad (`5.43×` vs `4.92×`), pero sigue lejos de LIME (`8.77×`).
- **¿Por qué SHAP aplastó a LIME en datos tabulares (6.43× vs 2.90×)?** Porque `TreeExplainer` calcula los valores de Shapley **exactos** siguiendo los cortes reales de los árboles de XGBoost (aditividad al `1.24×10⁻⁵`), mientras LIME perturba y discretiza las 91 columnas *one-hot* individualmente, desperdiciando peso en categorías raras ausentes (ej. `pais_Outlying-US=0`).
- **¿Por qué quitar `sexo` y `raza` (XGBoost “ciego”) no eliminó el sesgo en Adult?** Por las **variables proxy**. El ROC-AUC casi no cambió (`0.9278` → `0.9275`) y la brecha de TPR apenas pasó de 6.8 a 6.4 puntos (`0.600 vs 0.668` → `0.598 vs 0.662`). La tabla de SHAP por sexo mostró que, al quitar `sexo`, la brecha absorbida por `estado_civil` saltó de `0.878` a `1.004`, apoyada en `relacion` (13 192/13 193 `Husband` son hombres; 1 566/1 568 `Wife` son mujeres), `edad` y `horas_semana`.
- **¿Qué mostró el contrafactual de sexo en Adult?** Que aunque `sexo` ocupe el puesto 9 en importancia global (`|SHAP| = 0.149`), puede voltear una decisión individual: una mujer con 15 años de educación, `Prof-specialty`, 52 h/semana y salario real `>50K` recibe probabilidad **`0.342`** (`<=50K`), y cambiando **solo `sexo`** a `Male` salta a **`0.607`** (`>50K`).

---

## Conceptos usados en esta práctica
**Nuevos:** [[explicabilidad]] · [[grad-cam]] · [[gradientes-integrados]] · [[attention-rollout]] · [[lime]] · [[shap]] · [[tf-idf]] · [[arbol-de-decision]] · [[random-forest]] · [[xgboost]] · [[sesgo-y-equidad]] · [[roc-auc]] · [[batch-normalization]]

**Ya vistos:** [[clasificacion]] · [[desbalance-de-clases]] · [[pesos-de-clase]] · [[train-test-split]] · [[conjunto-de-validacion]] · [[fuga-de-informacion]] · [[sobreajuste]] · [[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[correlacion-de-pearson]] · [[valores-faltantes]] · [[one-hot-encoding]] · [[estandarizacion-z-score]] · [[column-transformer]] · [[imagenes-como-datos]] · [[orden-de-ejes-nchw-nhwc]] · [[aumento-de-datos]] · [[series-de-tiempo]] · [[tokenizacion-subword]] · [[padding-de-secuencias]] · [[mascaras-de-atencion]] · [[mlp]] · [[cnn]] · [[convolucion]] · [[mapa-de-caracteristicas]] · [[max-pooling]] · [[lstm]] · [[rnn-bidireccional]] · [[mecanismo-de-atencion]] · [[auto-atencion]] · [[transformer]] · [[layer-norm-y-residuales]] · [[fine-tuning]] · [[transfer-learning]] · [[dropout]] · [[early-stopping]] · [[optimizador-adam]] · [[funcion-de-perdida]] · [[epocas-y-lotes]] · [[curvas-de-aprendizaje]] · [[pytorch]] · [[funciones-de-activacion]]
