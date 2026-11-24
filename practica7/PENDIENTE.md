# Práctica 7 — estado y lo que falta (traspaso a la PC de escritorio)

> Nota de trabajo para continuar la práctica en la PC con GPU (GTX 1660 Super). Borrarla cuando la práctica esté
> terminada. Las convenciones generales están en `../CLAUDE.md`.

## Enunciado
`PRACTICA7.docx`: explicabilidad de la IA en 4 dominios (visión, series temporales, texto especializado, tabular).
Fases: exploración (con casos críticos), preprocesamiento, modelo (con módulos para ver importancia/atención),
entrenamiento y evaluación (Accuracy, F1, ROC-AUC; SHAP para tabular, Grad-CAM para imágenes, atención para texto),
análisis (comparar dominios, errores y sesgos, cómo la explicabilidad justifica decisiones críticas).
Entrega: notebook (URL en el informe) + **informe de 2–3 páginas** (análisis, comparación de frameworks, justificación
de arquitecturas).

## Qué está hecho
- `practica7_explicabilidad.ipynb` **escrito pero sin ejecutar nunca** (ni siquiera la prueba rápida). Ya detecta la
  GPU (`dispositivo = "cuda"`) y con GPU entrena BERT con las 180 k frases (en CPU usaría 60 k).
- `requirements.txt` (versiones probadas en CPU; en el escritorio instalar torch con CUDA, ver el archivo).

| Parte | Dataset | Modelos | Explicabilidad |
|---|---|---|---|
| A Visión | CIFAR-10 (torchvision) | MLP, CNN de 3 bloques con BatchNorm + GAP | Grad-CAM y mapa de gradientes hechos a mano; prueba de “tapar el centro / el borde” (¿usa el fondo?) |
| B Series | ECG5000 (UCR, de PhysioNet BIDMC chf07) | Reg. logística, Random Forest, BiLSTM + atención | Gradientes integrados a mano (con comprobación de completitud), oclusión, pesos de atención; falsos “normales” |
| C Texto | PubMed 20k RCT (GitHub de Dernoncourt) | Solo-posición (árbol, línea base sin texto), TF-IDF + reg. logística, BERT mini (`google/bert_uncased_L-4_H-256_A-4`) | Atención [CLS] última capa, attention rollout, LIME texto; 16 cabezas |
| D Tabular | Adult Census Income (UCI) | Reg. logística, árbol prof. 4, Random Forest, XGBoost | Árbol dibujado, importancias, SHAP (beeswarm, dependencia, cascada), LIME, contrafactual de sexo, equidad por sexo y XGBoost “ciego” sin sexo/raza |
| E | — | Tabla de todos los modelos | **Prueba de borrado** común: caída de probabilidad borrando lo que marca cada explicación vs. al azar |

Las celdas “**Lectura de …**” y “**E.3 Conclusiones**” dicen “(se completa tras ejecutar)”: hay que escribirlas con los
números reales.

## Pasos en el escritorio
1. Crear el entorno:
   ```bash
   cd practica7
   python -m venv .venv
   .venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   .venv\Scripts\pip install transformers scikit-learn xgboost shap lime pandas numpy matplotlib ipykernel nbclient nbformat
   .venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
2. **Prueba rápida** (`PRACTICA7_PRUEBA=1`) ejecutando con nbclient en una copia (`prueba_rapida/`, para no dejar
   modelos de prueba en `salidas/`). Corregir lo que falle. Puntos con más riesgo: APIs de SHAP 0.54 / LIME / XGBoost 3.4
   / transformers 5 (`output_attentions` con `attn_implementation="eager"`, `word_ids`), y la LSTM en GPU (los
   gradientes integrados desactivan cuDNN porque no permite backward en modo eval).
3. Corrida completa con nbclient (`timeout=None`) en segundo plano.
4. Completar las celdas de lectura y conclusiones en el notebook.
5. `GUIA_DUMMIES.md` con el formato de `../practica6/GUIA_DUMMIES.md`.
6. Notas nuevas en `conceptos/` (+ índice): `explicabilidad` (incluye la prueba de borrado / fidelidad), `grad-cam`,
   `gradientes-integrados`, `attention-rollout`, `lime`, `shap`, `tf-idf`, `arbol-de-decision`, `random-forest`,
   `xgboost`, `sesgo-y-equidad`, `roc-auc`, `batch-normalization`. Actualizar las existentes que se usan (cnn,
   lstm, mecanismo-de-atencion, fine-tuning, metricas-de-clasificacion, pesos-de-clase, one-hot-encoding, …).
7. Informe LaTeX de 2–3 páginas en `informe/` (plantilla: `../practica6/informe/informe_practica6.tex`), con la URL
   del notebook (el usuario lo sube a Colab/Drive y comparte el enlace) y las figuras que guarda el notebook en
   `salidas/` (`gradcam_*.png`, `cifar_tapar_centro.png`, `ecg_*.png`, `pubmed_*.png`, `shap_*.png`,
   `adult_sesgo_sexo.png`, `fidelidad_explicaciones.png`, `comparacion_modelos.png`).

Script para ejecutar el notebook con nbclient (guardar fuera de la carpeta o en el scratchpad):
```python
import sys, time, nbformat
from nbclient import NotebookClient
entrada, salida, carpeta = sys.argv[1], sys.argv[2], sys.argv[3]
cuaderno = nbformat.read(entrada, as_version=4)
cliente = NotebookClient(cuaderno, timeout=None, kernel_name="python3", resources={"metadata": {"path": carpeta}})
inicio = time.time()
try:
    cliente.execute()
    print("OK en", round((time.time() - inicio) / 60, 1), "min")
finally:
    nbformat.write(cuaderno, salida)
```
