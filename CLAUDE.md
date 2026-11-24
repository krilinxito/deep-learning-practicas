# Prácticas de Deep Learning

Repositorio de las prácticas de la materia de Deep Learning de Maximiliano Gomez Mallo. Cada `practicaN/` trae el
enunciado (`PRACTICAN.docx`) y la resolución. `conceptos/` es un vault de Obsidian (abrir la carpeta raíz `practicas/`
como vault) con una nota por concepto. Ver `conceptos/README.md` para el formato de las notas.

## Qué lleva cada práctica
1. **Notebook** `practicaN_<tema>.ipynb`, ejecutado y con todas las salidas. Al final de cada parte hay una celda
   “**Lectura de …**” que interpreta los resultados con los números reales.
2. **`GUIA_DUMMIES.md`**: explica el notebook paso a paso “en cristiano”, siguiendo su orden. Tiene frontmatter con
   la lista de `conceptos` y enlaza las notas `[[concepto]]`. Lo ya explicado en prácticas anteriores se enlaza y no se
   repite. Termina con un resumen, “Preguntas que te pueden hacer” y la lista de conceptos usados.
3. **Notas de concepto nuevas** en `conceptos/` (y actualizar las existentes: `practicas:` del frontmatter y la
   sección “Aparece en”), más su entrada en `conceptos/00-indice.md` y la práctica en la sección “Prácticas” del índice.
4. Si el enunciado pide informe: **LaTeX compilado a PDF** en `informe/` (`informe_practicaN.tex`, `.pdf` y
   `figuras/`). Se compila con MiKTeX (`pdflatex` dos veces). Usar el preámbulo de `practica6/informe/` como plantilla.
   Respetar el largo que pida el enunciado.
5. `requirements.txt` con las versiones del entorno.

## Estilo de código
- Código poco “pythónico”: `for` normales en vez de comprensiones complicadas, nombres largos y en español
  (`modelo_cnn`, `probabilidades_prueba`), comentarios escuetos.
- Hasta la P5 se hacía todo en Keras y PyTorch en paralelo; desde la P6 **solo PyTorch** (más scikit-learn /
  XGBoost / Hugging Face cuando corresponda). La comparación de frameworks del informe se apoya en la P5.
- Colores de las figuras: `COLOR_AZUL = "#2a78d6"`, `COLOR_NARANJA = "#eb6834"`, `COLOR_GRIS`, `COLOR_VERDE`.
- `MODO_PRUEBA` se lee de la variable de entorno `PRACTICAN_PRUEBA=1`: datos recortados y 1 época, para atrapar
  errores en minutos antes de la corrida larga.
- Cada modelo se guarda en `salidas/modelo_*.pt` + `historial_*.csv` al terminar de entrenar; si ya existe se carga
  (así se puede retomar una ejecución cortada).

## Entorno y ejecución
- Un `.venv` dentro de cada carpeta de práctica (no se sube). Python 3.12.
- Claude ejecuta los notebooks con **nbclient** (`timeout=None`) en segundo plano y lee las salidas.
- `datos/` y los `.pt` no se suben al repo (ver `.gitignore`): los notebooks descargan los datos si faltan.
