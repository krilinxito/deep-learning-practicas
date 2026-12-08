---
titulo: Random Forest (Bosque aleatorio)
aliases: [Random Forest, Bosque aleatorio, RandomForestClassifier, Bagging, Importancia por impureza, Importancia por permutación, permutation_importance]
tags: [fundamentos, modelos, arboles, ensambles]
categoria: fundamentos
practicas: [practica7]
---

# Random Forest (Bosque aleatorio)

## En una frase
Ensamble que entrena **cientos de [[arbol-de-decision|árboles de decisión]] independientes** sobre muestras y columnas aleatorias, y combina sus predicciones por votación (o promedio de probabilidades) para reducir el [[sobreajuste]].

## Intuición
Un solo árbol es inestable: si cambian un par de datos, puede hacer preguntas muy distintas. Si en vez de uno consultas a un comité de 300 árboles diversos —donde cada uno vio una parte ligeramente distinta de los datos y solo pudo elegir entre un subconjunto de columnas en cada pregunta— sus errores individuales se cancelan y el consenso es mucho más sólido.

## Cómo funciona
Combina dos fuentes de aleatoriedad (**bagging** + selección aleatoria de características):
1. **Bootstrap (muestreo con reemplazo):** para cada uno de los $B$ árboles (`n_estimators`), se toma una muestra del mismo tamaño que el entrenamiento sacando filas con reemplazo (~63 % de filas únicas; el ~37 % restante queda *out-of-bag*).
2. **Subconjunto de columnas por división:** en cada nodo, el árbol solo evalúa `max_features` columnas al azar (por defecto $\sqrt{M}$ en clasificación). Esto **descorrelaciona** los árboles: evita que la misma columna dominante aparezca siempre en la raíz de todos.
3. **Agregación:** en clasificación, las probabilidades finales son el promedio de las probabilidades de los $B$ árboles.

### Interpretabilidad: dos tipos de importancia
Un bosque de 300 árboles ya no se puede leer como un diagrama único, pero ofrece medidas globales:
- **Importancia por impureza (MDI, `feature_importances_`):** suma cuánto redujo cada columna la impureza de Gini en todos los árboles. Es gratis de calcular, pero sesgada hacia variables continuas o con alta cardinalidad.
- **Importancia por permutación (`permutation_importance`):** en el conjunto de validación/prueba, mezcla al azar los valores de una columna y mide cuánto cae la métrica (p. ej. [[roc-auc]]). Más fiable y sin sesgo hacia el entrenamiento.

## Ejemplo
Práctica 7 utiliza Random Forest como modelo tabular robusto en dos dominios:
- **ECG5000 (Parte B):** `RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2)` tomando los 140 instantes del latido como columnas; su importancia señala qué tramos temporales de la onda separan mejor los latidos anormales.
- **Adult Census Income (Parte D):** 300 árboles (`min_samples_leaf=5`) comparando importancia por impureza vs. importancia por permutación, como puente entre el árbol simple (interpretable) y [[xgboost]] (más preciso).

## Errores comunes
- Interpretar `feature_importances_` (impureza) como efecto causal o sin compararla con permutación: cuando dos variables están correlacionadas, se reparten la importancia y ambas pueden parecer menos relevantes de lo que son.
- Usar muy pocos árboles (p. ej. 10): el ensamble aún tiene mucha varianza; con 200–500 suele estabilizarse (añadir más árboles en Random Forest **no** sobreajusta, solo cuesta tiempo).
- Olvidar `class_weight="balanced"` cuando hay [[desbalance-de-clases]] fuerte como en ECG5000.

## Relacionado
[[arbol-de-decision]] · [[xgboost]] · [[explicabilidad]] · [[shap]] · [[sobreajuste]] · [[pesos-de-clase]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — comparación en ECG5000 (140 instantes) y Adult (importancia por impureza y por permutación).
- [[practica7/GUIA_CODIGO|Guía de código P7]] — `RandomForestClassifier` y `permutation_importance` en las Partes B y D.
