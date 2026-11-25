---
titulo: Random Forest
aliases: [Random Forest, Bosque aleatorio, RandomForestClassifier, Bagging, Importancia por impureza, Importancia por permutación, permutation_importance]
tags: [fundamentos, modelos]
categoria: fundamentos
practicas: [practica7]
---

# Random Forest

## En una frase
Muchos [[arbol-de-decision|árboles de decisión]] entrenados cada uno con una muestra distinta de los datos y de los
atributos, que votan la clase final.

## Intuición
Un árbol solo es inestable y sobreajusta. Cien árboles distintos se equivocan en lugares distintos; al promediar, los
errores se cancelan (“la sabiduría de la multitud”). Se pierde la legibilidad de un árbol, pero se gana mucho acierto.

## Cómo funciona
1. **Bagging:** cada árbol se entrena con una muestra *con reemplazo* del entrenamiento (del mismo tamaño).
2. En cada nodo solo se consideran algunos atributos al azar (`max_features`, por defecto √p): así los árboles no se
   parecen entre sí.
3. Predicción = promedio de las probabilidades de todos los árboles.

Dos maneras de ver qué usa:
- **Importancia por impureza** (`feature_importances_`): gratis, pero favorece atributos con muchos valores posibles.
- **Importancia por permutación**: mezclar al azar una columna en la prueba y medir cuánto empeora la métrica. Es
  agnóstica (sirve para cualquier modelo) y más honesta.

## Ejemplo
Práctica 7: en ECG5000, 300 árboles con pesos de clase llegan a 0.951 de accuracy (AUC 0.969), casi lo mismo que la
BiLSTM (0.941 / 0.974), y su importancia por instante coincide en parte con los gradientes integrados (correlación
0.42). En Adult: 0.866 / AUC 0.916. La importancia por permutación de XGBoost le da al **sexo** casi 0, aunque SHAP
muestra que sí lo usa: la permutación subestima atributos con proxies.

## Errores comunes
- Leer la importancia por impureza como definitiva (sesgo hacia variables continuas y categóricas grandes).
- Esperar que extrapole: un bosque nunca predice fuera del rango visto.

## Relacionado
[[arbol-de-decision]] · [[xgboost]] · [[explicabilidad]] · [[pesos-de-clase]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — 300 árboles en ECG5000 (importancia por instante) y en Adult.
