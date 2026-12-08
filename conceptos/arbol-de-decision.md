---
titulo: Árbol de decisión
aliases: [Árbol de decisión, Decision Tree, DecisionTreeClassifier, Gini, Entropía, Impureza, Profundidad máxima, max_depth, CART]
tags: [fundamentos, modelos, arboles, explicabilidad]
categoria: fundamentos
practicas: [practica7]
---

# Árbol de decisión

## En una frase
Modelo de [[aprendizaje-supervisado]] que clasifica (o predice) encadenando **preguntas simples de sí/no** sobre una característica a la vez, formando un diagrama de flujo que se puede leer directamente.

## Intuición
Es el juego de “¿Adivina quién?”: en cada turno haces la pregunta que mejor separa los casos (“¿está casado?”, “¿tiene más de 12 años de educación?”) hasta llegar a una hoja donde casi todas las personas pertenecen a la misma clase. Si el árbol es poco profundo, cualquier persona puede seguir el camino y entender exactamente la regla aplicada.

## Cómo funciona
El algoritmo (CART en scikit-learn) construye el árbol de arriba hacia abajo de forma **voraz** (*greedy*):
1. En cada nodo, prueba todos los posibles cortes `(característica j, umbral t)` que dividen los datos en izquierda ($x_j \le t$) y derecha ($x_j > t$).
2. Elige el corte que **más reduce la impureza** de las clases en los dos nodos hijos:
   - **Impureza de Gini:** $G = 1 - \sum_c p_c^2$ (0 si el nodo es puro; 0.5 en binario 50/50).
   - **Entropía:** $H = -\sum_c p_c \log_2 p_c$.
3. Repite recursivamente en cada rama hasta cumplir un criterio de parada: `max_depth` (profundidad máxima), `min_samples_leaf` (mínimo de casos por hoja) o pureza total.
4. En cada **hoja**, la predicción es la clase mayoritaria (o la proporción de cada clase como probabilidad).

### Ventajas y límites
- **Intrínsecamente interpretable** ([[explicabilidad]]) cuando es poco profundo (3–5 niveles).
- No requiere escalar variables numéricas ([[estandarizacion-z-score]] no cambia el orden de los cortes) y captura interacciones no lineales.
- **Alta varianza:** un árbol sin límite de profundidad memoriza el entrenamiento ([[sobreajuste]]) y pequeños cambios en los datos pueden cambiar por completo la raíz. Por eso en producción suele combinarse en [[random-forest]] o [[xgboost]].

## Ejemplo
Práctica 7 usa árboles de decisión en dos papeles:
- **Adult Census Income (Parte D):** un `DecisionTreeClassifier(max_depth=4)` dibujado con `plot_tree` muestra reglas explícitas (“si `estado_civil` = casado y `anios_educacion` > 12.5…”) que permiten auditar directamente qué variables usa el modelo antes de pasar a modelos más complejos.
- **PubMed 20k RCT (Parte C):** un árbol de profundidad 8 que **solo ve la posición de la frase** en el resumen (`linea_base_posicion`) sirve como línea base sin texto para medir cuánto aporta realmente el contenido lingüístico.

## Errores comunes
- Dejar `max_depth=None` sin restricciones: el árbol crece hasta tener una hoja por ejemplo (100 % en entrenamiento y mal desempeño en prueba).
- Creer que un árbol de profundidad 20 sigue siendo “interpretable”: nadie puede seguir miles de hojas.
- Confiar en la importancia por impureza (`feature_importances_`) sin cuidado: favorece variables continuas o con muchos valores distintos frente a binarias.

## Relacionado
[[explicabilidad]] · [[random-forest]] · [[xgboost]] · [[clasificacion]] · [[sobreajuste]] · [[aprendizaje-supervisado]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — árbol interpretable de profundidad 4 en Adult y línea base solo-posición en PubMed.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — `DecisionTreeClassifier` y `plot_tree` en las Partes C y D.
