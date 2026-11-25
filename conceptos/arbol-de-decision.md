---
titulo: Árbol de decisión
aliases: [Árbol de decisión, Decision tree, DecisionTreeClassifier, plot_tree, Impureza, Gini, Reglas si-entonces]
tags: [fundamentos, modelos, explicabilidad]
categoria: fundamentos
practicas: [practica7]
---

# Árbol de decisión

## En una frase
Un modelo que clasifica con una cadena de preguntas de sí/no sobre los atributos (“¿edad ≤ 30?”, “¿está casado?”)
hasta llegar a una hoja que da la clase.

## Intuición
Es un diagrama de flujo aprendido de los datos. En cada paso elige la pregunta que mejor **separa** las clases. Si es
poco profundo (3–4 niveles) se puede dibujar y leer entero: es el ejemplo clásico de modelo **interpretable por sí
mismo** (no necesita SHAP ni LIME).

## Cómo funciona
1. Para cada atributo y cada umbral posible, medir cuánto baja la **impureza** (Gini: $1 - \sum_c p_c^2$) si se parte
   el nodo ahí.
2. Elegir la mejor partición y repetir en cada hijo.
3. Parar por profundidad máxima (`max_depth`), mínimo de ejemplos por hoja, o cuando el nodo es puro.
4. La hoja predice la clase mayoritaria (y su proporción como probabilidad).

La **importancia por impureza** de un atributo = cuánta impureza bajó, sumada en todos los nodos donde se usa.

## Ejemplo
Práctica 7 (Adult): un árbol de profundidad 4 logra 0.845 de accuracy y 0.871 de AUC, solo 3 puntos debajo de
XGBoost, y se lee entero: “si no está casado y tiene ganancias de capital > 7 074 → 96 % gana > 50K”. En PubMed, un
árbol que solo ve la **posición** de la frase acierta el 69.4 % sin leerla.

## Errores comunes
- Dejarlo crecer sin límite: memoriza el entrenamiento ([[sobreajuste]]) y ya no se puede leer.
- Creer que la primera pregunta es la “causa”: es la que más separa en esos datos.
- Es inestable: cambiar unos pocos datos puede cambiar todo el árbol.

## Relacionado
[[random-forest]] · [[xgboost]] · [[explicabilidad]] · [[clasificacion]] · [[sobreajuste]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — árbol de profundidad 4 en Adult (dibujado) y “solo posición” en PubMed RCT.
