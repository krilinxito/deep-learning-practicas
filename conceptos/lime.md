---
titulo: LIME
aliases: [LIME, Local Interpretable Model-agnostic Explanations, LimeTextExplainer, LimeTabularExplainer, Modelo sustituto local]
tags: [explicabilidad, herramientas]
categoria: fundamentos
practicas: [practica7]
---

# LIME

## En una frase
Explica **una** predicción de cualquier modelo perturbando la entrada muchas veces y ajustando, alrededor de ese
ejemplo, un modelo lineal simple que imite al complejo.

## Intuición
La frontera de decisión de una red es curva y complicada, pero si te acercás mucho a un punto parece una recta. LIME
mira “de cerca”: cambia un poco el ejemplo (quita palabras, cambia atributos), anota qué responde el modelo y ajusta una
recta. Los pesos de esa recta son la explicación.

## Cómo funciona
1. Generar *n* variantes del ejemplo (texto: quitar palabras al azar; tabla: muestrear valores de cada atributo).
2. Pedirle al modelo la probabilidad de cada variante.
3. Pesar cada variante por su **cercanía** al original (un núcleo exponencial).
4. Ajustar una regresión lineal ponderada (Ridge) con las variantes → un peso por palabra o atributo.

Es **agnóstico**: solo necesita una función `entrada → probabilidades` (Ribeiro et al., 2016).

## Ejemplo
Práctica 7: en **texto** (BERT, PubMed) LIME fue el método más fiel: quitar sus 3 palabras más importantes baja la
confianza 0.343 (atención: 0.156). En **tabular** (XGBoost, Adult, columnas one-hot) fue el peor: su explicación de una
persona la dominaban “ganancia_capital ≤ 0” y la ausencia de categorías raras (*pais_France = 0*), y su prueba de
borrado dio 0.151 contra 0.335 de SHAP.

## Errores comunes
- Pocas muestras: la explicación cambia de una corrida a otra (es aleatoria). Fijar `random_state` y usar ≥ 1000.
- Creer que es exacta: es una aproximación local; si el modelo es muy no lineal cerca del punto, la recta miente.
- En tablas con one-hot, las variantes pueden ser imposibles (dos categorías activas a la vez).

## Relacionado
[[explicabilidad]] · [[shap]] · [[attention-rollout]] · [[regresion]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — LIME para BERT (palabras) y para XGBoost (atributos de una persona).
