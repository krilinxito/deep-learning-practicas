---
titulo: Características (X) y etiqueta (y)
aliases: [Features, Target, Label, Clase, Variable objetivo, X e y]
tags: [fundamentos, machine-learning]
categoria: fundamentos
practicas: [practica1, practica2, practica3]
---

# Características (X) y etiqueta (y)

## En una frase
Las **características** (X) son las columnas que el modelo usa como entrada; la **etiqueta** (y, *target*, clase) es la
columna que queremos predecir.

## Intuición
Si quieres adivinar si un Pokémon es legendario, miras sus estadísticas y tipos (X) para decidir “legendario sí/no” (y).

## Cómo elegir la etiqueta
1. ¿Qué pregunta quiero responder? → la columna que es la respuesta es la etiqueta.
2. ¿Hay señal? → las demás columnas deberían estar relacionadas con ella.
3. ¿Tiene sentido en el mundo real? → en uso real, ¿tendré X pero no y? (si no, no tiene sentido predecirla).

## Cómo elegir las características
- Quitar **identificadores** (IDs, nombres): no describen nada y causan [[sobreajuste]].
- Quitar columnas que “delatan” la etiqueta: [[fuga-de-informacion]].
- Convertir todo a números: [[one-hot-encoding]], [[estandarizacion-z-score]].

## Ejemplo
Práctica 1: X = HP, Attack, Defense, SpAtk, SpDef, Speed, Type1, Type2, Generation. y = Legendary. Se quitaron Num y Name.

## En imágenes
Cada **píxel** es una característica: una imagen 28 × 28 aplanada da 784 columnas. La etiqueta es la clase de la imagen.
Ver [[imagenes-como-datos]].

## Relacionado
[[aprendizaje-supervisado]] · [[clasificacion]] · [[fuga-de-informacion]] · [[tipos-de-variables]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — X crudo (9 columnas) que entra al pipeline e y = `Legendary` (0/1).
- [[practica3/GUIA_DUMMIES|Práctica 3]] — X = 784 píxeles de cada imagen aplanada; y = número de prenda (0–9).
