---
titulo: Aprendizaje supervisado
aliases: [Supervised learning, Supervisado]
tags: [fundamentos, machine-learning]
categoria: fundamentos
practicas: [practica1, practica2, practica3, practica4, practica5]
---

# Aprendizaje supervisado

## En una frase
El modelo aprende a partir de ejemplos que **ya traen la respuesta correcta** (la [[caracteristicas-y-etiqueta|etiqueta]]).

## Intuición
Es como estudiar con un examen resuelto: ves la pregunta (los datos de entrada) y la respuesta (la etiqueta), y a fuerza de
muchos ejemplos aprendes la regla. Luego te dan preguntas nuevas sin respuesta y tienes que responder tú.

## Cómo funciona
1. Tienes una tabla con columnas de entrada **X** (características) y una columna **y** (etiqueta).
2. El modelo hace una predicción ŷ para cada fila.
3. Se mide qué tan lejos está ŷ de y (función de pérdida / error).
4. El modelo ajusta sus parámetros para reducir ese error (por ejemplo con [[descenso-del-gradiente]]).
5. Se repite hasta que el error deja de bajar.

Dos subtipos según qué es **y**:
- **y es una categoría** → [[clasificacion|Clasificación]] (¿legendario sí/no?).
- **y es un número continuo** → [[regresion|Regresión]] (¿cuánto cuesta la casa?).

## Ejemplo
En la Práctica 1, cada Pokémon tiene la columna `Legendary` (True/False). Esa es la etiqueta: el modelo aprende qué
estadísticas y tipos suelen tener los legendarios.

## Pregunta clave para decidir
> **¿Existe una columna que sea la respuesta que quiero predecir?** Si sí → supervisado. Si no → [[aprendizaje-no-supervisado|no supervisado]].

## Errores comunes
- Elegir como etiqueta una columna que es un identificador o que “delata” la respuesta (ver [[fuga-de-informacion]]).
- Olvidar revisar el [[desbalance-de-clases]] de la etiqueta.

## Relacionado
[[aprendizaje-no-supervisado]] · [[clasificacion]] · [[regresion]] · [[caracteristicas-y-etiqueta]] · [[train-test-split]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]] — clasificación binaria de `Legendary`.
- [[practica2/GUIA_DUMMIES|Práctica 2]] — clasificación binaria de `Legendary`.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — clasificación multiclase de 10 prendas a partir de los píxeles.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — clasificación supervisada de imágenes (CIFAR-10 y SVHN).
- [[practica5/GUIA_DUMMIES|Práctica 5]] — regresión (Jena), clasificación binaria (IMDB) y multiclase (ICBHI) con redes recurrentes.
