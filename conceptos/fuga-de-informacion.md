---
titulo: Fuga de información (data leakage)
aliases: [Data leakage, Leakage, Fuga de datos]
tags: [fundamentos, evaluacion, preprocesamiento]
categoria: fundamentos
practicas: [practica1, practica2, practica3, practica4, practica5, practica6, practica7]
---

# Fuga de información (data leakage)

## En una frase
Cuando el modelo, durante el entrenamiento, recibe **información que no tendría en la vida real** (del conjunto de prueba o de
la propia respuesta), y por eso sus resultados parecen mejores de lo que son.

## Intuición
Es como ver las respuestas del examen “de reojo” mientras estudias: sacas 10, pero no aprendiste.

## Dos tipos frecuentes
1. **Fuga del conjunto de prueba:** calcular estadísticas (media, desviación, categorías, valores para imputar) usando
   **todos** los datos, incluida la prueba. Solución: [[fit-y-transform|ajustar (fit) solo con entrenamiento]].
2. **Fuga de la etiqueta:** usar una columna que contiene la respuesta de forma indirecta. Ej.: para predecir si un paciente
   tuvo cierta enfermedad, usar la columna “medicamento para esa enfermedad”.

## Ejemplo
Práctica 1: `Num` (número de Pokédex) es casi un identificador del Pokémon y los legendarios suelen estar al final de cada
generación; dejarlo permitiría al modelo “memorizar” en vez de aprender. Por eso se elimina.

## Ejemplo: duplicados entre entrenamiento y prueba
Si la misma imagen está en entrenamiento y en prueba, la red la “reconoce” y la exactitud de prueba se infla. En la
Práctica 3 se comparan las huellas (`imagen.tobytes()`) de las 10 000 imágenes de prueba con las 60 000 de
entrenamiento: **0 coincidencias**, la prueba es limpia.

## Relacionado
[[train-test-split]] · [[fit-y-transform]] · [[sobreajuste]] · [[caracteristicas-y-etiqueta]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — el pipeline la evita automáticamente en cada pliegue.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — se comprueba que ninguna imagen de prueba esté repetida en entrenamiento (0 duplicados).
- [[practica4/GUIA_DUMMIES|Práctica 4]] — búsqueda de imágenes de prueba repetidas en entrenamiento: 0 en CIFAR-10 y SVHN.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — vocabulario y normalización solo con entrenamiento; división cronológica (Jena) y por paciente (ICBHI).
- [[practica6/GUIA_DUMMIES|Práctica 6]] — split de Tatoeba **por frase inglesa** para que las traducciones de una misma frase no queden en train y prueba.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — PubMed RCT se divide **por resumen** (división oficial) para que frases de un mismo resumen no queden repartidas.
