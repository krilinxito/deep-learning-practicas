---
titulo: Valores faltantes e imputación
aliases: [Missing values, NaN, Imputación, SimpleImputer, Datos faltantes, MCAR, MAR, MNAR]
tags: [preprocesamiento, limpieza]
categoria: preprocesamiento
practicas: [practica1, practica2, practica5, practica7]
---

# Valores faltantes e imputación

## En una frase
Celdas vacías en el dataset. **Imputar** es rellenarlas con un valor razonable.

## Por qué importan
Una [[red-neuronal]] hace multiplicaciones y sumas: un `NaN` (Not a Number) contamina todo el cálculo y el resultado también
es `NaN`. Hay que resolverlos **sí o sí** antes de entrenar.

## Primero: ¿por qué falta el dato?
| Tipo | Significado | Ejemplo |
|---|---|---|
| **MCAR** (completamente al azar) | La falta no depende de nada | Se cayó el sensor un día |
| **MAR** (al azar condicionado) | Depende de otras columnas observadas | Los jóvenes contestan menos la pregunta de ingreso |
| **MNAR / estructural** | La falta **tiene significado** | `Type2` vacío = el Pokémon tiene un solo tipo |

## Estrategias
| Estrategia | Cuándo | Riesgo |
|---|---|---|
| Eliminar filas | Pocos faltantes (<5 %) y al azar | Pierdes datos |
| Eliminar la columna | Casi todo falta y no aporta | Pierdes una variable |
| Media / mediana | Numéricas, MCAR. Mediana si hay [[outliers]] | Reduce la varianza |
| Moda | Categóricas, MCAR | Infla la categoría más común |
| **Constante** (p. ej. `"None"`, `0`) | Faltante con significado | Ninguno si el significado es real |
| Modelos (KNN, iterativo) | Datos complejos | Más costoso |

Opcional: agregar una columna indicadora “estaba_faltante” (0/1).

## Ejemplo
Práctica 1: `Type2` tiene 48.25 % faltante. Con la moda (Flying) le inventaríamos un tipo a 386 Pokémon. Se imputa con
la constante `"None"` = “sin segundo tipo”, que es la verdad.

## Relacionado
[[one-hot-encoding]] · [[fit-y-transform]] · [[media]] · [[mediana-y-cuartiles]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `SimpleImputer` dentro del pipeline para `Type2`.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — Jena: −9999 en el viento (faltantes codificados) y 88 horas sin medición interpoladas.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — Adult: `?` en clase de trabajo, ocupación y país → categoría “Desconocido”.
