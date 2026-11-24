---
titulo: Valores atípicos (outliers)
aliases: [Outliers, Atípicos, Anomalías, Regla de Tukey, Regla IQR]
tags: [estadistica, preprocesamiento, limpieza]
categoria: preprocesamiento
practicas: [practica1, practica2]
---

# Valores atípicos (outliers)

## En una frase
Datos que se alejan mucho del resto.

## Cómo detectarlos
1. **Regla IQR (Tukey):** es outlier si está fuera de $[Q1 - 1.5\cdot IQR,\; Q3 + 1.5\cdot IQR]$. Robusta, no supone
   normalidad. Ver [[mediana-y-cuartiles]].
2. **Z-score:** |z| > 3. Supone datos aproximadamente [[distribucion-normal|normales]].
3. **Visual:** puntos sueltos en un [[histograma-y-boxplot|boxplot]].

## La pregunta importante: ¿es un error o es real?
| Caso | Ejemplo | Qué hacer |
|---|---|---|
| **Error** de captura | Edad = 250 años, HP negativo | Corregir o tratar como [[valores-faltantes|faltante]] |
| **Real** y raro | Blissey con HP 255 | **Conservar**; usar técnicas robustas |
| Real pero dañino para el modelo | Un sueldo de 1 000 millones | Recortar (*clipping*/*winsorizing*) o aplicar logaritmo |

## Ejemplo
Práctica 1: HP tiene 19 outliers por IQR, Defense 13. Todos son valores válidos del juego (1–255) y muchos son legendarios
(¡la clase que queremos detectar!). Eliminarlos borraría justo la información más útil → se conservan.

## Relacionado
[[mediana-y-cuartiles]] · [[estandarizacion-z-score]] · [[normalizacion-min-max]] · [[asimetria]] · [[histograma-y-boxplot]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — se conservan; detección con IQR en el EDA.
