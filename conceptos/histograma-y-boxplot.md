---
titulo: Histograma y boxplot
aliases: [Histograma, Boxplot, Diagrama de caja, Caja y bigotes]
tags: [estadistica, visualizacion]
categoria: estadistica
practicas: [practica1, practica2, practica3, practica4, practica5]
---

# Histograma y boxplot

## Histograma
**Qué es:** divide el rango de valores en intervalos (*bins*) y dibuja una barra con cuántos datos caen en cada uno.
**Para qué:** ver la **forma** de la distribución: ¿es una campana ([[distribucion-normal]])? ¿tiene cola larga
([[asimetria]])? ¿tiene dos picos?
**Ojo:** el número de *bins* cambia mucho cómo se ve. 20–40 suele ir bien para cientos de datos.

## Boxplot (diagrama de caja y bigotes)
**Qué dibuja:**
- La **caja** va de Q1 a Q3 (el 50 % central); la línea dentro es la **mediana**. Ver [[mediana-y-cuartiles]].
- Los **bigotes** llegan hasta el último dato dentro de $Q1 - 1.5\cdot IQR$ y $Q3 + 1.5\cdot IQR$.
- Los **puntos sueltos** fuera de los bigotes son [[outliers]] según la regla de Tukey.

**Para qué:** comparar varias variables lado a lado y ver outliers de un vistazo.

## Ejemplo
Práctica 1: el histograma de HP muestra una cola larga a la derecha (Blissey, Chansey); el boxplot de HP y Defense muestra
muchos puntos por arriba.

## Relacionado
[[mediana-y-cuartiles]] · [[outliers]] · [[asimetria]] · [[distribucion-normal]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — boxplots de estadísticas y del F1 por variante de preprocesamiento.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — histograma de intensidades de 47 millones de píxeles (escala log).
- [[practica4/GUIA_DUMMIES|Práctica 4]] — histogramas de intensidad por canal RGB y de contraste por imagen.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — longitud de las reseñas, duración de los ciclos respiratorios y distribución del error en °C.
