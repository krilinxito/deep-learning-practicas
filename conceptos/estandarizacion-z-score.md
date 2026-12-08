---
titulo: Estandarización (Z-score)
aliases: [Z-score, Estandarización, StandardScaler, Standardize, Puntuación z]
tags: [preprocesamiento, escalado, estadistica]
categoria: preprocesamiento
practicas: [practica1, practica2, practica5, practica7]
---

# Estandarización (Z-score)

## En una frase
Transforma cada columna numérica para que tenga **media 0 y desviación estándar 1**.

## Intuición
Un 9 en un examen fácil (promedio 8.5) vale menos que un 8 en uno difícil (promedio 5). El z-score dice **“cuántas
desviaciones estándar estás por encima o por debajo del promedio”**, y así puedes comparar cosas medidas en escalas distintas.

## Cómo funciona
$$z = \frac{x - \mu}{\sigma}$$
- Restar la [[media]] μ → centra los datos en 0.
- Dividir entre la [[desviacion-estandar|desviación estándar]] σ → la dispersión pasa a ser 1.

Interpretación: z = 0 es el promedio; z = 2 está 2σ arriba; z = −1 está 1σ abajo.

## Por qué la necesita una red neuronal
1. **Convergencia del [[descenso-del-gradiente]]:** si una columna va de 0 a 255 y otra de 0 a 1, la superficie de error es
   un valle alargado y el gradiente avanza en zigzag. Con escalas iguales, el valle es más “redondo” y se llega más rápido al
   mínimo.
2. **Saturación de activaciones:** valores grandes hacen que [[funciones-de-activacion|sigmoide o tanh]] den siempre ~1 y su
   derivada sea ~0 → la red deja de aprender.
3. **Peso inicial justo:** todas las columnas empiezan con una influencia parecida.

## Z-score vs Min-Max
Ver [[normalizacion-min-max]]. Z-score se prefiere cuando hay [[outliers]]: Min-Max los usaría como extremos (0 y 1) y
aplastaría al resto de datos en un rango pequeño.

## Cuidados
- **No** vuelve normal una distribución (ver [[distribucion-normal]]); solo la mueve y escala.
- μ y σ se calculan **solo con entrenamiento** ([[fit-y-transform]], [[fuga-de-informacion]]).
- No se aplica a columnas One-Hot (0/1) ni a la etiqueta de clasificación.

## Ejemplo
Práctica 1: HP con μ = 69.26 y σ = 25.52. Blissey (HP 255) → z = (255 − 69.26)/25.52 ≈ **7.28**; Shedinja (HP 1) → z ≈ −2.67.

## Relacionado
[[media]] · [[desviacion-estandar]] · [[normalizacion-min-max]] · [[descenso-del-gradiente]] · [[funciones-de-activacion]] · [[outliers]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — sin escalar, el F1 de la red cae de 0.70 a 0.44.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — variables de Jena y coeficientes MFCC estandarizados con estadísticas de entrenamiento.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — estandarización por canal RGB en CIFAR-10 (0 = gris medio para borrar píxeles), latidos ECG5000 ya en z-score (0 = línea plana para [[gradientes-integrados]]) y `StandardScaler` en la regresión logística de Adult.
