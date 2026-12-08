---
titulo: Matriz de confusión
aliases: [Confusion matrix, ConfusionMatrixDisplay, Verdaderos positivos, Falsos positivos, Falsos negativos]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica2, practica3, practica4, practica5, practica6, practica7]
---

# Matriz de confusión

## En una frase
Una tabla que cuenta **cuántas predicciones de cada clase fueron correctas y en qué se confundió** el modelo.

## Intuición
En lugar de un solo porcentaje, muestra los cuatro casos posibles: acertó que sí, acertó que no, falsa alarma y caso que
se le escapó.

## Cómo funciona
|  | Predicho: No legendario | Predicho: Legendario |
|---|---|---|
| **Real: No legendario** | VN (verdadero negativo) | FP (falso positivo, falsa alarma) |
| **Real: Legendario** | FN (falso negativo, se escapó) | VP (verdadero positivo) |

- Filas = realidad, columnas = predicción (convención de scikit-learn).
- La **diagonal** son los aciertos.
- De estos cuatro números salen todas las [[metricas-de-clasificacion]].

```python
ConfusionMatrixDisplay.from_predictions(y_test, prediccion, display_labels=["No legendario", "Legendario"], cmap="Blues")
```

## Ejemplo
Práctica 2, mejor modelo en prueba:

|  | Pred. No | Pred. Sí |
|---|---|---|
| **Real No** | 143 | 4 |
| **Real Sí** | 7 | 6 |

Los 4 FP resultaron ser Mega Gardevoir y tres Pokémon (Mew, Manaphy, Cresselia) que el dataset no marca como legendarios
pero que en los juegos lo son: mirar **quiénes** son los errores revela problemas en la etiqueta.

## Errores comunes
- Leer filas y columnas al revés.
- Con clases desbalanceadas, la celda VN es tan grande que el color oculta los errores de la clase pequeña: leer los
  números, no solo el color.

## Multiclase (Práctica 3)
Con 10 clases la matriz es 10 × 10: cada casilla fuera de la diagonal dice “real *i* → predicho *j*”. Lo útil es buscar las
casillas más grandes fuera de la diagonal. En Fashion-MNIST: Suéter → Abrigo (133), Camiseta → Camisa (123),
Camisa → Abrigo (91), Camisa → Camiseta (89): todas entre prendas de torso con siluetas casi iguales, lo que ya anticipaban
las imágenes promedio de la EDA.

## Relacionado
[[metricas-de-clasificacion]] · [[clasificacion]] · [[desbalance-de-clases]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — evaluación del modelo base y del mejor modelo.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — matriz 10 × 10; las confusiones se concentran entre prendas de torso.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — Perro → Gato (290) en CIFAR-10; 3 → 9 y confusiones hacia el 1 en SVHN.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — ICBHI: Normal ↔ Crepitación es la confusión dominante; “Ambas” nunca se acierta.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — matrices de 3 clases en SNLI: *Neutral* es la más confundida.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — matrices de confusión en los 4 dominios (incluidos los falsos “normales” en ECG5000 y las tasas TPR/FPR por sexo en Adult).
