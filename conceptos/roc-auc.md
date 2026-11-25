---
titulo: Curva ROC y ROC-AUC
aliases: [ROC, ROC-AUC, AUC, Curva ROC, Área bajo la curva, roc_auc_score, One-vs-rest, Sensibilidad, Especificidad]
tags: [fundamentos, metricas]
categoria: fundamentos
practicas: [practica7]
---

# Curva ROC y ROC-AUC

## En una frase
El ROC-AUC mide qué tan bien **ordena** un modelo los ejemplos por su probabilidad: es la probabilidad de que un
positivo al azar reciba un puntaje más alto que un negativo al azar.

## Intuición
La accuracy depende del umbral (0.5). Un médico puede querer un umbral más bajo para no dejar pasar a ningún enfermo.
La curva ROC muestra **todos** los umbrales a la vez: cuánto se gana en sensibilidad a costa de falsos positivos. Si el
modelo ordena perfecto, AUC = 1; si es una moneda, AUC = 0.5.

## Cómo funciona
- Para cada umbral *t*: **TPR** = TP / (TP + FN) (sensibilidad) y **FPR** = FP / (FP + TN) (1 − especificidad).
- La curva ROC une los puntos (FPR, TPR) al bajar el umbral de 1 a 0. El **AUC** es el área debajo.
- **Multiclase** (`multi_class="ovr"`): una curva por clase contra el resto y se promedian (`average="macro"`).

Ventaja: no depende del umbral ni (mucho) del desbalance. Desventaja: un AUC alto no garantiza buena calibración ni
buen F1 en el umbral elegido.

## Ejemplo
Práctica 7: CNN 0.988 en CIFAR-10 (one-vs-rest), BERT 0.972 en PubMed, XGBoost 0.928 en Adult. En ECG5000 la
regresión logística tiene AUC 0.812 pero 0.993 en el problema binario normal/anormal: separa bien lo anormal, mal
**qué** anormalidad es.

## Errores comunes
- Pasarle la clase predicha (0/1) en vez de la probabilidad: se pierde todo el orden.
- Con desbalance muy fuerte, el AUC puede verse alto aunque la clase rara casi nunca se detecte: mirar también F1 y la
  matriz de confusión.

## Relacionado
[[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[desbalance-de-clases]] · [[sesgo-y-equidad]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — tercera métrica de todos los modelos (binaria en Adult, one-vs-rest en el resto).
