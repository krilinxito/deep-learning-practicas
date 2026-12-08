---
titulo: Curva ROC y ROC-AUC
aliases: [ROC-AUC, AUC, Curva ROC, ROC, TPR, FPR, roc_auc_score, OvR macro, One-vs-Rest, Área bajo la curva]
tags: [fundamentos, evaluacion, metricas]
categoria: fundamentos
practicas: [practica7]
---

# Curva ROC y ROC-AUC

## En una frase
Métrica de evaluación para [[clasificacion]] que mide **qué tan bien ordena las probabilidades** un modelo a lo largo de **todos los umbrales de decisión posibles**, sin depender de fijar un umbral concreto como 0.5.

## Intuición
El F1 o la accuracy cambian si decides aprobar a partir de probabilidad 0.5, 0.3 o 0.7. La curva ROC barre todos los umbrales posibles de 1 a 0 y dibuja el intercambio entre “cuántos positivos reales atrapas” y “cuántas falsas alarmas das”. El **ROC-AUC** (área bajo esa curva) tiene una lectura probabilística directa: es la probabilidad de que el modelo le asigne una puntuación **más alta** a un caso positivo elegido al azar que a un caso negativo elegido al azar.

## Cómo funciona
Para cada umbral $\tau \in [0, 1]$ (predecir positivo si $p \ge \tau$), usando la [[matriz-de-confusion]]:

- **TPR** (*True Positive Rate*, sensibilidad o [[metricas-de-clasificacion|recall]]):
  $$\mathrm{TPR} = \frac{VP}{VP + FN}$$
- **FPR** (*False Positive Rate*, tasa de falsas alarmas):
  $$\mathrm{FPR} = \frac{FP}{FP + VN}$$

La **curva ROC** grafica $\mathrm{TPR}$ (eje Y) frente a $\mathrm{FPR}$ (eje X) al variar $\tau$. El **ROC-AUC** es el área bajo esa curva:
- **1.0:** separación perfecta (todos los positivos tienen mayor probabilidad que todos los negativos).
- **0.5:** equivale a la diagonal (tirar una moneda al azar).
- **< 0.5:** peor que el azar (predicciones invertidas).

### Extensión a multiclase: OvR macro
Cuando hay $C > 2$ clases, no existe una sola curva binaria. La estrategia estándar **One-vs-Rest (OvR) macro** calcula $C$ curvas ROC —tomando cada clase $c$ como positiva y las otras $C-1$ juntas como negativa— y promedia sus áreas con el mismo peso:
```python
roc_auc_score(y_real, probabilidades, multi_class="ovr", average="macro")
```
Al usar `average="macro"`, una clase minoritaria pesa tanto como una mayoritaria.

## Ejemplo
Práctica 7 evalúa **todos** los modelos de los 4 dominios con la misma terna (Accuracy, F1 macro y ROC-AUC) desde `metricas()`:
- **Binario (Adult Census Income):** `roc_auc_score(y_real, probabilidades[:, 1])`, y en ECG5000 también el AUC binario **anormal vs. normal** (`1 - P(normal)`) para medir la detección de arritmias independientemente del umbral.
- **Multiclase (CIFAR-10 con 10 clases, ECG5000 con 5 clases, PubMed con 5 secciones):** `multi_class="ovr", average="macro"`.

## Errores comunes
- Pasar a `roc_auc_score` las **clases predichas** (`0/1` de `predict`) en lugar de las **probabilidades** (`predict_proba` o *logits*): la curva queda reducida a un solo punto y el AUC subestima al modelo.
- Confiar solo en ROC-AUC bajo [[desbalance-de-clases]] extremo: cuando hay muchísimos negativos reales, un modelo puede tener FPR muy bajo (y ROC-AUC > 0.95) aunque la mayoría de sus alarmas sean falsas (precisión baja). En ese caso conviene acompañarlo con F1 y la matriz de confusión.
- Creer que un ROC-AUC alto garantiza probabilidades **calibradas**: solo mide el orden relativo, no si un “0.8” acierta el 80 % de las veces.

## Relacionado
[[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[desbalance-de-clases]] · [[clasificacion]] · [[sesgo-y-equidad]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — métrica común en los 4 dominios (binario en Adult/ECG anormal y multiclase OvR macro en CIFAR-10, ECG5000 y PubMed).
- [[practica7/GUIA_CODIGO|Guía de código P7]] — función común `metricas` con `roc_auc_score(..., multi_class="ovr", average="macro")`.
