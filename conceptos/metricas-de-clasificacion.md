---
titulo: Métricas de clasificación
aliases: [Accuracy, Exactitud, Precisión, Precision, Recall, Sensibilidad, F1, F1-score, classification_report, macro avg, weighted avg, f1_score]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica2, practica3, practica4, practica5, practica6, practica7]
---

# Métricas de clasificación

## En una frase
Números que resumen **qué tan bien** clasifica un modelo, cada uno mirando un tipo de error distinto.

## Intuición
Un detector de legendarios puede fallar de dos maneras: dar una **falsa alarma** (dice legendario y no lo es) o **dejar
escapar** uno (no lo detecta). Cada métrica castiga una cosa diferente.

## Cómo funciona
Con VP, VN, FP, FN de la [[matriz-de-confusion]] (clase positiva = legendario):

| Métrica | Fórmula | Pregunta que responde |
|---|---|---|
| **Accuracy** (exactitud) | $\frac{VP + VN}{\text{total}}$ | ¿Qué proporción acertó en total? |
| **Precisión** | $\frac{VP}{VP + FP}$ | De los que dijo “legendario”, ¿cuántos lo eran? |
| **Recall** (sensibilidad) | $\frac{VP}{VP + FN}$ | De los legendarios reales, ¿cuántos encontró? |
| **F1** | $2\cdot\frac{\text{precisión}\cdot\text{recall}}{\text{precisión}+\text{recall}}$ | Equilibrio entre ambas (media armónica) |

- `classification_report` las da por clase, más el **soporte** (cuántos casos reales hay de cada clase), el promedio
  *macro* (simple entre clases) y el *weighted* (ponderado por soporte).
- La media armónica del F1 se hunde si cualquiera de las dos es baja: no se puede “hacer trampa” maximizando solo una.

## Ejemplo
Práctica 2, modelo base en prueba: 142 VN, 5 FP, 7 FN, 6 VP.
- Accuracy = 148/160 = **0.925** (parece excelente…)
- Precisión = 6/11 = **0.55**, Recall = 6/13 = **0.46**, F1 = **0.50** (…pero detecta menos de la mitad de los legendarios).
- Un modelo que siempre dice “no legendario” tendría accuracy 0.919 y F1 = 0.

## Errores comunes
- Usar solo accuracy con [[desbalance-de-clases]].
- Confundir precisión con exactitud (en inglés *precision* ≠ *accuracy*).
- Sacar conclusiones fuertes con pocas muestras positivas: con 13 legendarios, un acierto cambia el recall ~8 puntos.

## Multiclase: por clase y promedios
Con más de dos clases, cada métrica se calcula **para cada clase** (esa clase = positiva, el resto = negativa) y luego se
promedia:
- **macro:** promedio simple de las clases (todas pesan igual).
- **weighted:** ponderado por el soporte. Con clases balanceadas coincide con macro.

Práctica 3 (prueba, Keras): accuracy 0.883, F1 macro 0.882. Por clase va de **0.98 (Pantalón)** a **0.70 (Camisa)**: el
promedio esconde que una clase es mucho peor que las demás.

## Relacionado
[[matriz-de-confusion]] · [[desbalance-de-clases]] · [[clasificacion]] · [[validacion-cruzada]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — F1 de la clase legendaria como métrica principal.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — precisión, recall y F1 por clase con 10 clases; promedio macro (0.88).
- [[practica4/GUIA_DUMMIES|Práctica 4]] — precisión, recall y F1 por clase; F1 macro vs weighted en SVHN desbalanceado.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — accuracy y F1 en IMDB; F1 macro en ICBHI (accuracy engañosa por el desbalance).
- [[practica6/GUIA_DUMMIES|Práctica 6]] — accuracy y F1 macro en SNLI, comparadas con la línea base solo-hipótesis.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — terna común Accuracy, F1 macro y [[roc-auc|ROC-AUC]] en los 4 dominios, más TPR/FPR por sexo en [[sesgo-y-equidad]].
