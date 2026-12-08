---
titulo: Pesos de clase
aliases: [Pesos de clase, Class weights, class_weight, balanced, Pérdida ponderada, CrossEntropyLoss weight]
tags: [fundamentos, entrenamiento, desbalance]
categoria: fundamentos
practicas: [practica5, practica7]
---

# Pesos de clase

## En una frase
Multiplicar la pérdida de cada ejemplo por un peso que depende de su clase, para que equivocarse en una clase rara
“duela” más y el modelo no la ignore.

## Intuición
Si el 53 % de los ciclos son normales y el 7 % “Ambas”, un modelo que nunca dice “Ambas” pierde poco. Dándole a “Ambas”
un peso mayor, cada error en esa clase cuenta como varios errores de “Normal”.

## Cómo funciona
- **“balanced”:** $w_c = \dfrac{n}{K \cdot n_c}$ (*n* ejemplos, *K* clases, $n_c$ de la clase *c*). Clase rara → peso
  grande.
- **Suavizado:** $\sqrt{w_c}$. Compensa parte del desbalance sin sobrecorregir.
- Se calculan **solo con entrenamiento** y se aplican solo a la pérdida de entrenamiento (la de validación se mide sin
  pesos para poder compararla).

| Keras | PyTorch |
|---|---|
| `fit(..., class_weight={0: 0.69, 1: 0.97, ...})` | `nn.CrossEntropyLoss(weight=torch.tensor([...]))` |

Detalle: Keras promedia la pérdida ponderada dividiendo entre el número de ejemplos; PyTorch divide entre la suma de los
pesos. El efecto es parecido pero la escala de la pérdida no es idéntica.

## Ejemplo
Práctica 5 (ICBHI): con pesos “balanced” completos (Normal 0.44, Ambas 3.24) los modelos predecían “Ambas” de más
(precisión 0.05) y la accuracy cayó a 0.31–0.37. Con pesos suavizados (0.69 … 1.71) la accuracy subió a 0.44–0.49.

## Errores comunes
- Pesos extremos: el modelo se va al otro lado y predice demasiado las clases raras.
- Calcularlos con todo el dataset (incluida la prueba).
- Pensar que reemplazan a una buena métrica: igual hay que mirar F1 macro y la matriz de confusión.

## Relacionado
[[desbalance-de-clases]] · [[funcion-de-perdida]] · [[metricas-de-clasificacion]] · [[matriz-de-confusion]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — pesos suavizados en la clasificación de sonidos respiratorios.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — pesos inversos a la frecuencia en ECG5000 (`class_weight="balanced"` en regresión logística/Random Forest y en `CrossEntropyLoss` para la BiLSTM).
