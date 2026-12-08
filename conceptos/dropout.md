---
titulo: Dropout
aliases: [Dropout, Abandono, Desactivación aleatoria, layers.Dropout, nn.Dropout, tasa de dropout]
tags: [deep-learning, regularizacion]
categoria: deep-learning
practicas: [practica3, practica4, practica5, practica6, practica7]
---

# Dropout

## En una frase
Técnica de regularización que, durante el entrenamiento, **apaga al azar** una fracción de las neuronas en cada paso para
que la red no dependa de unas pocas y no memorice.

## Intuición
Un equipo de trabajo donde cada día faltan al azar el 30 % de los miembros: nadie puede ser “imprescindible”, así que todos
aprenden a hacer un poco de todo. El equipo resultante es más robusto. En la red, ninguna neurona puede especializarse en
reconocer una imagen concreta del entrenamiento.

## Cómo funciona
- Con tasa `p = 0.3`, en cada lote cada neurona de la capa tiene un 30 % de probabilidad de dar salida 0.
- Las que sobreviven se multiplican por `1 / (1 − p)` para que la suma promedio no cambie (*inverted dropout*).
- **Solo en entrenamiento.** Al evaluar o predecir se usan todas las neuronas:
  - Keras lo hace solo (`fit` lo enciende; `evaluate` y `predict` lo apagan).
  - PyTorch depende de `model.train()` / `model.eval()` → [[pytorch]].
- No tiene pesos: `Dropout` aparece en `summary()` con **0 parámetros**.
- Valores típicos: 0.2–0.5 en capas densas. Muy alto → [[subajuste]].

| | [[regularizacion-l2|L2 (alpha)]] | Dropout |
|---|---|---|
| Qué hace | Castiga pesos grandes en la pérdida | Apaga neuronas al azar |
| Dónde se configura | En el optimizador/pérdida (`alpha` en sklearn) | Como una capa más |
| Efecto en las curvas | Ninguno raro | La exactitud de **entrenamiento** reportada sale **más baja** (se mide con neuronas apagadas) |

## Ejemplo
Práctica 3 (Fashion-MNIST, red 256-128, 20 épocas):

| | Brecha train − val | val_loss mínima (época) | val_loss final |
|---|---|---|---|
| Sin Dropout | 0.034 | 0.308 (7) | 0.352 ↑ |
| Dropout 0.3 | 0.020 | 0.291 (16) | 0.296 |

Sin Dropout la pérdida de validación toca fondo en la época 7 y luego **sube**; con Dropout sigue bajando casi hasta el
final.

## Errores comunes
- Evaluar en PyTorch sin `model.eval()`: las métricas salen peores y cambian en cada ejecución.
- Comparar la exactitud de entrenamiento que imprime `fit` con la de validación: la primera está “penalizada” por el
  Dropout. Para medir la brecha real se usa `evaluate` sobre el conjunto de entrenamiento.
- Poner Dropout justo antes de la capa de salida softmax con tasas altas: la salida se vuelve muy ruidosa.

## Relacionado
[[sobreajuste]] · [[regularizacion-l2]] · [[mlp]] · [[curvas-de-aprendizaje]] · [[early-stopping]] · [[tensorflow-keras]]

## Aparece en
- [[practica3/GUIA_DUMMIES|Práctica 3]] — `Dropout(0.3)` tras cada capa oculta; comparación con y sin Dropout.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — 0.25 tras cada bloque convolucional y 0.5 en la densa; sin Dropout la brecha en CIFAR-10 sube de 5.9 a 15.6 puntos.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — 0.3 sobre el último estado de la capa recurrente.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — dropout 0.1 dentro de los bloques Transformer y 0.3 en la BiLSTM.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — `Dropout(0.3)` en el MLP y antes de la capa final de la CNN (CIFAR-10), y en la BiLSTM con atención (ECG5000); desactivado con `eval()` al calcular explicaciones.
