---
titulo: Optimizador Adam
aliases: [Adam, solver adam, Optimizador, learning_rate_init, Tasa de aprendizaje, torch.optim.Adam, keras.optimizers.Adam]
tags: [deep-learning, entrenamiento]
categoria: deep-learning
practicas: [practica2, practica3, practica4, practica5, practica6, practica7]
---

# Optimizador Adam

## En una frase
Una versión mejorada del [[descenso-del-gradiente]] que **ajusta el tamaño del paso de cada peso** automáticamente.

## Intuición
El descenso del gradiente básico baja la montaña con pasos del mismo tamaño en todas las direcciones. Adam recuerda hacia
dónde se venía moviendo (**inercia**) y da pasos más cortos en las direcciones donde el terreno es muy irregular y más
largos donde es suave.

## Cómo funciona
- Lleva dos promedios móviles por peso: el del gradiente (dirección, “momentum”) y el del gradiente al cuadrado (qué tan
  grande suele ser).
- El paso de cada peso ≈ `tasa_de_aprendizaje × promedio / raíz(promedio_de_cuadrados)`.
- Trabaja por **mini-lotes** (en `MLPClassifier`, `batch_size = min(200, n)`).
- Hiperparámetro principal: `learning_rate_init` (por defecto 0.001). Muy alto → oscila; muy bajo → lento.

## Ejemplo
Práctica 2: `solver="adam"`. En `GridSearchCV` se probó `learning_rate_init` = 0.001 y 0.01; el mejor modelo usó 0.001.
Aun con Adam, sin escalar las entradas la pérdida se estancó en ~0.1 (con escalado llegó a ~0.003).

## Errores comunes
- Creer que Adam hace innecesario escalar: ayuda, pero no reemplaza la [[estandarizacion-z-score]].
- Tasa de aprendizaje demasiado alta: la curva de pérdida salta en vez de bajar.

## Relacionado
[[descenso-del-gradiente]] · [[funcion-de-perdida]] · [[mlp]] · [[grid-search]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `solver="adam"` del `MLPClassifier`.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — `keras.optimizers.Adam(learning_rate=0.001)` y `torch.optim.Adam(modelo.parameters(), lr=0.001)`.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — Adam con tasa 0.001 en ambos frameworks.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — Adam 0.001 con recorte del gradiente a norma 1.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — Adam (0.001 / 0.0005) desde cero y AdamW con calentamiento en el *fine-tuning*.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — Adam 0.001 / 0.002 en CNN y BiLSTM; AdamW 1e-4 con calentamiento en BERT.
