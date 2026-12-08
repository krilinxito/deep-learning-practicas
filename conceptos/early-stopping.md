---
titulo: Early stopping (parada temprana)
aliases: [Early stopping, Parada temprana, EarlyStopping, restore_best_weights, patience, n_iter_no_change]
tags: [deep-learning, regularizacion, entrenamiento]
categoria: deep-learning
practicas: [practica2, practica3, practica4, practica5, practica6, practica7]
---

# Early stopping (parada temprana)

## En una frase
Detener el entrenamiento cuando la pérdida de **validación** deja de mejorar, y quedarse con los pesos de la mejor época.

## Intuición
Estudiar más allá de cierto punto ya no te hace entender mejor, solo memorizar las respuestas de la guía. Lo sensato es
parar cuando las notas de los exámenes de práctica dejan de subir.

## Cómo funciona
- Tras cada época se mira la pérdida de validación.
- Si no mejora durante `patience` épocas seguidas, se detiene.
- Con `restore_best_weights=True` se recuperan los pesos de la mejor época (no los de la última).

```python
parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
modelo.fit(..., validation_data=(X_val, y_val), epochs=100, callbacks=[parada])
```
En PyTorch se programa: guardar `state_dict()` cuando mejora `val_loss` y cortar el `for` tras `patience` épocas sin
mejorar.

## Ejemplo
- Práctica 2: `MLPClassifier` tiene una parada parecida **sobre la pérdida de entrenamiento** (`n_iter_no_change=10`);
  paró en la época 157.
- Práctica 3: no se usó (20 épocas fijas para comparar frameworks), pero las curvas lo justifican: sin Dropout, la mejor
  `val_loss` estaba en la época 5–7 y luego empeoró; con `restore_best_weights` se habrían conservado esos pesos. Queda
  como mejora propuesta.

## Errores comunes
- Vigilar la pérdida de **prueba**: se convierte en validación y la estimación final queda sesgada.
- `patience` muy baja: corta por una fluctuación ruidosa.
- Olvidar `restore_best_weights`: te quedas con la última época, que ya empeoró.

## Relacionado
[[sobreajuste]] · [[curvas-de-aprendizaje]] · [[conjunto-de-validacion]] · [[dropout]] · [[epocas-y-lotes]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — criterio de parada del `MLPClassifier`.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — mejora propuesta en las conclusiones.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — propuesto como mejora para entrenar CIFAR-10 más épocas.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — paciencia 5 restaurando los mejores pesos en Keras (callback) y PyTorch (manual); clave en IMDB, que sobreajusta desde la época 2–3.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — paciencia 2 sobre `val_loss` en los 5 modelos entrenados desde cero.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — paciencia 4 en CNN/MLP (CIFAR-10), paciencia 8 en BiLSTM (ECG5000) y 50 rondas en [[xgboost]] (Adult).
