---
titulo: Curvas de aprendizaje (pérdida y exactitud por época)
aliases: [Curva de pérdida, Curva de exactitud, Learning curves, Training curves, history, loss vs val_loss]
tags: [deep-learning, evaluacion]
categoria: deep-learning
practicas: [practica2, practica3, practica4, practica5, practica6, practica7]
---

# Curvas de aprendizaje

## En una frase
Gráficas de la **pérdida** y la **exactitud** en entrenamiento y en validación a lo largo de las épocas; son el
“electrocardiograma” del entrenamiento.

## Intuición
Una sola cifra final no dice *cómo* llegó la red ahí. Las curvas muestran si sigue aprendiendo, si ya se estancó o si
empezó a memorizar, y en qué época pasó.

## Cómo leerlas
| Patrón | Diagnóstico | Qué hacer |
|---|---|---|
| Ambas pérdidas bajan y están juntas | Aprende bien | Seguir / quizás más épocas |
| Ambas altas y planas | [[subajuste]] | Red más grande, más épocas, revisar escala y tasa de aprendizaje |
| Entrenamiento baja, validación se aplana | Inicio de sobreajuste, ya aprendió lo generalizable | Parar aquí ([[early-stopping]]) |
| Entrenamiento baja, validación **sube** | [[sobreajuste]] | [[dropout]], [[regularizacion-l2]], menos capacidad, parar antes |
| Muy ruidosas / saltan | Tasa de aprendizaje alta o lotes muy pequeños | Bajar `learning_rate` |

**Ojo con el Dropout:** el entrenamiento se mide con neuronas apagadas, así que puede verse **peor** que la validación al
principio. No es un error.

**Ojo con la exactitud:** la pérdida de validación puede subir mientras la exactitud se mantiene: la red acierta lo mismo
pero se vuelve demasiado segura en los errores. La pérdida avisa antes.

## Cómo se obtienen
- Keras: `historial = modelo.fit(...)`; `historial.history["loss"]`, `["val_loss"]`, `["accuracy"]`, `["val_accuracy"]`.
- PyTorch: se guardan a mano en listas dentro del bucle de épocas.
- scikit-learn (`MLPClassifier`): solo `loss_curve_` de entrenamiento → [[funcion-de-perdida]].

## Ejemplo
Práctica 3, red 256-128 + Dropout: pérdida de entrenamiento 0.65 → 0.26; validación 0.41 → ≈ 0.29–0.30, plana desde la
época ~12 (mínimo en la 16). Sin Dropout, la validación toca fondo en la época 7 (0.308) y sube hasta 0.352.

## Relacionado
[[funcion-de-perdida]] · [[sobreajuste]] · [[subajuste]] · [[early-stopping]] · [[conjunto-de-validacion]] ·
[[epocas-y-lotes]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — curva de pérdida con y sin escalado (`loss_curve_`).
- [[practica3/GUIA_DUMMIES|Práctica 3]] — curvas de Keras y PyTorch y por arquitectura.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — CIFAR-10 sin converger a las 15 épocas; SVHN aplanado desde la época 9; CNN sin Dropout con val_loss subiendo desde la época 7.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — Jena sin sobreajuste; IMDB y ICBHI con la pérdida de validación subiendo tras pocas épocas.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — curvas de los 3 traductores y los 3 clasificadores de SNLI.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — curvas de pérdida/exactitud de entrenamiento y validación de MLP y CNN (CIFAR-10) y de la BiLSTM con atención (ECG5000).
