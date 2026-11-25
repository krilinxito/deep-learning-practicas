---
titulo: Aumento de datos (data augmentation)
aliases: [Data augmentation, Aumento de datos, Augmentation, RandomFlip, RandomCrop]
tags: [deep-learning, regularizacion, imagenes]
categoria: deep-learning
practicas: [practica4, practica5, practica7]
---

# Aumento de datos

## En una frase
Crear variaciones “nuevas” de las imágenes de entrenamiento (voltear, recortar, desplazar, cambiar el brillo) en cada época,
para que la red vea más diversidad y sobreajuste menos.

## Intuición
Un gato volteado horizontalmente sigue siendo un gato. Si la red ve cada foto siempre igual, puede memorizarla; si cada
época la ve un poco distinta, se ve obligada a aprender “qué es un gato” y no “esta foto concreta”.

## Cómo funciona
- Las transformaciones se aplican **al azar y solo en entrenamiento**; validación y prueba se dejan intactas.
- Keras: capas `layers.RandomFlip("horizontal")`, `layers.RandomTranslation(...)` al inicio del `Sequential`.
- PyTorch: `torchvision.transforms.RandomHorizontalFlip()`, `RandomCrop(32, padding=4)` en el `Dataset`.
- Es una forma de regularización, como el [[dropout]] o la [[regularizacion-l2]].

## Ejemplo
Práctica 4: no se usó (para mantener el mismo flujo de datos en Keras y PyTorch), pero queda como la mejora principal para
CIFAR-10, donde la CNN sí sobreajusta. **Ojo con SVHN:** voltear un dígito no tiene sentido (un 2 volteado no es un 2); ahí
solo valen desplazamientos o cambios de brillo pequeños.

## Errores comunes
- Aplicar aumento también a validación o prueba.
- Transformaciones que cambian la clase (voltear dígitos, rotar 180° un 6 → 9).

## Relacionado
[[sobreajuste]] · [[dropout]] · [[cnn]] · [[transfer-learning]] · [[imagenes-como-datos]]

## Aparece en
- [[practica4/GUIA_DUMMIES|Práctica 4]] — propuesto como mejora en las conclusiones.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — propuesto para ICBHI (aumento de audio).
- [[practica7/GUIA_DUMMIES|Práctica 7]] — volteo horizontal + recorte aleatorio con relleno reflejado para la CNN de CIFAR-10.
