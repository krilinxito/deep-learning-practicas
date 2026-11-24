---
titulo: Kernel (filtro)
aliases: [Kernel, Filtro, Filter, kernel_size, Detector de bordes, Sobel]
tags: [deep-learning, imagenes, cnn]
categoria: deep-learning
practicas: [practica4]
---

# Kernel (filtro)

## En una frase
La pequeña matriz de pesos (típicamente 3 × 3) que una [[convolucion]] desliza por la imagen; cada kernel detecta **un**
tipo de patrón.

## Intuición
Es la “plantilla” o la “lupa especializada”. Un kernel con +1 a la izquierda y −1 a la derecha responde fuerte a bordes
verticales de claro a oscuro; su transpuesto, a bordes horizontales. En procesamiento de imágenes clásico los kernels se
diseñaban a mano (Sobel, Prewitt, desenfoque); en una [[cnn]] **se aprenden** con [[descenso-del-gradiente]].

## Cómo funciona
| Kernel | Detecta |
|---|---|
| Tres filas `1 0 −1` | Bordes verticales (izquierda clara, derecha oscura) |
| Su transpuesto | Bordes horizontales |
| Todos 1/9 | Desenfoca (promedio) |

- `kernel_size=3` es el estándar: dos convoluciones 3 × 3 seguidas ven lo mismo que una 5 × 5 con menos parámetros.
- Con entradas de varios canales el kernel tiene la misma profundidad (3 × 3 × 3 en RGB, 3 × 3 × 32 si la capa anterior
  tenía 32 filtros).
- El número de **filtros** de una capa = cuántos kernels distintos aprende = cuántos [[mapa-de-caracteristicas|mapas]] produce.

## Ejemplo
Práctica 4: en la Fase 2 el kernel de bordes verticales se puso a mano y aplicado a un avión de CIFAR-10 resaltó sus
bordes verticales. En la Fase 4 se visualizaron los **32 kernels 3 × 3 × 3 aprendidos** por la primera capa de Keras:
muchos son también detectores de bordes en distintas orientaciones y otros responden a colores.

## Errores comunes
- Pensar que hay que diseñar los kernels: en una CNN se inicializan al azar y se aprenden.
- Confundir “kernel” (la matriz) con “filtro” en capas multicanal: en la práctica se usan como sinónimos.

## Relacionado
[[convolucion]] · [[mapa-de-caracteristicas]] · [[cnn]] · [[padding-y-stride]]

## Aparece en
- [[practica4/GUIA_DUMMIES|Práctica 4]] — kernel definido a mano (Fase 2) y kernels aprendidos (Fase 4).
