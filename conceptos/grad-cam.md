---
titulo: Grad-CAM y mapas de gradientes
aliases: [Grad-CAM, CAM, Class Activation Map, Saliency map, Mapa de gradientes, Mapa de saliencia, Mapa de calor]
tags: [deep-learning, explicabilidad, vision]
categoria: deep-learning
practicas: [practica7]
---

# Grad-CAM y mapas de gradientes

## En una frase
Un mapa de calor que muestra **en qué zona de la imagen** se apoyó una CNN para decir una clase, calculado con los
gradientes de esa clase respecto de los mapas de características de la última capa convolucional.

## Intuición
Los [[mapa-de-caracteristicas|mapas de características]] de la última capa todavía saben **dónde** está cada cosa (son
de 8×8 en vez de 32×32, pero conservan la posición). Cada mapa detecta algo (una rueda, un ala, cielo azul). Grad-CAM
pregunta: “si este mapa se encendiera un poco más, ¿subiría el puntaje de *avión*?”. Los mapas que más ayudan se suman
con más peso, y el resultado es un mapa de 8×8 que se agranda y se pinta sobre la foto.

## Cómo funciona
Con los mapas $A^k$ (k = 1…128) y el puntaje (logit) $y^c$ de la clase *c*:
1. Gradiente $\partial y^c / \partial A^k$ (con autograd).
2. Peso de cada mapa: $\alpha_k^c = \frac{1}{Z}\sum_{i,j} \partial y^c / \partial A^k_{ij}$ (promedio espacial).
3. $L^c = \mathrm{ReLU}\left(\sum_k \alpha_k^c A^k\right)$: el ReLU deja solo lo que empuja **a favor** de la clase.
4. Interpolar a la resolución de la imagen y normalizar a [0, 1].

Con *global average pooling* + una capa lineal, Grad-CAM coincide con el **CAM** original (Zhou et al., 2016).

**Mapa de gradientes** (*saliency*, Simonyan et al., 2013): $|\partial y^c / \partial x|$ en cada píxel de la entrada.
Resolución completa, pero ruidoso y salpicado (mide sensibilidad local, no contribución).

## Ejemplo
Práctica 7 (CNN de CIFAR-10, 85.5 % de accuracy): en los aciertos el calor cae sobre el objeto (cornamenta del ciervo,
cara del gato). En un error, un gato delante de un monitor se predice “camión” y el Grad-CAM está sobre el monitor;
otro “error” es una rana mal etiquetada como gato. Borrando el 10 % de la foto que marca Grad-CAM (por parches de 4×4)
la confianza baja 0.287, contra 0.122 al azar; el mapa de gradientes es menos fiel (0.224) y casi ilegible.

## Errores comunes
- Usar la probabilidad (después del softmax) en vez del logit: el gradiente se “satura” cuando la red está muy segura.
- Calcularlo sobre una capa temprana: los mapas son de alta resolución pero detectan bordes, no objetos.
- Olvidar que la resolución real es la de la última capa (8×8): el mapa agrandado se ve suave pero es grueso.

## Relacionado
[[explicabilidad]] · [[cnn]] · [[mapa-de-caracteristicas]] · [[gradientes-integrados]] · [[descenso-del-gradiente]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — Grad-CAM a mano sobre la CNN de CIFAR-10, aciertos y errores.
