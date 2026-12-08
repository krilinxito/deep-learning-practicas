---
titulo: Grad-CAM
aliases: [Grad-CAM, GradCAM, Gradient-weighted Class Activation Mapping, Mapa de activación de clase, Mapa de calor CNN]
tags: [deep-learning, explicabilidad, imagenes, cnn]
categoria: deep-learning
practicas: [practica7]
---

# Grad-CAM

## En una frase
Técnica de [[explicabilidad]] específica para [[cnn|CNN]] que produce un **mapa de calor** sobre la imagen indicando qué regiones espaciales pesaron más para predecir una clase.

## Intuición
Las últimas capas convolucionales guardan mapas pequeños donde cada canal actúa como detector de una parte (“ala”, “rueda”, “agua”). Grad-CAM pregunta al gradiente **qué detectores hicieron subir el puntaje de la clase elegida** y combina esos mapas en una mancha roja sobre la foto original.

## Cómo funciona
Para una imagen y una clase objetivo $c$ (usando el *logit* $y^c$ antes de softmax) sobre los $K$ [[mapa-de-caracteristicas|mapas de características]] $A^k$ de tamaño $H \times W$ de la última capa convolucional:

1. **Pase hacia adelante:** guardar los mapas $A^k$ y el puntaje $y^c$.
2. **Gradiente por mapa:** calcular $\frac{\partial y^c}{\partial A^k_{ij}}$ (cuánto subiría $y^c$ si subiera la activación en la celda $(i, j)$).
3. **Peso de cada canal (Global Average Pooling del gradiente):**
   $$\alpha_k^c = \frac{1}{H \cdot W} \sum_{i=1}^{H} \sum_{j=1}^{W} \frac{\partial y^c}{\partial A^k_{ij}}$$
4. **Combinación positiva y reescalado:**
   $$L_{\text{Grad-CAM}}^c = \mathrm{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c \, A^k\right)$$
   El $\mathrm{ReLU}$ descarta aportes negativos (regiones que favorecen *otras* clases). Luego el mapa $H \times W$ se agranda con interpolación bilineal al tamaño de la imagen original y se normaliza a $[0, 1]$.

A diferencia de un **mapa de gradientes puro** ($|\partial y^c / \partial x|$ sobre los píxeles, que suele verse muy ruidoso), Grad-CAM es suave, coherente por objetos y no requiere reentrenar ni modificar la arquitectura.

## Ejemplo
Práctica 7 (CIFAR-10): la CNN de 3 bloques entrega **128 mapas de $8 \times 8$** en su último bloque mediante el método `mapas_y_logits`. Grad-CAM calcula $\alpha_k$ promediando los gradientes en los 64 puntos, combina los 128 mapas con $\mathrm{ReLU}$ y los escala de $8 \times 8$ a $32 \times 32$. Al superponerlo sobre fotos de aciertos y errores, permite detectar si la red mira al objeto o al fondo (cielo azul en *avión*, agua en *barco*), lo que luego se contrasta con la prueba de “tapar el centro” y la prueba de borrado.

## Errores comunes
- Calcular el gradiente sobre la **probabilidad después de softmax** en vez del *logit* $y^c$: cuando la confianza es cercana a 1, el softmax se satura y los gradientes casi se anulan.
- Aplicarlo a una capa demasiado temprana (solo marca bordes genéricos) o a un mapa de $1 \times 1$ (ya no queda información espacial).
- Olvidar poner el modelo en modo `eval()` antes de explicarlo ([[batch-normalization]] y [[dropout]] alterarían las activaciones).

## Relacionado
[[explicabilidad]] · [[cnn]] · [[mapa-de-caracteristicas]] · [[convolucion]] · [[descenso-del-gradiente]] · [[batch-normalization]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — explicación visual de la CNN en CIFAR-10 y comparación contra mapa de gradientes en la prueba de borrado.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — implementación manual de `grad_cam` sobre `mapas_y_logits`.
