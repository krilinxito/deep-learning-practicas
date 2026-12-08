---
titulo: Gradientes integrados (Integrated Gradients)
aliases: [Gradientes integrados, Integrated Gradients, IG, Completitud, Línea base, Baseline, Atribución por gradientes]
tags: [deep-learning, explicabilidad, atribucion]
categoria: deep-learning
practicas: [practica7]
---

# Gradientes integrados (Integrated Gradients)

## En una frase
Método de [[explicabilidad]] local basado en gradientes que atribuye la predicción de una red a cada entrada **acumulando los gradientes a lo largo del camino recto** entre una **línea base** neutra y la entrada real.

## Intuición
Mirar solo la pendiente en la cima de una colina (gradiente simple) engaña: ahí la pendiente es casi cero aunque subir esa colina haya sido lo que te llevó arriba. En cambio, si caminas paso a paso desde el suelo plano (**línea base**) hasta tu entrada real y vas sumando cuánto sube la predicción en cada tramo, repartes exactamente toda la altura ganada entre cada coordenada.

## Cómo funciona
Dada una entrada $x$, una **línea base** (*baseline*) $x'$ que representa “ausencia de señal” y la función $F$ del modelo (el *logit* de la clase objetivo):

$$\mathrm{IG}_i(x) = (x_i - x'_i) \times \int_{0}^{1} \frac{\partial F\bigl(x' + \alpha (x - x')\bigr)}{\partial x_i}\, d\alpha$$

En práctica, la integral se aproxima con una suma de Riemann de $m$ pasos (p. ej., $m = 64$ o $200$):
1. Construir $m$ entradas interpoladas $x^{(k)} = x' + \frac{k}{m}(x - x')$ para $k = 1, \dots, m$.
2. Calcular el gradiente $\nabla_x F(x^{(k)})$ en cada paso y promediarlos.
3. Multiplicar elemento a elemento por $(x - x')$.

### Dos piezas clave
- **Línea base ($x'$):** define contra qué se compara la entrada. En una imagen estandarizada suele ser 0 (gris medio); en un ECG normalizado, la **línea plana** $x' = \mathbf{0}$; en texto, el embedding de padding. Un atributo igual a la línea base ($x_i = x'_i$) recibe atribución 0.
- **Propiedad de completitud:** la suma de todas las atribuciones iguala exactamente la diferencia de salida:
  $$\sum_{i} \mathrm{IG}_i(x) = F(x) - F(x')$$
  Si el error $|\sum_i \mathrm{IG}_i(x) - (F(x) - F(x'))|$ es grande, faltan pasos $m$ en la aproximación numérica.

## Ejemplo
Práctica 7 (ECG5000): para explicar qué instantes de un latido de 140 muestras llevan a la [[rnn-bidireccional|BiLSTM]] con atención a clasificarlo como normal o arritmia, se toma como línea base la **línea plana** (vector de ceros, ya que cada latido viene normalizado con media 0) y se integran gradientes en $m = 64$ pasos (y $m = 200$ para comprobar que el error de completitud sea despreciable). Luego se contrasta en la prueba de borrado frente a oclusión de ventanas y a los pesos de atención.

## Errores comunes
- Elegir una línea base que **confunde al modelo** o coincide con características reales (p. ej., negro puro en fotos donde el objeto es negro: el objeto recibe atribución 0).
- Usar muy pocos pasos $m$ sin verificar la completitud: la integral queda mal aproximada.
- En PyTorch con GPU (cuDNN), calcular gradientes respecto a la entrada en una [[lstm]] en modo `eval()` lanza error porque cuDNN no soporta *backward* en evaluación: hay que desactivar temporalmente `torch.backends.cudnn.enabled = False` durante el cálculo.

## Relacionado
[[explicabilidad]] · [[descenso-del-gradiente]] · [[grad-cam]] · [[shap]] · [[lstm]] · [[rnn-bidireccional]] · [[series-de-tiempo]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — atribución temporal sobre latidos de ECG5000 con verificación de completitud.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — función `gradientes_integrados` y manejo de cuDNN en modo `eval()`.
