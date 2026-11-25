---
titulo: Gradientes integrados
aliases: [Gradientes integrados, Integrated Gradients, IG, Atribución, Referencia, Baseline, Completitud, Oclusión]
tags: [deep-learning, explicabilidad]
categoria: deep-learning
practicas: [practica7]
---

# Gradientes integrados

## En una frase
Un método que reparte el puntaje de una red entre los elementos de la entrada acumulando los gradientes a lo largo de
un camino recto desde una **referencia** neutra hasta la entrada real.

## Intuición
El gradiente solo dice qué pasa si se mueve la entrada “un poquito”. Si la red ya está saturada (muy segura), el
gradiente puede ser casi 0 aunque esa zona sea decisiva. Gradientes integrados “enciende” la entrada de a poco, desde
una línea plana (o una imagen gris) hasta la señal real, y suma lo que aporta cada elemento en todo el recorrido.

## Cómo funciona
Con entrada $x$, referencia $x'$ y puntaje $F$:

$$\mathrm{IG}_i(x) = (x_i - x'_i) \cdot \frac{1}{m}\sum_{k=1}^{m} \frac{\partial F\left(x' + \tfrac{k}{m}(x - x')\right)}{\partial x_i}$$

(una suma de Riemann con *m* pasos, típicamente 32–200).

**Completitud:** $\sum_i \mathrm{IG}_i(x) = F(x) - F(x')$. Sirve para comprobar que la implementación está bien: si la
suma no coincide, faltan pasos.

**Oclusión** (método hermano, agnóstico): tapar una ventana de la entrada, medir cuánto cae la probabilidad y deslizar
la ventana. No necesita gradientes, pero cuesta una pasada por cada posición.

## Ejemplo
Práctica 7 (BiLSTM en ECG5000): para los latidos normales la atribución se concentra en la caída inicial (QRS,
muestras 3–10) y para R-on-T en la caída final (120–140). La completitud se cumplió en 4 de 5 latidos con 200 pasos;
el cuarto necesitó 2 000 (11.06 → 8.69, contra 8.71). En la prueba de borrado, el 10 % de instantes que marcan los
gradientes integrados baja la confianza 0.591 y la oclusión 0.665, contra 0.053 al azar.

## Errores comunes
- Elegir mal la referencia: la atribución mide “diferencia contra la referencia”. Si la referencia ya contiene
  información de una clase, el resultado se interpreta distinto.
- Pocos pasos: la completitud no se cumple.
- LSTM de cuDNN en GPU: no permite `backward` en modo `eval`; hay que desactivar cuDNN
  (`torch.backends.cudnn.flags(enabled=False)`).

## Relacionado
[[explicabilidad]] · [[grad-cam]] · [[lstm]] · [[series-de-tiempo]] · [[shap]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — atribuciones por instante en la BiLSTM de ECG5000, con oclusión y atención.
