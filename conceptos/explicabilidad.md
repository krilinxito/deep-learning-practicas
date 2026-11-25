---
titulo: Explicabilidad de la IA (XAI)
aliases: [Explicabilidad, XAI, Interpretabilidad, Explainable AI, Fidelidad de una explicación, Prueba de borrado, Deletion test, Atajo, Shortcut learning]
tags: [fundamentos, explicabilidad]
categoria: fundamentos
practicas: [practica7]
---

# Explicabilidad de la IA (XAI)

## En una frase
El conjunto de técnicas para responder **por qué** un modelo tomó una decisión, y así poder revisar si la tomó por un
motivo razonable o por un **atajo**.

## Intuición
Un modelo con 95 % de acierto puede estar “haciendo trampa”: reconocer barcos por el agua del fondo, o negar un crédito
por el sexo de la persona. La métrica no lo muestra; la explicación sí. En decisiones críticas (medicina, finanzas) no
alcanza con acertar: hay que poder justificar cada decisión ante un médico, un cliente o un regulador.

## Cómo funciona
Tres ejes para clasificar los métodos:

| Eje | Opciones | Ejemplos |
|---|---|---|
| ¿De dónde sale? | **Intrínseca** (el modelo ya es legible) / **post-hoc** (se calcula después) | Árbol de decisión, coeficientes de una regresión / [[shap]], [[lime]], [[grad-cam]] |
| ¿Mira dentro? | **Específica del modelo** (usa gradientes o pesos) / **agnóstica** (solo entrada → salida) | [[grad-cam]], [[gradientes-integrados]], atención / [[lime]], oclusión, KernelSHAP |
| ¿Alcance? | **Local** (una predicción) / **global** (el modelo entero) | Cascada SHAP de una persona / importancia por permutación, beeswarm |

**Plausible no es lo mismo que fiel.** Una explicación puede “verse bien” a un humano y no reflejar lo que el modelo
usa. Para medir la **fidelidad** se usa la **prueba de borrado** (*deletion test*):
1. Para cada ejemplo, ordenar los elementos (píxeles, instantes, palabras, atributos) según la importancia que da el
   método.
2. Borrar (poner en un valor neutro) el k % más importante y medir cuánto cae la probabilidad de la clase predicha.
3. Comparar con borrar la misma cantidad **al azar**. Si la caída es mucho mayor, la explicación señala lo que el
   modelo realmente usa.

## Ejemplo
Práctica 7: la misma prueba de borrado en los cuatro dominios (caída de la probabilidad de la clase predicha):

| Dominio | Método | Lo más importante | Al azar | Lo menos importante |
|---|---|---|---|---|
| CIFAR-10 (20 % de la foto) | Grad-CAM | 0.496 | 0.270 | 0.050 |
| ECG5000 (10 % del latido) | Oclusión / atención | 0.665 / 0.357 | 0.053 | −0.038 / 0.043 |
| PubMed RCT (3 palabras) | LIME / atención | 0.343 / 0.156 | 0.035 | −0.031 / 0.001 |
| Adult (3 atributos) | SHAP / LIME | 0.335 / 0.151 | 0.052 | −0.038 / −0.009 |

Además mostró un **atajo** (la CNN reconoce pájaros y camiones con el centro de la foto tapado), **errores del
dataset** (una rana etiquetada “gato”) y un **sesgo** (cambiar solo el sexo de una persona sube su probabilidad de
0.342 a 0.607).

## Errores comunes
- Tomar un mapa de calor lindo como prueba: hay que medir la fidelidad.
- Confundir “el modelo usa X” con “X causa la etiqueta”: la explicación describe al modelo, no al mundo.
- Borrar con un valor que el modelo nunca vio (p. ej. negro puro): la caída puede deberse a que la entrada se volvió
  rara (*fuera de distribución*), no a que se borró algo importante.

## Relacionado
[[grad-cam]] · [[gradientes-integrados]] · [[attention-rollout]] · [[lime]] · [[shap]] · [[sesgo-y-equidad]] ·
[[arbol-de-decision]] · [[mecanismo-de-atencion]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — explicabilidad en visión, series, texto y tabular, con prueba de borrado común.
