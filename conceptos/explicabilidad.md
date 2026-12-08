---
titulo: Explicabilidad (XAI) y fidelidad
aliases: [Explicabilidad, XAI, Explainable AI, Interpretabilidad, Intrínseca, Post-hoc, Fidelidad, Prueba de borrado, Deletion test, Caja negra, Atribución]
tags: [fundamentos, explicabilidad, xai]
categoria: fundamentos
practicas: [practica7]
---

# Explicabilidad (XAI) y fidelidad

## En una frase
Conjunto de técnicas para responder **por qué** un modelo tomó una decisión (o qué patrones usa en general) y verificar si esa explicación refleja realmente cómo decide el modelo.

## Intuición
Un modelo con 90 % de acierto puede estar acertando por el motivo equivocado: reconocer “barco” mirando solo el agua azul, o negar un crédito porque el estado civil delata el sexo. La explicabilidad abre la “caja negra” para auditar si el modelo usa evidencia válida o atajos peligrosos.

## Cómo funciona
Las técnicas de explicabilidad se organizan en **tres ejes**:

| Eje | Opciones | Ejemplos |
|---|---|---|
| **Cuándo** | **Intrínseca** (el modelo se lee directo) vs. **Post-hoc** (se explica después de entrenar) | [[arbol-de-decision]], regresión logística vs. [[grad-cam]], [[shap]], [[lime]] |
| **Alcance** | **Local** (un solo caso) vs. **Global** (todo el dataset) | Cascada de [[shap]], mapa [[grad-cam]] vs. resumen *beeswarm*, coeficientes globales |
| **Dependencia** | **Específica del modelo** (usa su estructura interna) vs. **Agnóstica** (solo pide predicciones) | [[grad-cam]], [[attention-rollout]], TreeSHAP vs. [[lime]], oclusión |

### Prueba de borrado (fidelidad)
Que una explicación *se vea bonita* no garantiza que sea **fiel** (que refleje lo que el modelo usa de verdad). La **prueba de borrado** (*deletion test*) lo mide de forma común en cualquier dominio:
1. Tomar la clase predicha $c$ y su probabilidad original $p_0$.
2. “Borrar” la fracción superior (p. ej. 10–20 %) de los elementos más importantes según la explicación, sustituyéndolos por un valor neutro (gris medio en imágenes, línea plana 0 en señales, omitir palabras en texto, mediana/moda en tablas).
3. Medir la caída de probabilidad $\Delta p = p_0 - p_{\text{borrado}}$ y compararla con borrar la **misma cantidad al azar**.

El cociente $\Delta p_{\text{explicación}} / \Delta p_{\text{azar}}$ indica cuántas veces más informativa es la explicación que el azar. Si es $\approx 1$, el método no está señalando lo que el modelo realmente usa.

## Ejemplo
Práctica 7: se aplica la misma prueba de borrado en los 4 dominios para comparar fidelidad sin depender de la impresión visual:
- **Visión (CIFAR-10):** borrar el 10 % y 20 % de píxeles marcados por [[grad-cam]] vs. mapa de gradientes vs. azar.
- **Series (ECG5000):** poner a 0 el 10 % y 20 % de instantes según [[gradientes-integrados]], oclusión y atención de la [[rnn-bidireccional|BiLSTM]].
- **Texto (PubMed 20k RCT):** borrar las 3 palabras principales según atención última capa, [[attention-rollout]] y [[lime]].
- **Tabular (Adult):** sustituir los 3 atributos principales según [[shap]] y [[lime]].

## Errores comunes
- Confundir **plausibilidad** (“a un humano le suena lógico”) con **fidelidad** (“el modelo de verdad depende de eso”).
- Tratar explicaciones como prueba de **causalidad**: solo muestran qué usó el modelo en los datos, no qué causa el fenómeno en el mundo real.
- Elegir un valor de borrado fuera de distribución (p. ej. negro puro en vez de la media) y confundir la caída por dato extraño con fidelidad.

## Relacionado
[[grad-cam]] · [[gradientes-integrados]] · [[attention-rollout]] · [[lime]] · [[shap]] · [[arbol-de-decision]] · [[sesgo-y-equidad]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — hilo conductor de los 4 dominios y prueba de borrado común en la Parte E.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — función `prueba_de_borrado` compartida por imágenes, series, texto y tablas.
