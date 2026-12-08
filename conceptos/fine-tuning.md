---
titulo: Fine-tuning (ajuste fino) de modelos preentrenados
aliases: [Fine-tuning, Ajuste fino, Modelo preentrenado, Preentrenamiento, BERT, Hugging Face, AdamW, Warmup, Calentamiento, get_linear_schedule_with_warmup]
tags: [deep-learning, entrenamiento]
categoria: deep-learning
practicas: [practica6, practica7]
---

# Fine-tuning (ajuste fino) de modelos preentrenados

## En una frase
Tomar un modelo ya entrenado con muchísimos datos genéricos, agregarle una capa de salida para tu tarea y **seguir entrenando todos sus pesos** un poco, con una tasa de aprendizaje baja.

## Intuición
BERT ya leyó millones de frases y “sabe” inglés: sinónimos, gramática, qué palabras van juntas. Para SNLI solo hay que enseñarle la tarea, no el idioma. Es el [[transfer-learning]] aplicado a texto.

## Cómo funciona
1. Cargar: `AutoModelForSequenceClassification.from_pretrained(nombre, num_labels=3)` (agrega `classifier`
   nuevo, aleatorio) y **su** tokenizador.
2. Optimizador **AdamW** (weight decay desacoplado), tasa chica (1e-5 a 1e-4).
3. **Calentamiento** (*warmup*): la tasa sube de 0 al valor elegido en el primer ~10 % de pasos y luego baja
   linealmente. Evita que los gradientes grandes de la capa nueva arruinen los pesos preentrenados.
4. Pocas épocas (2–4): converge rápido y sobreajusta enseguida.

Variante barata: congelar el modelo y entrenar solo la capa nueva (extracción de características).

## Ejemplo
Práctica 6: BERT mini (`google/bert_uncased_L-4_H-256_A-4`, 11 M parámetros), 2 épocas, 25 min en CPU → **81.1 %** en SNLI. Un Transformer de los mismos tamaños entrenado desde cero: 70.6 % en 70 min.

## Errores comunes
- Tasa de aprendizaje de entrenamiento “desde cero” (1e-3): destruye lo aprendido (*catastrophic forgetting*).
- Tokenizar con otro vocabulario que el del modelo.
- Asustarse por el aviso `MISSING classifier.*` / `UNEXPECTED cls.*`: es lo esperado.

## Relacionado
[[transfer-learning]] · [[transformer]] · [[inferencia-textual]] · [[optimizador-adam]] · [[tokenizacion-subword]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — ajuste fino de BERT mini en SNLI.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — ajuste fino de BERT mini (2 épocas, AdamW, *warmup* lineal del 10 %) en PubMed 20k RCT con `attn_implementation="eager"`.
