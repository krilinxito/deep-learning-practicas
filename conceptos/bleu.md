---
titulo: BLEU (y chrF)
aliases: [BLEU, Bilingual Evaluation Understudy, sacreBLEU, chrF, n-gramas, Brevity penalty, Métrica de traducción]
tags: [metricas, texto]
categoria: metricas
practicas: [practica6]
---

# BLEU (y chrF)

## En una frase
Métrica de traducción automática (0–100) que mide cuántos **n-gramas** (secuencias de 1 a 4 palabras) de la traducción aparecen en una o más traducciones de referencia.

## Intuición
Si la traducción comparte muchas palabras sueltas con la referencia, el vocabulario es bueno. Si además comparte pares, tríos y cuartetos seguidos, el orden y la fluidez también lo son.

## Cómo funciona
$$\mathrm{BLEU} = BP \cdot \exp\!\Big(\tfrac14\sum_{n=1}^{4}\log p_n\Big)$$
- $p_n$: **precisión modificada** de n-gramas (cada n-grama cuenta como máximo las veces que aparece en una
  referencia), calculada sobre **todo el corpus**.
- $BP$: penalización por brevedad, si la traducción es más corta que la referencia (si no, traducir solo “el” daría
  precisión perfecta).
- **Varias referencias:** un n-grama cuenta si está en cualquiera → más justo cuando hay muchas traducciones válidas.
- Orientación: < 10 casi inútil, 20–30 se entiende la idea, 30–40 buena, > 40 de alta calidad (depende del dataset).
- **sacreBLEU** fija la tokenización para que los números sean comparables entre trabajos.
- **chrF:** F-score sobre n-gramas de **caracteres**; premia coincidencias parciales (“hablaba” / “hablaban”).

## Ejemplo
Práctica 6, prueba de Tatoeba con hasta 24 referencias por frase: Seq2Seq 21.1, + atención 34.3, Transformer 42.7 (chrF 41.7 / 56.2 / 62.6). *“volveré a las 6:00”* es correcta pero pierde puntos frente a *“seis y media”*.

## Errores comunes
- Promediar BLEU por frase en vez de calcularlo sobre el corpus (son métricas distintas).
- Comparar BLEU entre datasets o tokenizaciones distintas.
- Creer que BLEU mide significado: castiga sinónimos y paráfrasis.

## Relacionado
[[decodificacion-voraz]] · [[seq2seq]] · [[metricas-de-clasificacion]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — métrica principal de la traducción, total y por longitud de frase.
