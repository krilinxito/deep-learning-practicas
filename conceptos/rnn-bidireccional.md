---
titulo: RNN bidireccional (BiLSTM)
aliases: [RNN bidireccional, BiLSTM, BiGRU, Bidirectional, bidirectional=True]
tags: [deep-learning, arquitecturas, secuencias]
categoria: deep-learning
practicas: [practica6, practica7]
---

# RNN bidireccional (BiLSTM)

## En una frase
Dos redes recurrentes que leen la secuencia en sentidos opuestos (izquierda→derecha y derecha→izquierda); sus estados se concatenan.

## Intuición
Para entender una palabra a veces hace falta lo que viene después (“el banco… *del parque*” vs “el banco… *me dio un préstamo*”). Una sola RNN solo conoce el pasado; la bidireccional conoce los dos lados.

## Cómo funciona
- PyTorch: `nn.LSTM(entradas, 256, batch_first=True, bidirectional=True)` → salidas de 512 (256 por dirección).
- Último estado: `ultimo_estado[0]` (adelante, leyó toda la frase) y `ultimo_estado[1]` (atrás, terminó en el
  primer token) → se concatenan.
- Doble de parámetros y de cómputo que la unidireccional.
- Solo sirve cuando se tiene la secuencia **completa** (clasificar, etiquetar), no para generar palabra a palabra.

## Ejemplo
Práctica 6: BiLSTM de 256 en SNLI (3.6 M parámetros) → 65.7 %, apenas sobre la línea base solo-hipótesis; comprimir premisa + hipótesis en un vector final le impide comparar palabra por palabra.

## Errores comunes
- Usarla en un decoder que genera: estaría “viendo el futuro”.
- Tomar `salidas[:, -1, :]` como resumen: la dirección hacia atrás en esa posición solo leyó un token.

## Relacionado
[[lstm]] · [[red-neuronal-recurrente]] · [[gru]] · [[inferencia-textual]]

## Aparece en
- [[practica6/GUIA_DUMMIES|Práctica 6]] — modelo RNN de referencia en SNLI.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — BiLSTM de 2 capas (64 unidades por dirección) con capa de atención en ECG5000.
