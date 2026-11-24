---
titulo: Codificación cíclica (seno / coseno)
aliases: [Codificación cíclica, Variables cíclicas, Seno y coseno, Hora del día, Dirección del viento, Vector de viento]
tags: [preprocesamiento]
categoria: preprocesamiento
practicas: [practica5]
---

# Codificación cíclica (seno / coseno)

## En una frase
Representar una variable que “da la vuelta” (hora, día del año, ángulo) con dos columnas, seno y coseno, para que el
final del ciclo quede pegado al inicio.

## Intuición
Como número, las 23 h y las 0 h están a 23 unidades de distancia, pero en realidad son vecinas. Lo mismo pasa con 359° y
1° de dirección del viento. Si se colocan en un círculo (seno y coseno), quedan juntas.

## Cómo funciona
$$\text{sen} = \sin\!\left(2\pi \frac{t}{P}\right) \qquad \text{cos} = \cos\!\left(2\pi \frac{t}{P}\right)$$
con *P* = período (24 h, 365.24 días, 360°). Hacen falta las **dos**: el seno solo no distingue las 6 h de las 18 h.

Variante para ángulos con magnitud (viento): en vez de velocidad + dirección se usan las componentes
`x = velocidad · cos(dirección)`, `y = velocidad · sin(dirección)`. Además así se puede **promediar** (promediar
ángulos directamente da resultados absurdos).

## Ejemplo
Práctica 5 (Jena): `hora sen/cos` y `año sen/cos` a partir de la marca de tiempo, y viento → `viento x/y` y
`viento max x/y`. Pasaron de 14 a 19 variables de entrada.

## Errores comunes
- Usar solo el seno.
- Promediar direcciones en grados al remuestrear.

## Relacionado
[[series-de-tiempo]] · [[tipos-de-variables]] · [[one-hot-encoding]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — hora, día del año y viento en Weather Jena.
