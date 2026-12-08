---
titulo: One-Hot Encoding
aliases: [One-Hot, Variables dummy, OneHotEncoder, NominalToBinary, Label encoding, Codificación de categorías, to_categorical]
tags: [preprocesamiento, codificacion]
categoria: preprocesamiento
practicas: [practica1, practica2, practica3, practica4, practica5, practica7]
---

# One-Hot Encoding

## En una frase
Convierte una columna categórica en **varias columnas de 0 y 1**, una por categoría, con un único 1 por fila.

## Intuición
En vez de escribir “color = rojo”, marcas casillas: ☐ azul ☑ rojo ☐ verde.

## El problema que resuelve
Una red neuronal solo entiende números. La tentación es **Label Encoding**: Fire=1, Water=2, Grass=3. Pero entonces la red
“cree” que Grass > Water > Fire y que Water es el promedio de Fire y Grass. Ese **orden es falso** para variables
**nominales** (ver [[tipos-de-variables]]).

## Cómo funciona
| Type1 | → | Type1_Fire | Type1_Grass | Type1_Water |
|---|---|---|---|---|
| Fire | | 1 | 0 | 0 |
| Water | | 0 | 0 | 1 |
| Grass | | 0 | 1 | 0 |

Pasos (como en la versión nativa de la Práctica 1):
1. Encontrar las categorías únicas de la columna (y ordenarlas).
2. Para cada fila y cada categoría, poner 1 si coincide, 0 si no.

## ¿Cuándo SÍ usar Label Encoding (0, 1, 2…)?
- Variables **ordinales** (bajo < medio < alto).
- La **etiqueta** en clasificación binaria (False=0, True=1).

## Cuidados
- **Muchas categorías** (p. ej. 10 000 códigos postales) → demasiadas columnas. Alternativas: agrupar las raras en “Otro” o
  usar *embeddings* (se verán en redes).
- **Trampa de la variable dummy:** en regresión lineal clásica se elimina una columna (`drop="first"`) porque las demás
  la determinan. En redes neuronales normalmente no es necesario.
- Las categorías se aprenden con entrenamiento ([[fit-y-transform]]); en prueba puede aparecer una nueva →
  `handle_unknown="ignore"`.

## Ejemplo
Práctica 1: Type1 (18) + Type2 (19, incluye "None") + Generation (6) = **43 columnas** nuevas.

## One-hot de la etiqueta (multiclase)
En clasificación multiclase la **etiqueta** también puede ir en one-hot: la clase 9 de 10 → `[0,0,0,0,0,0,0,0,0,1]`
(`keras.utils.to_categorical(y, 10)`). Es lo que espera la pérdida `categorical_crossentropy` de Keras. En cambio
`sparse_categorical_crossentropy` (Keras) y `nn.CrossEntropyLoss` (PyTorch) usan el número de clase directamente.

## Relacionado
[[tipos-de-variables]] · [[valores-faltantes]] · [[fit-y-transform]] · [[clasificacion]] · [[weka]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `OneHotEncoder(handle_unknown="ignore")` dentro del pipeline.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — one-hot de la **etiqueta** (`keras.utils.to_categorical`) para `categorical_crossentropy`.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — `to_categorical` de las etiquetas solo para Keras.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — comparado con los embeddings: un one-hot de 20 000 palabras sería enorme y sin noción de parecido.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — `OneHotEncoder(handle_unknown="ignore")` en Adult Census Income y posterior suma de valores [[shap]] por atributo original.
