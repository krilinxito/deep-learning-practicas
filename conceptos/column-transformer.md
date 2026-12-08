---
titulo: ColumnTransformer
aliases: [ColumnTransformer, Transformador por columnas, passthrough, remainder]
tags: [preprocesamiento, herramientas]
categoria: preprocesamiento
practicas: [practica2, practica7]
---

# ColumnTransformer

## En una frase
Aplica un **tratamiento distinto a cada grupo de columnas** y une los resultados en una sola matriz.

## Intuición
En una cocina, las verduras van a la tabla de picar y la carne a la parrilla; al final todo se sirve en el mismo plato.
Las numéricas van al escalador, las categóricas al imputador + One-Hot, y salen juntas.

## Cómo funciona
```python
preprocesador = ColumnTransformer([
    ("numericas", StandardScaler(), columnas_numericas),
    ("categoricas", procesador_categorico, columnas_categoricas),
])
```
- Cada entrada es `(nombre, transformador, lista_de_columnas)`. El transformador **solo ve** sus columnas.
- El transformador puede ser otro [[pipeline]] (p. ej. imputar y luego One-Hot).
- `"passthrough"` en lugar de un transformador deja las columnas **sin tocar**; `"drop"` las elimina.
- `remainder="drop"` (por defecto): las columnas no mencionadas se descartan. `remainder="passthrough"` las conserva.
- `get_feature_names_out()` devuelve los nombres finales con prefijo: `numericas__HP`, `categoricas__Type1_Bug`.

## Ejemplo
Práctica 2: 6 numéricas → [[estandarizacion-z-score|StandardScaler]] (6 columnas); `Type1`, `Type2`, `Generation` →
[[valores-faltantes|SimpleImputer]] + [[one-hot-encoding|OneHotEncoder]] (43 columnas). Total: 49.

## Errores comunes
- Olvidar una columna en las listas: con `remainder="drop"` desaparece sin aviso.
- Poner una columna en dos grupos: queda duplicada.
- Escalar columnas One-Hot por meterlas en el grupo numérico.

## Relacionado
[[pipeline]] · [[one-hot-encoding]] · [[estandarizacion-z-score]] · [[valores-faltantes]] · [[tipos-de-variables]]

## Aparece en
- [[practica2/GUIA_DUMMIES|Práctica 2]] — numéricas y categóricas procesadas por separado.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — numéricas en `"passthrough"` y categóricas con `OneHotEncoder` para árboles/XGBoost en Adult, más `StandardScaler` solo sobre las numéricas para la regresión logística.
