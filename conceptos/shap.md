---
titulo: SHAP (SHapley Additive exPlanations)
aliases: [SHAP, Valores de Shapley, Shapley values, TreeSHAP, TreeExplainer, Aditividad, Beeswarm, Cascada SHAP, Waterfall]
tags: [fundamentos, explicabilidad, xai, arboles]
categoria: fundamentos
practicas: [practica7]
---

# SHAP (SHapley Additive exPlanations)

## En una frase
Método de [[explicabilidad]] basado en teoría de juegos que reparte la predicción de cada ejemplo entre sus características según el **aporte marginal promedio** de cada una en todas las combinaciones posibles.

## Intuición
Si tres jugadores ganan un premio de 100 monedas trabajando en equipo, ¿cuánto merece cada uno? Los **valores de Shapley** calculan cuánto sube el puntaje cuando entra cada jugador a cualquier subgrupo de compañeros y promedian todos los órdenes posibles. En ML, los “jugadores” son las columnas y el “premio” es la predicción (menos la predicción promedio).

## Cómo funciona
Para un modelo $f$ y una instancia $x$ con $M$ características, el valor SHAP $\phi_i$ de la característica $i$ es:

$$\phi_i = \sum_{S \subseteq \{1,\dots,M\}\setminus\{i\}} \frac{|S|!\,(M - |S| - 1)!}{M!}\,\bigl[f(S \cup \{i\}) - f(S)\bigr]$$

### Propiedades clave
- **Aditividad (eficiencia local):** las atribuciones de todas las características suman exactamente la diferencia entre la predicción del caso y el **valor base** $\phi_0 = \mathbb{E}[f(x)]$ (la predicción media):
  $$f(x) = \phi_0 + \sum_{i=1}^{M} \phi_i$$
  En modelos de clasificación como [[xgboost]], esta suma exacta se cumple en **log-odds** (*margen* antes de la sigmoide). Además, la aditividad permite **agrupar** columnas [[one-hot-encoding|One-Hot]] sumando sus $\phi_i$ para recuperar el aporte del atributo original (p. ej., todo `estado_civil` junto).
- **TreeSHAP (`TreeExplainer`):** calcular la fórmula exacta para cualquier modelo crece como $2^M$ (inviable), pero para modelos basados en árboles ([[arbol-de-decision]], [[random-forest]], [[xgboost]]), **TreeSHAP** explota la estructura de los árboles y calcula los valores de Shapley **exactos** en tiempo polinómico (segundos para miles de filas).
- **Local y global a la vez:** cada fila tiene su propia cascada (*waterfall*), y juntar miles de filas produce una vista global: el gráfico *beeswarm* (magnitud, signo y dirección de cada variable) y gráficos de dependencia.

## Ejemplo
Práctica 7 (Adult Census Income): `shap.TreeExplainer` explica **XGBoost** sobre 3 000 personas de prueba. Se verifica numéricamente la aditividad (`base_values + values.sum(axis=1) ≈ output_margin`), se agrupan las columnas One-Hot por atributo original y se analizan:
- **Global:** *beeswarm* y dependencia de `anios_educacion` y `ganancia_capital`.
- **Local:** cascada (*waterfall*) para una mujer que sí gana `> 50K` pero el modelo rechazó.
- **Auditoría de sesgo:** SHAP del XGBoost “ciego” (sin `sexo` ni `raza`) muestra qué [[sesgo-y-equidad|variables proxy]] (`estado_civil`, `relacion_hogar`, `ocupacion`, `horas_semana`) absorben la brecha de género.

## Errores comunes
- Sumar valores SHAP en log-odds y leerlos directamente como **puntos de probabilidad**: en el centro de la sigmoide un $+0.5$ en log-odds cambia mucho la probabilidad, pero en los extremos casi nada.
- Con atributos correlacionados (p. ej. `sexo` y `relacion_hogar = Husband/Wife`), el reparto del crédito depende de cómo TreeSHAP condiciona en el camino del árbol: un valor SHAP bajo en `sexo` **no** demuestra ausencia de sesgo si el proxy absorbe su efecto.
- Olvidar agrupar las columnas One-Hot: una categoría con 15 valores parece “poco importante” si se mira cada columna binaria por separado.

## Relacionado
[[explicabilidad]] · [[lime]] · [[xgboost]] · [[random-forest]] · [[arbol-de-decision]] · [[one-hot-encoding]] · [[sesgo-y-equidad]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — explicaciones globales (*beeswarm*, dependencia), locales (cascada) y auditoría de proxies en Adult.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — `shap.TreeExplainer`, verificación de aditividad y agregación de columnas One-Hot en la Parte D.
