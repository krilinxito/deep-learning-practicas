---
titulo: Sesgo y equidad en modelos
aliases: [Sesgo, Equidad, Fairness, Paridad demográfica, Igualdad de oportunidades, Tasa de selección, TPR, FPR, Atributo protegido, Variable proxy, Contrafactual]
tags: [fundamentos, explicabilidad, etica]
categoria: fundamentos
practicas: [practica7]
---

# Sesgo y equidad en modelos

## En una frase
Un modelo es **sesgado** cuando trata de forma sistemáticamente distinta a grupos de personas (por sexo, raza, edad)
sin una razón legítima; la **equidad** se mide comparando sus tasas de decisión y de error entre grupos.

## Intuición
Si en los datos históricos las mujeres ganaban menos, un modelo entrenado con ellos aprende “mujer → menos ingreso” y lo
repite en cada decisión nueva. No inventa el sesgo: lo **copia y lo automatiza**. Quitar la columna “sexo” no alcanza,
porque otras columnas lo delatan (*proxies*: rol en el hogar “Husband/Wife”, ocupación, horas trabajadas).

## Cómo funciona
Para cada grupo se mide:
- **Tasa de selección:** proporción a la que el modelo le da la clase positiva.
- **TPR** (sensibilidad): de quienes sí la merecen, a cuántos se la da.
- **FPR:** de quienes no, a cuántos se la da por error.

Criterios (no se pueden cumplir todos a la vez si las tasas reales difieren):
- **Paridad demográfica:** misma tasa de selección en todos los grupos.
- **Igualdad de oportunidades:** mismo TPR.
- **Probabilidades igualadas** (*equalized odds*): mismo TPR **y** mismo FPR.

Herramientas de diagnóstico: el **contrafactual** (cambiar solo el sexo de una persona y volver a predecir), SHAP por
grupo, y entrenar un modelo “ciego” sin el atributo protegido para ver si el sesgo se cuela por otras columnas.

## Ejemplo
Práctica 7 (XGBoost en Adult): tasa de selección 26.0 % hombres contra 8.3 % mujeres (tasas reales 30.0 % y 10.9 %);
TPR 0.668 contra 0.600; FPR 0.085 contra 0.020. Cambiar solo el sexo de una persona sube su probabilidad de 0.342 a
0.607. Un XGBoost “ciego” sin sexo ni raza tiene el mismo AUC (0.9275) y las mismas brechas: `relacion` = Husband (13 192
hombres, 1 mujer) delata el sexo.

## Errores comunes
- “Si no le doy el sexo, no puede discriminar”: los proxies lo reconstruyen.
- Mirar solo la accuracy por grupo: puede ser igual y aun así el TPR de un grupo ser mucho más bajo.
- Confundir una diferencia en la tasa real (en los datos) con un sesgo del modelo: hay que comparar las dos.

## Relacionado
[[explicabilidad]] · [[shap]] · [[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[desbalance-de-clases]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — auditoría por sexo de XGBoost en Adult Census Income.
