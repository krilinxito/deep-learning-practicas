---
titulo: SHAP (valores de Shapley)
aliases: [SHAP, Valores de Shapley, Shapley values, TreeExplainer, TreeSHAP, Beeswarm, Gráfico de cascada, Waterfall, Gráfico de dependencia]
tags: [explicabilidad, herramientas]
categoria: fundamentos
practicas: [practica7]
---

# SHAP (valores de Shapley)

## En una frase
Reparte la predicción de un modelo para **una persona** entre sus atributos de forma justa, usando los valores de
Shapley de la teoría de juegos: cuánto aporta cada atributo en promedio cuando se suma a todas las combinaciones de
los demás.

## Intuición
Tres amigos comparten un taxi y hay que repartir la cuenta según cuánto la hizo subir cada uno. Depende del orden en
que se suban, así que se promedia sobre todos los órdenes posibles. SHAP hace lo mismo con los atributos: “edad” se
“sube” al modelo antes o después de “educación”, y se promedia su aporte.

## Cómo funciona
$$f(x) = \phi_0 + \sum_{j} \phi_j$$

- $\phi_0$ = **valor base** (predicción media del modelo).
- $\phi_j$ = valor SHAP del atributo *j* para esa persona: positivo empuja hacia la clase 1, negativo en contra.
- **Aditividad:** la suma reconstruye exactamente la predicción (en XGBoost, en *log-odds*).

`shap.TreeExplainer` calcula los valores **exactos** para árboles en tiempo polinomial (Lundberg y Lee, 2017; TreeSHAP,
2020). Para otros modelos hay aproximaciones (KernelSHAP, DeepSHAP).

Gráficos típicos:
- **Beeswarm** (global): un punto por persona y atributo; color = valor del atributo, eje x = SHAP.
- **Dependencia:** valor del atributo contra su SHAP (muestra efectos no lineales e interacciones).
- **Cascada** (*waterfall*, local): cómo se pasa del valor base a la predicción de una persona.

Con one-hot, cada atributo se parte en varias columnas: por la aditividad, se pueden **sumar** sus SHAP.

## Ejemplo
Práctica 7 (XGBoost en Adult): la aditividad se cumplió con error 1.2e-5. Por |SHAP| medio: estado civil 1.007,
edad 0.746, educación 0.489, ganancia de capital 0.483, sexo 0.149. La cascada de una mujer con 15 años de educación a
la que el modelo le daba 0.342: educación +1.76, ser viuda −0.75, **ser mujer −0.45**. SHAP por grupo mostró que, al
quitar la columna sexo, la brecha se mueve al estado civil (0.878 → 1.004 log-odds).

## Errores comunes
- Leer SHAP como causalidad: dice cómo usa el atributo **el modelo**, no qué pasaría en el mundo si cambiara.
- Atributos correlacionados: el crédito se reparte entre ellos de forma poco intuitiva (sexo y “Husband/Wife”).
- Comparar valores en escalas distintas (log-odds contra probabilidad).

## Relacionado
[[explicabilidad]] · [[lime]] · [[xgboost]] · [[sesgo-y-equidad]] · [[one-hot-encoding]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — SHAP de XGBoost en Adult: beeswarm, dependencia, cascada y sesgo por sexo.
