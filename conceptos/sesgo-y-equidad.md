---
titulo: Sesgo algorítmico y equidad (Fairness)
aliases: [Sesgo y equidad, Fairness, Equidad, Paridad demográfica, Igualdad de oportunidades, Equal Opportunity, Demographic Parity, Variables proxy, Proxy, Falacia de ceguera al atributo, Fairness through unawareness, Contrafactual, Explicación contrafactual]
tags: [fundamentos, etica, equidad, explicabilidad]
categoria: fundamentos
practicas: [practica7]
---

# Sesgo algorítmico y equidad (Fairness)

## En una frase
Estudio de si un modelo trata de forma **sistemáticamente desigual** a grupos sensibles (por sexo, raza, edad…) y cómo medir, diagnosticar y mitigar esas brechas en decisiones críticas.

## Intuición
Si entrenas un modelo con datos históricos de un mundo desigual (p. ej. el censo de 1994, donde menos mujeres tenían salarios altos), el modelo aprende y automatiza esa desigualdad. Quitar la columna “sexo” no resuelve el problema: otras columnas como el estado civil, el rol en el hogar o la ocupación siguen delatando el sexo del solicitante.

## Cómo funciona
Sea $A$ un atributo sensible (p. ej. sexo), $Y \in \{0, 1\}$ la etiqueta real y $\hat{Y} \in \{0, 1\}$ la predicción del modelo:

| Criterio | Fórmula | Qué exige |
|---|---|---|
| **Paridad demográfica** | $P(\hat{Y}=1 \mid A=a) = P(\hat{Y}=1 \mid A=b)$ | Misma **tasa de selección** (proporción de aprobados) en ambos grupos |
| **Igualdad de oportunidades** | $P(\hat{Y}=1 \mid Y=1, A=a) = P(\hat{Y}=1 \mid Y=1, A=b)$ | Mismo **TPR** ([[metricas-de-clasificacion|recall]]): entre quienes sí califican, la misma proporción es aprobada |
| **Igualdad de probabilidades** (*Equalized Odds*) | Igual TPR **y** igual FPR entre grupos | Misma tasa de aciertos positivos y de falsas alarmas |

### Tres conceptos clave al auditar un modelo
- **Variables proxy y falacia de la ceguera al atributo (*fairness through unawareness*):** eliminar el atributo sensible (`sexo`, `raza`) del entrenamiento **no** elimina el sesgo si existen **variables proxy** fuertemente correlacionadas con él (p. ej. `relacion_hogar = Husband/Wife`, `ocupacion`, `horas_semana`, código postal). El modelo reconstruye el atributo a través de los proxies y mantiene brechas casi idénticas.
- **Explicaciones contrafactuales:** responden “¿qué pasaría si a *esta misma persona* le cambiáramos solo un atributo?” (p. ej. cambiar `sexo` de mujer a hombre manteniendo edad, educación y horas, o qué cambio mínimo en educación/horas haría cambiar la decisión). Son directas y comprensibles para una persona afectada.
- **Tensión matemática entre métricas:** cuando la tasa real $P(Y=1 \mid A)$ difiere entre grupos, es matemáticamente imposible satisfacer a la vez paridad demográfica, igualdad de oportunidades y calibración perfecta (salvo en modelos perfectos o triviales). Elegir qué criterio priorizar es una decisión ética y de dominio, no solo técnica.

## Ejemplo
Práctica 7 (Adult Census Income, decisión financiera):
1. Se miden por sexo la tasa real de `> 50K`, la tasa de selección (**paridad demográfica**), el **TPR** (**igualdad de oportunidades**) y el **FPR** del [[xgboost]].
2. **Contrafactual:** se toma una mujer que sí gana `> 50K` pero el modelo rechazó y se evalúa su probabilidad cambiando el sexo (y el rol coherente en el hogar).
3. **XGBoost “ciego”** (sin `sexo` ni `raza`): apenas cambia la brecha; comparando los valores [[shap]] medios por sexo del modelo ciego, se ve exactamente qué variables proxy absorbieron el peso del sexo.

## Errores comunes
- Creer que quitar las columnas sensibles (`sexo`, `raza`) garantiza un modelo justo (falacia de ceguera al atributo).
- Evaluar solo el desempeño global (accuracy o [[roc-auc]] total) sin desagregar errores (TPR, FPR, tasa de selección) por subgrupos.
- Hacer un contrafactual cambiando `sexo` de `Female` a `Male` pero dejando `relacion_hogar = Wife`, creando una combinación incoherente fuera de distribución.

## Relacionado
[[explicabilidad]] · [[shap]] · [[metricas-de-clasificacion]] · [[matriz-de-confusion]] · [[roc-auc]] · [[desbalance-de-clases]] · [[inferencia-textual]]

## Aparece en
- [[practica7/GUIA_DUMMIES|Práctica 7]] — auditoría de equidad por sexo, contrafactual y XGBoost “ciego” con análisis de proxies en Adult.
- [[practica7/GUIA_CODIGO|Guía de código P7]] — `metricas_por_grupo`, contrafactual de sexo y comparación SHAP del modelo ciego en la Parte D.
