---
titulo: Desbalance de clases
aliases: [Class imbalance, Clases desbalanceadas, Dataset desbalanceado]
tags: [fundamentos, preprocesamiento]
categoria: fundamentos
practicas: [practica1, practica2, practica3, practica4, practica5, practica7]
---

# Desbalance de clases

## En una frase
Cuando una clase de la etiqueta tiene **muchísimos más ejemplos** que otra.

## Intuición
Si en un salón hay 92 alumnos que no son zurdos y 8 que sí, un “adivinador” que siempre diga “no es zurdo” acierta el 92 % de
las veces… sin haber aprendido nada. El modelo tiende a ignorar la clase pequeña porque equivocarse en ella “cuesta poco”.

## Cómo se detecta
Contar cuántas filas hay de cada clase (`value_counts()`) y sacar porcentajes. Como regla práctica, si la clase minoritaria
está por debajo de ~20 %, hay que tomar medidas.

## Qué hacer
- **División estratificada** ([[train-test-split]] con `stratify=y`): entrenamiento y prueba mantienen la misma proporción.
- **Pesos por clase:** que equivocarse en la clase minoritaria “duela” más en la pérdida.
- **Sobremuestreo / submuestreo:** duplicar (o generar, p. ej. SMOTE) ejemplos de la minoritaria, o quitar de la mayoritaria.
  Siempre **solo en entrenamiento**.
- **Métricas adecuadas:** precisión, recall, F1, matriz de confusión; no solo *accuracy*.

## Ejemplo
Práctica 1: 735 no legendarios (91.9 %) vs 65 legendarios (8.1 %).

## Contraejemplo: dataset balanceado
Práctica 3 (Fashion-MNIST): 6 000 imágenes por clase en entrenamiento y 1 000 en prueba. Sin desbalance, adivinar siempre
la misma clase acierta solo el 10 %, la *accuracy* es representativa y el promedio *macro* y el *weighted* de las métricas
coinciden.

## Relacionado
[[clasificacion]] · [[train-test-split]] · [[fuga-de-informacion]]

## Aparece en
- [[practica1/GUIA_DUMMIES|Práctica 1]]
- [[practica2/GUIA_DUMMIES|Práctica 2]] — `StratifiedKFold` y F1 como métrica para elegir el modelo.
- [[practica3/GUIA_DUMMIES|Práctica 3]] — contraejemplo: dataset **perfectamente balanceado** (10 % por clase).
- [[practica4/GUIA_DUMMIES|Práctica 4]] — SVHN: el dígito 1 es el 18.9 % y el 9 el 6.4 % (≈ 3 : 1); F1 macro 0.910 vs weighted 0.918 y errores sesgados hacia el 1.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — ICBHI: Normal 52.8 %, Ambas 7.3 %; pesos de clase suavizados y F1 macro.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — ECG5000 (58 % normales vs. clases de arritmia raras, tratado con [[pesos-de-clase]], F1 macro y [[roc-auc]]) y Adult (~24 % con ingresos `> 50K`).
