---
titulo: División por grupos (por paciente)
aliases: [División por grupos, Group split, GroupKFold, StratifiedGroupKFold, GroupShuffleSplit, División por paciente]
tags: [fundamentos, evaluacion]
categoria: fundamentos
practicas: [practica5]
---

# División por grupos

## En una frase
Cuando varios ejemplos vienen de la misma fuente (paciente, usuario, grabación), se reparten **fuentes completas** entre
entrenamiento, validación y prueba, nunca ejemplos sueltos.

## Intuición
Si los ciclos respiratorios de un paciente están en entrenamiento y en prueba, la red puede acertar porque “reconoce al
paciente” (su forma de respirar, su estetoscopio), no porque detecte la enfermedad. Con un paciente nuevo fallaría. Es
[[fuga-de-informacion]] disfrazada.

## Cómo funciona
- `GroupShuffleSplit` / `GroupKFold`: reparten grupos completos.
- **`StratifiedGroupKFold`**: además intenta que cada parte tenga **proporciones de clase parecidas**. Importante cuando
  hay grupos muy grandes (un paciente con cientos de ciclos cambia mucho la mezcla).
- Para tres conjuntos: un primer `split` separa prueba; un segundo, sobre el resto, separa validación.

```python
divisor = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)   # 1/7 ≈ 15 % prueba
indices_resto, indices_prueba = next(divisor.split(X, y, grupos))
```

## Ejemplo
Práctica 5 (ICBHI, 126 pacientes):

| División | Prueba | Resultado |
|---|---|---|
| Pacientes al azar | 64 % normales; validación con 41 % de crepitaciones | Accuracy 0.31–0.37 |
| `StratifiedGroupKFold` | 56 % normales (aún 21 % de sibilancias vs 12 % en entrenamiento) | Accuracy 0.44–0.49 |

Aun así el F1 macro quedó ≈ 0.27: con pocos pacientes, generalizar a pacientes nuevos es lo difícil. Una división por
ciclo daría números mucho mejores… y falsos.

## Errores comunes
- `train_test_split` normal cuando hay varias muestras por individuo.
- Estratificar por clase olvidando los grupos.
- Esperar proporciones idénticas: con pocos grupos grandes no siempre es posible.

## Relacionado
[[fuga-de-informacion]] · [[train-test-split]] · [[validacion-cruzada]] · [[conjunto-de-validacion]] ·
[[desbalance-de-clases]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — división por paciente en el dataset de sonidos respiratorios.
