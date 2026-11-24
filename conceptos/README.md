---
titulo: Cómo está organizado este vault
tags: [meta]
categoria: meta
---

# Vault de conceptos

Cada archivo `.md` de esta carpeta es **un concepto**. Las prácticas (`practica1/`, `practica2/`, …) enlazan aquí cuando usan
un concepto, y los conceptos se enlazan entre sí. Así se forma un grafo de conocimiento.

## Cómo abrirlo en Obsidian
Abre la carpeta **`practicas/`** completa como vault (no solo `conceptos/`). Así los enlaces de las guías de cada práctica
hacia los conceptos funcionan.

## Convenciones (útiles para la app que construirás)

**Nombre de archivo:** `kebab-case`, sin acentos ni espacios (`estandarizacion-z-score.md`). Es el **ID** del concepto.

**Enlaces:** formato wiki `[[id-del-concepto]]` o `[[id-del-concepto|Texto visible]]`. Cada enlace es una **arista** del grafo.

**Frontmatter (YAML) de cada nota:**

```yaml
---
titulo: Estandarización (Z-score)        # nombre legible
aliases: [Z-score, StandardScaler]      # otros nombres con los que aparece
tags: [preprocesamiento, estadistica]   # para filtrar/colorear
categoria: preprocesamiento             # una sola: fundamentos | estadistica | preprocesamiento | deep-learning | herramientas | meta
practicas: [practica1]                  # en qué prácticas aparece (se va ampliando)
---
```

**Estructura del cuerpo de cada nota:**
1. `## En una frase` — definición corta.
2. `## Intuición` — explicación sin fórmulas.
3. `## Cómo funciona` — fórmula / pasos.
4. `## Ejemplo` — con datos de alguna práctica.
5. `## Errores comunes` — lo que suele salir mal.
6. `## Relacionado` — enlaces a otros conceptos.
7. `## Aparece en` — enlaces a las prácticas.

Para parsearlo en la app: leer el YAML del frontmatter, extraer los `[[...]]` del cuerpo con la regex `\[\[([^\]|#]+)` y
cada coincidencia es una arista `archivo_actual -> coincidencia`.

Índice general: [[00-indice]]
