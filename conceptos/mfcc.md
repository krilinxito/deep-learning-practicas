---
titulo: Audio como datos y MFCC
aliases: [MFCC, Mel-frequency cepstral coefficients, Coeficientes cepstrales, Espectrograma, Frecuencia de muestreo, Sample rate, librosa, Audio]
tags: [preprocesamiento, sonido]
categoria: preprocesamiento
practicas: [practica5]
---

# Audio como datos y MFCC

## En una frase
Un audio es una secuencia larguísima de amplitudes; los **MFCC** la resumen en una secuencia corta de vectores (uno cada
pocos milisegundos) que describen el **timbre** del sonido en ese instante.

## Intuición
Un segundo de audio a 44 100 Hz son 44 100 números: demasiado largo para una RNN. En cambio, el oído humano percibe el
sonido como “qué frecuencias suenan y con qué fuerza” en cada momento. Los MFCC imitan eso: cortan el audio en ventanitas,
miran su espectro con una escala de frecuencias parecida a la del oído (escala **mel**) y lo comprimen en ~20 números.

## Cómo funciona
1. **Frecuencia de muestreo:** cuántas muestras por segundo. Se **remuestrea** todo a una común (`librosa.load(sr=4000)`).
   Por Nyquist, a 4 000 Hz se conservan frecuencias hasta 2 000 Hz (suficiente para sonidos pulmonares).
2. **Espectrograma:** FFT por ventanas (`n_fft=256` muestras = 64 ms, avanzando `hop_length=128` = 32 ms) → energía por
   frecuencia y tiempo.
3. **Banco de filtros mel + logaritmo:** agrupa frecuencias como el oído y comprime el rango de energías.
4. **DCT:** se quedan los primeros coeficientes (`n_mfcc=20`). El primero ≈ volumen; los demás, forma del espectro.

Resultado: `(pasos de tiempo, 20)` → secuencia para la [[red-neuronal-recurrente]]. Se estandariza cada coeficiente con
estadísticas de entrenamiento (escalas muy distintas: el primero ≈ −500).

## Ejemplo
Práctica 5 (ICBHI): ciclos respiratorios de 5 s a 4 kHz = 20 000 muestras → **157 pasos × 20 MFCC**. En el espectrograma la
**crepitación** se ve como chasquidos verticales de banda ancha y la **sibilancia** como líneas horizontales (tonos)
entre 200 y 400 Hz.

## Errores comunes
- Mezclar audios con distinta frecuencia de muestreo sin remuestrear (mismos MFCC significan cosas distintas).
- Normalizar con estadísticas de todos los audios → [[fuga-de-informacion]].
- Ignorar el efecto del micrófono/equipo: el mismo sonido grabado con otro estetoscopio da MFCC distintos (en ICBHI el
  acierto iba de 0.39 a 0.72 según el equipo).

## Relacionado
[[red-neuronal-recurrente]] · [[padding-de-secuencias]] · [[estandarizacion-z-score]] · [[imagenes-como-datos]] ·
[[division-por-grupos]]

## Aparece en
- [[practica5/GUIA_DUMMIES|Práctica 5]] — sonidos respiratorios ICBHI convertidos a secuencias de MFCC.
