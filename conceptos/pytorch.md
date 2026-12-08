---
titulo: PyTorch
aliases: [torch, nn.Module, forward, DataLoader, TensorDataset, Tensor, backward, zero_grad, model.train, model.eval, no_grad]
tags: [herramientas, deep-learning]
categoria: herramientas
practicas: [practica3, practica4, practica5, practica6, practica7]
---

# PyTorch

## En una frase
La librería de Deep Learning de Meta, donde la red es una **clase de Python** y el bucle de entrenamiento **lo escribes
tú**, paso a paso.

## Intuición
Si [[tensorflow-keras|Keras]] es un mueble prefabricado, PyTorch es la caja de herramientas: más trabajo, pero ves y
controlas cada tornillo. Por eso se usa mucho en investigación.

## Cómo funciona
**1. La red es una clase que hereda de `nn.Module`:**
```python
class RedDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.oculta = nn.Linear(784, 256)   # capas: se declaran aquí
        self.salida = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):                   # recorrido de los datos: se escribe aquí
        return self.salida(self.relu(self.oculta(x)))
```

**2. Los datos se sirven en lotes con `DataLoader`:**
```python
conjunto = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
cargador = DataLoader(conjunto, batch_size=128, shuffle=True)
```

**3. El bucle de entrenamiento es explícito** (lo que `fit` hace escondido en Keras):
```python
modelo.train()                    # enciende el Dropout
for imagenes, etiquetas in cargador:
    optimizador.zero_grad()       # 1. borrar gradientes del lote anterior
    salidas = modelo(imagenes)    # 2. propagación hacia adelante
    perdida = funcion_perdida(salidas, etiquetas)
    perdida.backward()            # 3. retropropagación: calcula gradientes
    optimizador.step()            # 4. actualizar pesos
```

**4. Para evaluar:** `modelo.eval()` (apaga el [[dropout]]) y `with torch.no_grad():` (no guarda gradientes, más rápido).

| Pieza | Equivalente en Keras |
|---|---|
| `nn.Linear(a, b)` | `layers.Dense(b)` |
| `nn.Dropout(p)` | `layers.Dropout(p)` |
| `nn.CrossEntropyLoss()` | `"sparse_categorical_crossentropy"` + softmax en la salida |
| `torch.optim.Adam(modelo.parameters(), lr=...)` | `keras.optimizers.Adam(learning_rate=...)` |
| bucle `for epoca ...` | `modelo.fit(...)` |

## Errores comunes
- **Olvidar `zero_grad()`:** PyTorch *acumula* gradientes; sin borrarlos, cada paso mezcla los de todos los lotes.
- **Olvidar `model.eval()`** al validar: el Dropout sigue apagando neuronas y las métricas salen peores y ruidosas.
- **Poner `nn.Softmax` al final y usar `CrossEntropyLoss`:** la pérdida ya aplica softmax por dentro → softmax doble,
  gradientes más débiles. La red debe devolver *logits* (ver [[funciones-de-activacion]]).
- Etiquetas en `float` o en one-hot: `CrossEntropyLoss` espera enteros (`long`) con el número de clase.

## Relacionado
[[tensorflow-keras]] · [[red-neuronal]] · [[descenso-del-gradiente]] · [[epocas-y-lotes]] · [[dropout]] ·
[[funcion-de-perdida]]

## Aparece en
- [[practica3/GUIA_DUMMIES|Práctica 3]] — la misma DNN que en Keras, escrita como clase `nn.Module`.
- [[practica4/GUIA_DUMMIES|Práctica 4]] — `nn.Conv2d`, `nn.MaxPool2d` en `nn.Module`; datos en formato NCHW; ≈ 3 veces más lento que Keras en CPU.
- [[practica5/GUIA_DUMMIES|Práctica 5]] — `nn.RNN`, `nn.LSTM`, `nn.GRU` con `batch_first=True`; 2.5–19 veces más rápido que Keras en GPU.
- [[practica6/GUIA_DUMMIES|Práctica 6]] — única librería de la práctica (CPU): `nn.MultiheadAttention`, `pack_padded_sequence`, Hugging Face.
- [[practica7/GUIA_DUMMIES|Práctica 7]] — CNN + [[grad-cam]] (CIFAR-10), BiLSTM + atención + [[gradientes-integrados]] (ECG5000) y BERT mini con Hugging Face (PubMed 20k RCT), con *autograd* manual para explicabilidad.
