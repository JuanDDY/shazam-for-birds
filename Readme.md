````markdown
## Proyecto: Clasificación de Cantos de Aves (FFT + ML)

Esta sección explica cómo ejecutar el proyecto desde cero.

### 1. Requisitos

- Python 3.9+
- Git (opcional, si clona el repositorio)

Instalar dependencias:

```bash
pip install -r requirements.txt
````

El `requirements.txt` incluye, entre otras:

* `numpy`
* `librosa`
* `soundfile`
* `scikit-learn`
* `joblib`
* `moviepy`

> Nota: si hay problemas con `pip`, usar:
> `python -m pip install -r requirements.txt`

---

### 2. Estructura de datos de entrenamiento

Crear la carpeta de datos con la siguiente estructura:

```text
data/
  aves_train/
    guacharaca/
      guacharaca.mp3
      guacharaca.MP4
    red_howler/
      XC979159 - Colombian Red Howler - Alouatta seniculus.mp3
    (otras especies)/
      ...
```

Cada subcarpeta dentro de `aves_train` es una **especie** (etiqueta).

---

### 3. Ejecutar el programa

Desde la carpeta del proyecto (donde está `main.py`):

```bash
python main.py
```

Aparecerá un menú en consola:

```text
1. Entrenar modelo (calcular y almacenar transformadas de Fourier)
2. Predecir especie de un archivo de audio
3. Salir
```

1. **Entrenar modelo**

   * Recorre `data/aves_train/`.
   * Carga los audios.
   * Calcula la STFT (Transformada de Fourier por ventanas).
   * Guarda las transformadas y entrena un modelo Random Forest.

2. **Predecir archivo**

   * Pide la ruta de un audio (por ejemplo:
     `data/aves_train/guacharaca/guacharaca.mp3`).
   * Aplica el mismo flujo (FFT + features) y devuelve la especie predicha.

---

### 4. Cambiar entre FFT de librería y FFT propia (opcional)

En el menu se selecciona con que implementacion de FFT realizar el entrenamiento del modelo (propia/numpy)

Para la clasificacion de las uevas pistas de audio se usa el mismo tipo de implementacion que para el entrenamiento.

Por defecto la implementacion se usa como propia
