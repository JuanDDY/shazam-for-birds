#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Flujo completo para:
1) Entrenar un modelo de clasificacion de cantos de aves
   - Carga audios (mp3/mp4/...)
   - Calcula espectrogramas via FFT
   - Almacena las transformadas de Fourier
   - Extrae features simples y entrena un modelo
2) Predecir la especie dada la ruta de un nuevo archivo

Requisitos:
    pip install librosa soundfile scikit-learn joblib moviepy numpy
"""

import os
from pathlib import Path
import sys
import numpy as np
import librosa
from moviepy import VideoFileClip
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

# -----------------------------
# CONFIGURACIoN GLOBAL
# -----------------------------

# Carpeta de datos de entrenamiento (modificala segun tu estructura)
DATA_TRAIN_DIR = Path("aves_train")

# Carpeta donde guardaremos las transformadas de Fourier
FOURIER_CACHE_DIR = Path("fourier_cache")

# Rutas para guardar el modelo y utilidades
MODEL_PATH = Path("modelo_aves.pkl")
SCALER_PATH = Path("scaler_aves.pkl")
LABELENC_PATH = Path("labels_aves.pkl")

AUDIO_EXTS = (".mp3", ".wav", ".flac", ".m4a", ".mp4")

SR_OBJETIVO = 16000  # frecuencia de muestreo objetivo
N_FFT = 1024
HOP_LENGTH = 512


# -----------------------------
# FUNCIONES DE AUDIO
# -----------------------------

def listar_archivos_entrenamiento(base_dir: Path):
    """
    Devuelve una lista de (ruta_archivo, etiqueta) asumiendo que:
    base_dir/
        etiqueta1/
            *.mp3, *.mp4, ...
        etiqueta2/
            *.mp3, *.mp4, ...
    """
    pares = []
    if not base_dir.exists():
        print(f"Carpeta de datos no existe: {base_dir}")
        return pares

    for clase_dir in base_dir.iterdir():
        if clase_dir.is_dir():
            label = clase_dir.name
            for p in clase_dir.rglob("*"):
                if p.suffix.lower() in AUDIO_EXTS:
                    pares.append((p, label))
    return pares


def cargar_audio(path, sr_objetivo: int = SR_OBJETIVO):
    """
    Carga audio desde:
      - archivos de solo audio (mp3, wav, etc.) con librosa
      - archivos de video (mp4, etc.) con moviepy
    Devuelve (señal_mono, sr).
    """
    path = Path(path)
    ext = path.suffix.lower()

    # Si es video (mp4, mov, mkv, etc.), usar moviepy
    if ext in [".mp4", ".mov", ".mkv", ".avi"]:
        try:
            clip = VideoFileClip(str(path))
            # Extraer audio como array, forzando fps=sr_objetivo
            audio_array = clip.audio.to_soundarray(fps=sr_objetivo)
            clip.close()
            # audio_array tiene forma (n_samples, n_channels)
            if audio_array.ndim == 2:
                y = audio_array.mean(axis=1)  # a mono
            else:
                y = audio_array
            sr = sr_objetivo
            return y.astype(float), sr
        except Exception as e:
            raise RuntimeError(f"Error cargando video {path}: {e}")

    # Si es un archivo de solo audio, usar librosa
    y, sr = librosa.load(path, sr=sr_objetivo, mono=True)
    return y, sr


# -----------------------------
# FFT / ESPECTROGRAMAS
# -----------------------------

def stft_numpy(y: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH):
    """
    STFT simple usando np.fft.rfft en cada ventana.
    Devuelve matriz [n_freqs x n_frames].
    """
    y = np.asarray(y, dtype=float)
    if len(y) < n_fft:
        # Zero-padding si el audio es muy corto
        y = np.pad(y, (0, n_fft - len(y)))

    # Ventana de Hann
    ventana = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / (n_fft - 1))

    n_frames = 1 + (len(y) - n_fft) // hop_length
    n_freqs = n_fft // 2 + 1
    S = np.zeros((n_freqs, n_frames), dtype=np.complex128)

    for i in range(n_frames):
        inicio = i * hop_length
        fin = inicio + n_fft
        frame = y[inicio:fin] * ventana
        # FFT real (solo parte positiva del espectro)
        X = np.fft.rfft(frame, n=n_fft)
        S[:, i] = X

    return S



# -----------------------------
# FFT propia
# -----------------------------

def fft_recursiva(x):
    """
    Implementación propia de la FFT (Cooley–Tukey radix-2).
    No utiliza np.fft, solo operaciones básicas de NumPy.

    Parámetros
    ----------
    x : array-like
        Señal de entrada (real o compleja). Su longitud N debe ser potencia de 2.

    Retorno
    -------
    X : np.ndarray (complejo)
        FFT de la señal de entrada.
    """
    x = np.asarray(x, dtype=complex)
    N = x.shape[0]

    # Caso base
    if N <= 1:
        return x

    # Esta versión simple asume N potencia de 2
    if N % 2 != 0:
        raise ValueError("fft_recursiva: N debe ser potencia de 2 (N par en cada nivel).")

    # FFT de las muestras en índices pares e impares
    X_par  = fft_recursiva(x[0::2])
    X_impar = fft_recursiva(x[1::2])

    # Factores twiddle
    k = np.arange(N)
    factor = np.exp(-2j * np.pi * k / N)

    # Combinar resultados
    X = np.zeros(N, dtype=complex)
    mitad = N // 2
    X[:mitad]      = X_par + factor[:mitad] * X_impar
    X[mitad:]      = X_par - factor[:mitad] * X_impar

    return X


def stft_fft_propia(y, n_fft=1024, hop_length=512):
    """
    STFT usando la FFT propia (fft_recursiva) en vez de np.fft.rfft.
    Produce solo la mitad positiva del espectro.

    y : señal mono (1D)
    n_fft : tamaño de ventana (debe ser potencia de 2 para esta FFT)
    hop_length : salto entre ventanas
    """
    y = np.asarray(y, dtype=float)

    # Zero-padding si el audio es muy corto
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))

    # Ventana de Hann
    ventana = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / (n_fft - 1))

    n_frames = 1 + (len(y) - n_fft) // hop_length
    n_freqs = n_fft // 2 + 1  # mitad positiva
    S = np.zeros((n_freqs, n_frames), dtype=complex)

    for i in range(n_frames):
        inicio = i * hop_length
        fin = inicio + n_fft
        frame = y[inicio:fin] * ventana

        # FFT completa con nuestra función
        X_full = fft_recursiva(frame)

        # Nos quedamos solo con la parte positiva del espectro
        S[:, i] = X_full[:n_freqs]

    return S




def guardar_fourier_transform(S: np.ndarray, ruta_audio: Path):
    """
    Guarda la transformada de Fourier (espectrograma complejo) en FOURIER_CACHE_DIR,
    replicando estructura de carpetas de entrenamiento.
    """
    relative = ruta_audio.relative_to(DATA_TRAIN_DIR)
    destino = FOURIER_CACHE_DIR / relative.with_suffix(".npy")
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.save(destino, S)


def extraer_features_desde_spectrograma(S: np.ndarray, n_bandas: int = 32):
    """
    S: matriz compleja [n_freqs x n_frames]
    Strategy:
      - Magnitud -> |S|
      - Convertir a dB (log-amplitud)
      - Agrupar las frecuencias en n_bandas y sacar promedio global por banda.
    Resultado: vector 1D de longitud n_bandas.
    """
    mag = np.abs(S)
    # Evitar log(0)
    mag = np.maximum(mag, 1e-10)
    S_db = 20 * np.log10(mag)

    n_freqs = S_db.shape[0]
    tamanio_banda = n_freqs // n_bandas
    features = []

    for b in range(n_bandas):
        inicio = b * tamanio_banda
        # La ultima banda absorbe el resto
        if b == n_bandas - 1:
            fin = n_freqs
        else:
            fin = (b + 1) * tamanio_banda
        banda = S_db[inicio:fin, :]
        features.append(banda.mean())

    return np.array(features, dtype=float)


# -----------------------------
# ENTRENAMIENTO DEL MODELO
# -----------------------------

def entrenar_modelo(propia=True):
    print("\n Iniciando entrenamiento del modelo...")
    pares = listar_archivos_entrenamiento(DATA_TRAIN_DIR)
    if not pares:
        print(f"No se encontraron audios en {DATA_TRAIN_DIR}")
        return

    X_features = []
    y_labels = []

    for ruta, label in pares:
        print(f"Procesando {ruta} (clase={label})")
        try:
            y, sr = cargar_audio(ruta, sr_objetivo=SR_OBJETIVO)
        except Exception as e:
            print(f"No se pudo cargar {ruta}: {e}")
            continue

        # Espectrograma via FFT
        if propia:
            S = stft_fft_propia(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
        else:
            S = stft_numpy(y, n_fft=N_FFT, hop_length=HOP_LENGTH)

        # Guardar transformada de Fourier en disco
        guardar_fourier_transform(S, ruta)

        # Extraer features para el modelo
        feat = extraer_features_desde_spectrograma(S, n_bandas=32)
        X_features.append(feat)
        y_labels.append(label)

    if not X_features:
        print("No se generaron features. Revisa tus datos.")
        return

    X = np.vstack(X_features)
    y = np.array(y_labels)

    print("- Tamaño matriz de features:", X.shape)

    # Codificar etiquetas
    label_enc = LabelEncoder()
    y_enc = label_enc.fit_transform(y)

    # Escalar features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Modelo simple: RandomForest
    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_scaled, y_enc)

    # Guardar modelo, scaler y label encoder
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_enc, LABELENC_PATH)

    print("\n Entrenamiento completado.")
    print(f" Modelo guardado en: {MODEL_PATH}")
    print(f" Scaler guardado en: {SCALER_PATH}")
    print(f" LabelEncoder guardado en: {LABELENC_PATH}")
    print(" Tambien se guardaron las transformadas de Fourier en:", FOURIER_CACHE_DIR)


# -----------------------------
# PREDICCIoN DE UN NUEVO AUDIO
# -----------------------------

def cargar_modelo_y_utilidades():
    if not (MODEL_PATH.exists() and SCALER_PATH.exists() and LABELENC_PATH.exists()):
        print("No se encontro el modelo o utilidades. Primero ejecuta el entrenamiento.")
        return None, None, None

    clf = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_enc = joblib.load(LABELENC_PATH)
    return clf, scaler, label_enc


def predecir_archivo(ruta_str: str, propia=True):
    ruta = Path(ruta_str)
    if not ruta.exists():
        print(f"El archivo no existe: {ruta}")
        return

    clf, scaler, label_enc = cargar_modelo_y_utilidades()
    if clf is None:
        return

    print(f"Cargando audio: {ruta}")
    try:
        y, sr = cargar_audio(ruta, sr_objetivo=SR_OBJETIVO)
    except Exception as e:
        print(f"No se pudo cargar el archivo: {e}")
        return

    # Espectrograma via FFT
    if propia:
        S = stft_fft_propia(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    else:
        S = stft_numpy(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    feat = extraer_features_desde_spectrograma(S, n_bandas=32).reshape(1, -1)

    # Escalar con el mismo scaler
    feat_scaled = scaler.transform(feat)

    # Predecir
    y_pred_enc = clf.predict(feat_scaled)[0]
    especie = label_enc.inverse_transform([y_pred_enc])[0]

    # Tambien podemos sacar probabilidades
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(feat_scaled)[0]
        idx = np.argsort(probs)[::-1][:3]
        print("\nPrediccion de la especie predicha:", especie)
        print("   Especies mas probables:")
        for i in idx:
            print(f"  {label_enc.inverse_transform([i])[0]}: {probs[i]*100:.2f}%")
    else:
        print("\n Prediccion de la especie predicha:", especie)



# -----------------------------
# MENU DE CONSOLA
# -----------------------------

def mostrar_menu():
    print("\n========= CLASIFICADOR DE CANTOS DE AVES =========")
    print("1. Entrenar con modelo propio (calcular y almacenar transformadas de Fourier)")
    print("2. Entrenar con modelo libreria (calcular y almacenar transformadas de Fourier)")
    print("3. Predecir especie de un archivo de audio")
    print("4. Salir")
    print("===================================================")


def main():
    # Crear carpeta de cache si no existe
    FOURIER_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    while True:
        mostrar_menu()
        opcion = input("Elige una opcion (1-4): ").strip()

        propia = True
        if opcion == "1":
            propia = True
            entrenar_modelo(propia=True)
        elif opcion == "2":
            propia = False
            entrenar_modelo(propia=False)
        elif opcion == "3":
            ruta = input("Ingresa la ruta del archivo de audio: ").strip()
            predecir_archivo(ruta, propia=propia)
        elif opcion == "4":
            print("Saliendo... 👋")
            break
        else:
            print("Opcion no valida. Intenta de nuevo.")


if __name__ == "__main__":
    main()
