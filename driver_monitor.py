# File: driver_monitor.py
"""
Driver Monitoring System
Compatible con TensorFlow 2.16 / Keras 3
Entrena, infiere y monitorea en tiempo real.

Uso:
  # Modo entrenamiento: Requiere ruta del dataset, tamaño de imagen (ej: 96) y ruta de salida del modelo.
  python driver_monitor.py --mode train --dataset_dir "C:/ruta/dataset" --img_size 96
  # Modo monitoreo: Requiere la ruta del modelo guardado.
  python driver_monitor.py --mode monitor --model_path driver_monitor_best.h5
  # Modo automático: Verifica si existe el modelo; si sí, monitorea; si no, entrena y luego monitorea.
  python driver_monitor.py --mode auto  (si existe modelo -> monitor, sino -> entrena+monitor)
"""

from pathlib import Path # Módulo para manejar rutas de archivos y directorios de manera orientada a objetos
import argparse # Módulo para parsear argumentos de línea de comandos
import shutil # Módulo para operaciones de alto nivel sobre archivos y colecciones de archivos (e.g., copiar, mover)
import os # Módulo para interactuar con el sistema operativo
import time # Módulo para manejar el tiempo (aunque se usa poco aquí)
import numpy as np # Librería fundamental para operaciones numéricas y arrays (tensores)
import cv2 # OpenCV: Librería de visión por computadora (usada en funciones de monitoreo)
import sys # Módulo para interactuar con el intérprete de Python (usado para la alerta)
import traceback # Módulo para imprimir el seguimiento de la pila si ocurre un error (no usado directamente)
import keras # API de Deep Learning (parte de TensorFlow 2.x)
import time # Módulo para manejar el tiempo (duplicado, pero se mantiene)


import tensorflow as tf # Importación del framework TensorFlow
from keras.models import Model, load_model # Clases para construir y cargar modelos Keras
from keras.layers import GlobalAveragePooling2D, Dense, Dropout # Capas comunes para la cabeza de clasificación de la CNN
from keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input # Importa el modelo base pre-entrenado y su función de preprocesamiento
from keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping # Callbacks para controlar y mejorar el entrenamiento
from keras.utils import image_dataset_from_directory # Utilidad para cargar imágenes desde directorios de forma eficiente

# Comprueba si el sistema operativo es Windows
IS_WINDOWS = sys.platform.startswith("win")
if IS_WINDOWS:
    try:
        import winsound # Intenta importar winsound (para sonidos de alerta en Windows)
    except:
        winsound = None
else:
    winsound = None # Si no es Windows, winsound es None

# ----------------------------------------------------------
# Utils (Utilidades)
# ----------------------------------------------------------

def ensure_dir(p: Path) -> None:
    # Función de utilidad para asegurar que un directorio existe; si no, lo crea
    p.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------
# Dataset loader (Cargador de Dataset)
# ----------------------------------------------------------

def prepare_generators(dataset_dir: str, img_size=(224, 224), batch_size=32, val_split=0.2):
    # Función para cargar y preparar los conjuntos de datos de entrenamiento y validación
    dataset_dir = Path(dataset_dir) # Convierte la ruta de la carpeta del dataset a objeto Path

    if not dataset_dir.exists():
        raise RuntimeError(f"Dataset directory does not exist: {dataset_dir}") # Verifica si la carpeta del dataset existe

    # Carga el conjunto de entrenamiento desde subcarpetas (el nombre de la subcarpeta es la clase)
    base_train_ds = image_dataset_from_directory(
        dataset_dir,
        validation_split=val_split, # Porcentaje del dataset a usar para validación
        subset="training", # Define este subconjunto como entrenamiento
        seed=42, # Semilla para reproducibilidad de la división
        image_size=img_size, # Tamaño al que se redimensionarán las imágenes (e.g., 96x96)
        batch_size=batch_size # Número de imágenes por lote de entrenamiento
    )

    # Carga el conjunto de validación
    base_val_ds = image_dataset_from_directory(
        dataset_dir,
        validation_split=val_split,
        subset="validation", # Define este subconjunto como validación
        seed=42,
        image_size=img_size,
        batch_size=batch_size
    )

    # Guarda los nombres de las clases detectadas por Keras
    class_names = base_train_ds.class_names

    # Augmentation (Aumento de Datos)
    # Define la secuencia de transformaciones aleatorias para aumentar la variedad del dataset (para generalización)
    data_aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"), # Volteo horizontal aleatorio
        tf.keras.layers.RandomRotation(0.20), # Rotación aleatoria (hasta 20% del círculo, para simular ángulos de cabeza)
        tf.keras.layers.RandomTranslation(height_factor=0.2, width_factor=0.2), # Traslación/desplazamiento aleatorio
        tf.keras.layers.RandomZoom(0.20), # Zoom aleatorio
        tf.keras.layers.RandomBrightness(0.30) # Cambio de brillo aleatorio
    ])

    def augment_and_preprocess(image, label):
        # Función para aplicar aumento de datos Y preprocesamiento (para el conjunto de entrenamiento)
        image = data_aug(image) # Aplica las transformaciones aleatorias
        image = preprocess_input(tf.cast(image, tf.float32)) # Normaliza y convierte el tipo de dato para MobileNetV2
        return image, label

    def preprocess_only(image, label):
        # Función para aplicar solo el preprocesamiento (para el conjunto de validación, sin aumento)
        return preprocess_input(tf.cast(image, tf.float32)), label

    # Aplica las funciones de mapeo a los datasets
    train_ds = base_train_ds.map(augment_and_preprocess).prefetch(tf.data.AUTOTUNE) # Aplica aumento y prefetch para eficiencia
    val_ds = base_val_ds.map(preprocess_only).prefetch(tf.data.AUTOTUNE) # Aplica solo preprocesamiento y prefetch

    # Devuelve ambos datasets (con generadores) y la lista de nombres de clases
    return train_ds, val_ds, class_names


# ----------------------------------------------------------
# Model builder (Constructor del Modelo)
# ----------------------------------------------------------

def build_model(num_classes: int, input_shape=(224, 224, 3), dropout_rate=0.3):
    # Función para construir el modelo de clasificación basado en MobileNetV2
    
    # Carga el modelo MobileNetV2 pre-entrenado en ImageNet (transfer learning)
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)
    base.trainable = False  # Congela los pesos de la base pre-entrenada (solo entrena la cabeza)

    x = base.output # La salida de la base convolucional
    x = GlobalAveragePooling2D()(x) # Reduce el tensor a un vector de características (para la clasificación)
    x = Dense(128, activation="relu")(x) # Capa densa con activación ReLU
    x = Dropout(dropout_rate)(x) # Capa de Dropout (para regularización, evita sobreajuste)
    outputs = Dense(num_classes, activation="softmax")(x) # Capa de salida con activación Softmax (da probabilidades de clase)

    model = Model(inputs=base.input, outputs=outputs) # Define el modelo completo (Entrada -> Base -> Salida)
    model.compile( # Compila el modelo con el optimizador, función de pérdida y métricas
        optimizer=tf.keras.optimizers.Adam(1e-4), # Optimizador Adam con una tasa de aprendizaje baja (1e-4)
        loss="sparse_categorical_crossentropy", # Función de pérdida para clasificación multiclase
        metrics=["accuracy"] # Métrica para evaluar el rendimiento
    )
    return model


# ----------------------------------------------------------
# Training (Entrenamiento)
# ----------------------------------------------------------

def train(dataset_dir: str, epochs: int = 12, batch_size: int = 32, img_size=(224, 224),
          model_out: str = "driver_monitor_best.h5"):
    # Función que gestiona todo el ciclo de entrenamiento

    # Prepara los generadores de datos (con aumento y preprocesamiento)
    train_ds, val_ds, class_names = prepare_generators(dataset_dir, img_size=img_size, batch_size=batch_size)

    num_classes = len(class_names) # Obtiene el número de clases
    print(f"[train] Clases detectadas: {class_names}")

    # Construye el modelo con el número correcto de clases y el tamaño de imagen
    model = build_model(num_classes=num_classes, input_shape=(img_size[0], img_size[1], 3))

    # Define la lista de Callbacks (acciones automáticas durante el entrenamiento)
    callback_list = [
        ModelCheckpoint(model_out, monitor='val_accuracy', save_best_only=True, verbose=1), # Guarda la mejor versión del modelo basada en la precisión de validación
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1), # Reduce la tasa de aprendizaje si la pérdida de validación se estanca
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1) # Detiene el entrenamiento si la pérdida de validación deja de mejorar
    ]

    history = model.fit( # Inicia el entrenamiento del modelo
        train_ds,
        validation_data=val_ds, # Usa el conjunto de validación para evaluar el rendimiento
        epochs=epochs,
        callbacks=callback_list
    )

    print("[train] Entrenamiento completado. Modelo guardado en:", model_out)

    # Guarda el mapeo de índice a clase
    class_map_path = Path(model_out).with_suffix('.classes.npy')
    class_index_map = {name: i for i, name in enumerate(class_names)} # Crea el diccionario Nombre -> Índice
    np.save(str(class_map_path), class_index_map) # Guarda el diccionario en un archivo .npy

    print("[train] Clase -> índice guardado en:", class_map_path)
    return model, class_index_map


# ----------------------------------------------------------
# Load model + classes (Carga de Modelo y Clases)
# ----------------------------------------------------------

def load_model_and_classes(model_path):
    # Función para cargar un modelo previamente entrenado y su archivo de clases asociado
    print(f"[load] Cargando modelo desde: {model_path}")

    # Cargar modelo
    model = tf.keras.models.load_model(model_path)

    # Cargar archivo .npy de clases
    classes_path = model_path.replace(".h5", ".classes.npy") # Define el nombre del archivo de clases
    print(f"[load] Cargando clases desde: {classes_path}")

    class_data = np.load(classes_path, allow_pickle=True) # Carga el dato

    print(f"[load] Contenido original del archivo classes:", class_data)
    print(f"[load] Tipo:", type(class_data))

    # Lógica robusta para manejar diferentes formatos del archivo .npy
    if isinstance(class_data, (list, np.ndarray)):
        if class_data.ndim == 0:
            class_data = class_data.item()

    # Caso 2: viene como diccionario
    if isinstance(class_data, dict):
        print("[load] Detectado diccionario. Corrigiendo orden según valores...")
        class_names = [k for k, v in sorted(class_data.items(), key=lambda x: x[1])] # Ordena las clases por su índice
    else:
        # Se asume lista normal
        class_names = list(class_data)

    print("[load] Lista final de clases:", class_names)

    # Crear mapeo índice → clase
    idx2class = {i: name for i, name in enumerate(class_names)}
    print("[load] Mapeo idx2class:", idx2class)

    return model, idx2class


# ----------------------------------------------------------
# Alert (Alerta)
# ----------------------------------------------------------

def play_alert_sound():
    # Función para emitir una alerta sonora
    if winsound:
        try:
            winsound.Beep(1200, 300) # Sonido en Windows
        except:
            pass
    else:
        print("\a") # Carácter BEL en Linux/Unix


# ----------------------------------------------------------
# Monitoring (Realtime)
# ----------------------------------------------------------

def monitor_realtime(model_path, camera_index=0, threshold=0.8):
    # Función para monitoreo en tiempo real (Nota: Esta versión es simple y se usa el script 'monitor_driver_with_eyes.py' para la versión avanzada)
    model, idx2class = load_model_and_classes(model_path)
    print("\n[monitor] Mapeo idx → clase:", idx2class)

    # Definir clases peligrosas (Hardcoded)
    danger_classes = ["ojos_cerrados", "telefono"]
    print("[monitor] Clases peligrosas:", danger_classes)

    cap = cv2.VideoCapture(camera_index) # Inicializa la cámara

    # Temporizador de comportamiento peligroso
    danger_start_time = None
    elapsed = 0
    DANGER_DURATION = 5  # segundos necesarios para alertar

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo acceder a la cámara")
            break

        img = cv2.resize(frame, (224, 224)) # Redimensiona el frame al tamaño de la CNN (aunque la función `train` puede cambiar esto)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convierte de BGR a RGB
        img = np.array(img, dtype=np.float32) / 255.0 # Normaliza los píxeles
        img = np.expand_dims(img, axis=0) # Añade la dimensión de batch

        # Predicción
        preds = model.predict(img, verbose=0)[0]
        idx = np.argmax(preds) # Índice con la mayor probabilidad
        conf = preds[idx] # Valor de confianza
        label = idx2class[idx] # Etiqueta de la clase

        # Mostrar etiqueta
        text = f"{label} ({conf:.2f})"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)

        # ---- LÓGICA DEL TEMPORIZADOR ----
        if label in danger_classes and conf >= threshold: # Si es peligroso y supera el umbral
            if danger_start_time is None:
                danger_start_time = time.time()  # Inicia el temporizador
            else:
                elapsed = time.time() - danger_start_time # Tiempo transcurrido

                # Mostrar cuenta regresiva
            cv2.putText(frame, f"Peligro detectado... {elapsed:.1f}s",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Si supera el límite → ALERTA
            if elapsed >= DANGER_DURATION:
                cv2.putText(frame, "¡¡ALERTA!!",
                            (20, 140), cv2.FONT_HERSHEY_SIMPLEX,
                            1.5, (0, 0, 255), 3)

        else:
            # Si vuelve a normal, se reinicia el temporizador
            danger_start_time = None

        cv2.imshow("Driver Monitor - q para salir", frame) # Muestra el frame

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ----------------------------------------------------------
# Inference on image (Inferencia en Imagen Fija)
# ----------------------------------------------------------

def infer_on_image(model_path, image_path, resize=(224, 224)):
    # Función para probar el modelo en una sola imagen fija
    model, idx2class = load_model_and_classes(model_path)

    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError("No se pudo leer la imagen.")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, resize)
    x = preprocess_input(img.astype(np.float32))
    x = np.expand_dims(x, 0)

    preds = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(preds))
    return idx2class[idx], float(preds[idx])


# ----------------------------------------------------------
# Prepare dataset (flat -> subfolder)
# ----------------------------------------------------------

def safe_copy_dataset_flat_to_subfolders(dataset_dir):
    # Función para mover imágenes sin clasificar a una subcarpeta 'distracted'
    d = Path(dataset_dir)
    imgs = [f for f in d.iterdir() if f.suffix.lower() in [".jpg", ".png", ".jpeg"]]
    if not imgs:
        print("[prepare] No hay imágenes sueltas.")
        return

    dst = d / "distracted"
    ensure_dir(dst)

    for f in imgs:
        shutil.move(str(f), str(dst / f.name))

    print(f"[prepare] Movidas {len(imgs)} imágenes a {dst}")


# ----------------------------------------------------------
# Auto (Modo Automático)
# ----------------------------------------------------------

def run_auto_flow(args):
    # Función que decide si entrenar o monitorear
    mp = Path(args.model_path)

    if mp.exists():
        print("[auto] Modelo existente. Monitoreando…")
        monitor_realtime(str(mp), threshold=args.threshold)
    else:
        if not args.dataset_dir:
            print("[auto] No dataset, no puedo entrenar.")
            return

        print("[auto] No hay modelo → Entrenando…")
        train(args.dataset_dir, epochs=args.epochs,
              batch_size=args.batch_size, model_out=args.model_path)

        print("[auto] Entrenamiento terminado → monitoreo…")
        monitor_realtime(args.model_path)


# ----------------------------------------------------------
# MAIN (Función Principal)
# ----------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(description="Driver Monitoring") # Crea el parser de argumentos
    parser.add_argument("--mode", choices=["train", "monitor", "infer", "prepare_flat", "auto"],
                        default="auto") # Argumento para seleccionar el modo de operación
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--model_path", type=str, default="driver_monitor_best.h5")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--camera_index", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--image", type=str, default=None)
    # *** NUEVO ARGUMENTO AÑADIDO ***
    parser.add_argument("--img_size", type=int, default=224, help="Tamaño de imagen para el entrenamiento (Ej: 96)") # Argumento para el nuevo tamaño de imagen de entrenamiento


    args = parser.parse_args() # Parsea los argumentos de la línea de comandos

    if args.mode == "train":
       train( # Ejecuta el entrenamiento
    dataset_dir=args.dataset_dir,
    epochs=args.epochs,
    batch_size=args.batch_size,
    # *** CAMBIO: Usar el argumento para el tamaño ***
    img_size=(args.img_size, args.img_size), # Usa el tamaño especificado por --img_size
    model_out=args.model_path
)

    elif args.mode == "monitor":
        monitor_realtime(args.model_path, args.camera_index, args.threshold)

    elif args.mode == "infer":
        label, prob = infer_on_image(args.model_path, args.image)
        print("Predicción:", label, prob)

    elif args.mode == "prepare_flat":
        safe_copy_dataset_flat_to_subfolders(args.dataset_dir)

    elif args.mode == "auto":
        run_auto_flow(args)


if __name__ == "__main__":
    main() # Inicia la ejecución del script