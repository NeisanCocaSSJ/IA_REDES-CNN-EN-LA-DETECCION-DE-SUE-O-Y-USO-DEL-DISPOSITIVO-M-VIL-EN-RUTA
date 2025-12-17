# monitor_driver_with_eyes.py
# Uso:
#   python monitor_driver_with_eyes.py --model_path driver_monitor_best_96.keras --threshold 0.75 --alert_delay 5.0
#
# Importación de librerías esenciales para el proyecto
import argparse # Para manejar argumentos de línea de comandos (e.g., --model_path)
import time # Para manejar temporizadores (cálculo de FPS, duración de la alerta)
from collections import defaultdict # No se usa en esta versión, pero es útil para contadores
from pathlib import Path # Para manejar rutas de archivos de forma fácil
import numpy as np # Para operaciones numéricas, especialmente con tensores (imágenes)
import cv2 # OpenCV: librería principal para visión por computadora (cámara, frames, Haar Cascade)
import tensorflow as tf # Framework de Deep Learning (para cargar y usar el modelo)
from tensorflow import keras # API de Keras (parte de TF)
import sys # Para interacción con el sistema (e.g., emitir sonido de alerta)

# ---------------- Config ----------------
# Tamaño de imagen optimizado
IMG_SIZE = (96, 96) # Tamaño de la imagen de entrada a la CNN (96x96 píxeles), optimizado para rendimiento
CAM_INDEX = 0 # Índice de la cámara a usar (0 suele ser la cámara web principal)
PREPROCESS = keras.applications.mobilenet_v2.preprocess_input # Función para preprocesar la imagen según el modelo MobileNetV2

# *** VARIABLES DE OPTIMIZACIÓN ***
FRAME_SKIP = 5   # Optimización: Ejecutar Haar Cascade (detección de rostro) cada 5 frames (mayor FPS)
CNN_SKIP = 10    # Optimización: Ejecutar la CNN (predicción pesada) solo cada 10 frames (mayor FPS/menor latencia)
# ----------------------------------------

def load_model_and_classes(model_path: str):
    # Función para cargar el modelo de Keras y las etiquetas de las clases
    model_path = Path(model_path) # Convierte la ruta del modelo a un objeto Path
    print("[load] Cargando modelo desde:", model_path) # Imprime mensaje de carga
    model = tf.keras.models.load_model(str(model_path)) # Carga el modelo de la ruta especificada
    classes_path = model_path.with_suffix(".classes.npy") # Define la ruta para el archivo .classes.npy (ej: modelo.classes.npy)
    if not classes_path.exists(): # Verifica si el archivo de clases existe
        raise RuntimeError("No se encontró archivo de clases: " + str(classes_path)) # Lanza error si no lo encuentra
    data = np.load(str(classes_path), allow_pickle=True) # Carga el array de NumPy (que contiene el mapeo de clases)
    
    # Lógica flexible para interpretar el archivo .classes.npy (puede ser dict o lista)
    if isinstance(data, np.ndarray):
        if data.shape == (): # Si es un array escalar (contiene un diccionario)
            data = data.item() # Extrae el diccionario
    if isinstance(data, dict): # Si el dato es un diccionario (nombre_clase: índice)
        inv = {v: k for k, v in data.items()} # Invierte el diccionario (índice: nombre_clase)
        class_list = [inv[i] for i in sorted(inv.keys())] # Crea una lista ordenada de nombres de clases
    elif isinstance(data, (list, tuple, np.ndarray)): # Si el dato es una lista o array
        class_list = list(data) # Lo convierte directamente a una lista
    else:
        raise RuntimeError("Formato de classes.npy no reconocido.") # Lanza error si el formato es desconocido
    idx2class = {i: c for i, c in enumerate(class_list)} # Crea el mapeo final de índice a nombre de clase
    print("[load] Mapeo idx -> clase:", idx2class) # Imprime el mapeo de clases
    return model, idx2class # Devuelve el modelo y el mapeo de clases

def expand_box(x, y, w, h, img_w, img_h, factor=1.6):
    # Función para expandir el cuadro delimitador (bounding box) del rostro detectado
    # Esto asegura que haya suficiente contexto alrededor del rostro (ej: para ver un teléfono)
    cx, cy = x + w // 2, y + h // 2 # Calcula el centro de la caja original
    new_w = int(w * factor) # Calcula el nuevo ancho expandido
    new_h = int(h * factor) # Calcula el nuevo alto expandido
    x1 = max(0, cx - new_w // 2) # Calcula la nueva coordenada x1 (evita salirse del borde izquierdo)
    y1 = max(0, cy - new_h // 2) # Calcula la nueva coordenada y1 (evita salirse del borde superior)
    x2 = min(img_w, cx + new_w // 2) # Calcula la nueva coordenada x2 (evita salirse del borde derecho)
    y2 = min(img_h, cy + new_h // 2) # Calcula la nueva coordenada y2 (evita salirse del borde inferior)
    return int(x1), int(y1), int(x2 - x1), int(y2 - y1) # Devuelve las coordenadas de la caja expandida (x, y, w, h)

# *** HEURÍSTICA DE OJOS ELIMINADA(ERA INESTABLE) ***

def play_alert():
    # Función para emitir una alerta sonora
    try:
        import winsound # Intenta importar winsound (para Windows)
        winsound.Beep(1200, 400) # Emite un sonido BEEP en Windows
    except Exception:
        # Si winsound falla o no está disponible (ej: en Linux)
        sys.stdout.write('\a'); sys.stdout.flush() # Imprime el carácter BEL para un sonido de terminal

def monitor_realtime(model_path, cam_index=CAM_INDEX, threshold=0.75, alert_delay=5.0, eye_factor=1.0):
    # Función principal de monitoreo en tiempo real
    model, idx2class = load_model_and_classes(model_path) # Carga el modelo y las clases
    
    # Define las clases que se consideran peligrosas (todas excepto 'normal')
    dangerous = [c for c in idx2class.values() if c.lower() != "normal"]
    print("[monitor] Clases peligrosas detectadas por el modelo:", dangerous)

    # load cascades (Solo cargamos Haar Cascade para detección de rostro)
    face_xml = "haarcascade_frontalface_default.xml" # Nombre del archivo del clasificador de rostro
    face_cascade = cv2.CascadeClassifier(face_xml) # Carga el clasificador
    if face_cascade.empty(): # Verifica si la carga fue exitosa
        raise RuntimeError("No se cargó Haar cascade de cara: " + face_xml) # Lanza error si falla
    
    cap = cv2.VideoCapture(cam_index) # Inicializa la captura de video desde la cámara
    if not cap.isOpened(): # Verifica si la cámara se abrió correctamente
        raise RuntimeError("No se pudo abrir la cámara.") # Lanza error si falla

    danger_start = {label: None for label in dangerous} # Diccionario para registrar el inicio del tiempo de peligro por etiqueta
    last_frame_time = time.time() # Tiempo del último frame para calcular FPS
    fps = 0.0 # Variable para almacenar el FPS

    # Variables de control para Frame Skipping (Haar) y CNN Skipping
    frame_counter = 0 # Contador de frames
    last_face_coords = None # Almacena la última posición detectada del rostro
    
    # Variables para almacenar la última predicción de la CNN
    last_prediction = {"label": "no_face", "prob": 0.0, "face_detected": False} # Almacena la predicción más reciente (usada en frames intermedios)


    while True: # Bucle principal de procesamiento de video
        ret, frame = cap.read() # Captura un frame de la cámara
        if not ret: # Si no se pudo leer el frame
            print("[monitor] No frame")
            break # Sale del bucle
        h, w = frame.shape[:2] # Obtiene la altura (h) y el ancho (w) del frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # Convierte el frame a escala de grises (necesario para Haar Cascade)
        
        # *** LÓGICA DE OPTIMIZACIÓN: SALTO DE FRAME PARA DETECCIÓN DE ROSTRO (Haar) ***
        frame_counter += 1 # Incrementa el contador de frames
        faces = [] # Inicializa la lista de rostros detectados para este frame
        
        # 1. Ejecutar detección de rostro cada FRAME_SKIP (5) frames, o si no hay detección previa
        if frame_counter % FRAME_SKIP == 0 or last_face_coords is None:
            faces_detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60,60)) # Ejecuta Haar Cascade
            if len(faces_detected) > 0:
                last_face_coords = max(faces_detected, key=lambda f: f[2]*f[3]) # Guarda la cara más grande
            else:
                last_face_coords = None # No se detectó rostro en este frame de detección
        
        # 2. Usar la última detección guardada para la predicción/display
        if last_face_coords is not None:
            faces.append(last_face_coords) # Usa la última coordenada guardada
            last_prediction["face_detected"] = True # Indica que hay un rostro a seguir
        else:
            last_prediction["face_detected"] = False # No hay rostro
        # *** FIN LÓGICA DE SALTO DE FRAME ***


        # 3. Solo ejecutar CNN si hay rostro detectado y es tiempo de CNN_SKIP (10) frames
        if last_prediction["face_detected"] and frame_counter % CNN_SKIP == 0:
            
            x, y, ww, hh = last_face_coords # Coordenadas del rostro
            ex, ey, ew, eh = expand_box(x, y, ww, hh, w, h, factor=1.6 * eye_factor) # Expande la caja
            roi_color = frame[ey:ey+eh, ex:ex+ew].copy() # Recorta la Región de Interés (ROI)
            
            # --- Predicción con CNN (solo cada CNN_SKIP frames) ---
            try:
                roi_resized = cv2.resize(roi_color, IMG_SIZE) # Redimensiona el ROI al tamaño de entrada de la CNN (96x96)
                x_in = PREPROCESS(roi_resized.astype("float32")) # Preprocesa la imagen (normalización)
                x_in = np.expand_dims(x_in, axis=0) # Añade dimensión de lote (Batch) (1, 96, 96, 3)
                preds = model.predict(x_in, verbose=0)[0] # Ejecuta la predicción del modelo
                top_idx = int(np.argmax(preds)) # Obtiene el índice de la clase con mayor probabilidad
                
                # Actualizar la última predicción
                last_prediction["label"] = idx2class.get(top_idx, "unknown") # Guarda la etiqueta predicha
                last_prediction["prob"] = float(preds[top_idx]) # Guarda la probabilidad
                
            except Exception as e:
                print("[monitor] predict error:", e) # Maneja errores durante la predicción
                last_prediction["label"] = "error"
                last_prediction["prob"] = 0.0

        
        # --- Uso de la última predicción para Display y Alerta (en cada frame) ---
        label_text = last_prediction["label"] # Etiqueta a mostrar
        top_prob = last_prediction["prob"] # Probabilidad a mostrar
        
        if last_prediction["face_detected"]:
            # Dibujar ROI y etiqueta usando las coordenadas del último Haar Cascade
            x, y, ww, hh = last_face_coords
            ex, ey, ew, eh = expand_box(x, y, ww, hh, w, h, factor=1.6 * eye_factor)
            
            cv2.rectangle(frame, (ex, ey), (ex+ew, ey+eh), (0,255,0), 2) # Dibuja la caja verde expandida
            label_disp = f"{label_text} {top_prob:.2f}" # Texto de la etiqueta (ej: danger 0.85)
            cv2.putText(frame, label_disp, (ex, ey-10), # Muestra la etiqueta
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)


        # *** LÓGICA DE ALERTA BASADA SOLO EN CNN (MÁS ESTABLE) ***
        now = time.time() # Tiempo actual
        alert_triggered = False # Flag para saber si se debe disparar la alerta
        current_danger_label = None # Etiqueta de peligro actual
        
        # 1. Verifica si la última predicción es peligrosa
        if label_text.lower() != "no_face" and label_text.lower() in [c.lower() for c in dangerous]:
            if top_prob >= threshold: # Y si supera el umbral de confianza
                current_danger_label = label_text # Se marca como peligro

        
        # 2. Manejo de persistencia temporal (Temporizador)
        if current_danger_label is not None:
            start = danger_start.get(current_danger_label) # Obtiene el tiempo de inicio de este peligro
            if start is None:
                danger_start[current_danger_label] = now # Si es la primera vez, inicia el temporizador
            else:
                elapsed = now - start # Calcula el tiempo transcurrido
                if elapsed >= alert_delay: # Si supera el tiempo de retardo (5.0s)
                    alert_triggered = True # Dispara la alerta
        else:
            # Si no hay peligro actual, reinicia todos los temporizadores
            for d in dangerous:
                danger_start[d] = None

        # 3. Muestra la alerta y reproduce el sonido
        if alert_triggered:
            cv2.rectangle(frame, (0,0), (w, int(h*0.14)), (0,0,255), -1) # Dibuja un rectángulo rojo en la parte superior
            alert_label = current_danger_label.upper() if current_danger_label else "DANGER" # Formatea la etiqueta
            info = f"ALERTA: {alert_label} {top_prob:.2f}"
            cv2.putText(frame, info, (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2) # Muestra el texto de alerta
            play_alert() # Reproduce el sonido de alerta

        # FPS (Cálculo y Display)
        frame_time = time.time()
        dt = frame_time - last_frame_time
        if dt > 0:
            fps = 0.9*fps + 0.1*(1.0/dt) # Suavizado del cálculo de FPS
        last_frame_time = frame_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (w-140,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2) # Muestra el FPS

        cv2.imshow("Driver Monitor (q to quit, s save frame)", frame) # Muestra el frame final
        key = cv2.waitKey(1) & 0xFF # Espera por una tecla
        if key == ord('q'):
            break # Sale del bucle si se presiona 'q'
        if key == ord('s'):
            fname = f"capture_{int(time.time())}.jpg" # Guarda el frame si se presiona 's'
            cv2.imwrite(fname, frame)
            print("[monitor] guardado:", fname)

    cap.release() # Libera la cámara
    cv2.destroyAllWindows() # Cierra todas las ventanas de OpenCV

def main():
    # Función principal para parsear argumentos
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="driver_monitor_best_96.keras") # Argumento para la ruta del modelo (nuevo modelo por defecto)
    parser.add_argument("--threshold", type=float, default=0.75, help="Probabilidad mínima de la CNN para considerar amenaza")
    parser.add_argument("--alert_delay", type=float, default=5.0, help="Segundos que debe persistir la detección antes de alertar")
    parser.add_argument("--cam_index", type=int, default=0)
    parser.add_argument("--eye_factor", type=float, default=1.0, help="Factor para expandir aún más la caja de cara")
    args = parser.parse_args()
    monitor_realtime(args.model_path, cam_index=args.cam_index, threshold=args.threshold, alert_delay=args.alert_delay, eye_factor=args.eye_factor) # Llama a la función de monitoreo

if __name__ == "__main__":
    main() # Ejecuta la función principal al inicio del script