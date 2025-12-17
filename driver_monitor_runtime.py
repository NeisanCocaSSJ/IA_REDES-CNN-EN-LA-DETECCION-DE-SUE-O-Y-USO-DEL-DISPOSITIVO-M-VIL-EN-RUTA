# File: driver_monitor_runtime.py
# Runtime de monitoreo en tiempo real con EAR + CNN

import cv2 # OpenCV: Librería de visión por computadora para manejar cámara y frames
import numpy as np # Para manejo de arrays y cálculos numéricos
import mediapipe as mp # Librería para detección de puntos clave faciales (landmarks)
from collections import deque # Estructura de datos tipo cola con tamaño máximo fijo (usada para suavizar datos)
from tensorflow.keras.models import load_model # Para cargar el modelo de Red Neuronal Convolucional (CNN)

# ------------------ Config ---------------------
EAR_THRESHOLD = 0.23 # Umbral del Eye Aspect Ratio (EAR). Valor por debajo indica ojo cerrado.
FPS = 30 # Frames por segundo asumidos
WINDOW_SEC = 3 # Duración de la ventana de análisis para somnolencia (en segundos)
WINDOW = deque(maxlen=FPS * WINDOW_SEC) # Cola para almacenar el estado del ojo (abierto/cerrado) en los últimos 3 segundos
SMOOTHING = deque(maxlen=15) # Cola para suavizar la predicción de la CNN (usa la clase más común en los últimos 15 frames)
IMG_SIZE = (96, 96) # Tamaño de la imagen de entrada a la CNN. DEBE COINCIDIR CON EL ENTRENAMIENTO
# ------------------------------------------------

def euclidean(a, b):
    # Función de utilidad para calcular la distancia euclidiana entre dos puntos (coordenadas)
    return np.linalg.norm(a - b)

def compute_ear(landmarks, idx):
    # Función para calcular el Eye Aspect Ratio (EAR)
    # idx = índices de los 6 puntos clave de un ojo según Mediapipe
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in idx] # Extrae las 6 coordenadas del ojo
    vertical_1 = euclidean(p2, p6) # Distancia vertical entre p2 y p6
    vertical_2 = euclidean(p3, p5) # Distancia vertical entre p3 y p5
    horizontal = euclidean(p1, p4) # Distancia horizontal entre p1 y p4
    # Fórmula del EAR: (distancia vertical_1 + distancia vertical_2) / (2 * distancia horizontal)
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear

def smooth_class(pred):
    # Función para suavizar la predicción de la CNN usando el historial reciente (cola SMOOTHING)
    SMOOTHING.append(pred) # Añade la predicción actual a la cola
    # Devuelve el elemento que aparece con mayor frecuencia en la cola (moda)
    return max(set(SMOOTHING), key=SMOOTHING.count)

def main():
    # Función principal de ejecución del monitoreo
    model = load_model("driver_monitor_best_96.keras") # Carga el modelo CNN entrenado
    # Carga el mapeo de clases (índice -> nombre de clase)
    class_map = np.load("driver_monitor_best_96.classes.npy", allow_pickle=True).item() 
    rev_map = {v: k for k, v in class_map.items()} # Crea el mapeo inverso (índice -> nombre)

    # Inicializa el detector de puntos clave faciales de Mediapipe
    mp_face = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, # Detectar solo un rostro
        refine_landmarks=True # Usar un modelo refinado para mayor precisión
    )

    cam = cv2.VideoCapture(0) # Inicializa la cámara web (índice 0)

    # Índices de los puntos clave para el ojo izquierdo y derecho según Mediapipe
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    while True: # Bucle principal de captura y procesamiento de frames
        ret, frame = cam.read() # Captura un frame de la cámara
        if not ret: # Si no se puede leer el frame (ej: cámara desconectada)
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Convierte el frame a RGB (formato que espera Mediapipe)
        res = mp_face.process(rgb) # Procesa el frame para encontrar puntos clave faciales

        eyes_state = "normal" # Estado inicial de los ojos (según EAR)
        cnn_state = "..." # Estado inicial de la CNN (suavizado)

        if res.multi_face_landmarks: # Si se detectan puntos clave (es decir, un rostro)
            face = res.multi_face_landmarks[0] # Toma el primer rostro detectado
            h, w, _ = frame.shape # Obtiene la altura (h) y el ancho (w) del frame
            # Convierte las coordenadas normalizadas de Mediapipe a coordenadas de píxeles reales
            pts = np.array([(lm.x * w, lm.y * h) for lm in face.landmark])

            # --- Lógica de EAR (Fatiga Ocular) ---
            ear_left = compute_ear(pts, LEFT_EYE) # Calcula el EAR del ojo izquierdo
            ear_right = compute_ear(pts, RIGHT_EYE) # Calcula el EAR del ojo derecho
            ear = (ear_left + ear_right) / 2.0 # Calcula el EAR promedio

            WINDOW.append(ear < EAR_THRESHOLD) # Almacena True (cerrado) o False (abierto) en la ventana de 3 segundos

            closed_ratio = sum(WINDOW) / len(WINDOW) # Calcula la proporción de tiempo que los ojos han estado cerrados
            
            if closed_ratio > 0.6: # Si los ojos han estado cerrados más del 60% de los últimos 3 segundos
                eyes_state = "ojos_cerrados"
                final_state = "Somnolencia detectada (3s)" # Define el estado final basado en EAR
            
            else:
                # --- Lógica de CNN (Distracción/Estado General) ---
                roi = frame # Toma el frame completo (para este script simple, aunque podría recortar solo el rostro)
                roi = cv2.resize(roi, IMG_SIZE) # Redimensiona al tamaño de entrada de la CNN (96x96)
                roi = roi.astype("float32") / 255.0 # Normaliza los píxeles a [0, 1]
                pred = model.predict(np.expand_dims(roi, 0))[0] # Ejecuta la predicción de la CNN
                pred_idx = np.argmax(pred) # Obtiene el índice de la clase con mayor probabilidad
                pred_lbl = rev_map[pred_idx] # Obtiene el nombre de la clase (ej: 'telefono')

                smoothed = smooth_class(pred_lbl) # Suaviza la predicción usando el historial
                cnn_state = smoothed # Guarda el estado suavizado de la CNN

                final_state = pred_lbl # Define el estado final basado en la CNN
            # El estado final (`final_state`) se sobreescribe aquí, dando prioridad a la CNN o la alerta de EAR

        else:
            final_state = "No_face" # Si no se detecta rostro

        # Muestra el estado final en el frame
        cv2.putText(frame, f"Estado: {final_state}", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
        cv2.imshow("Driver Monitor", frame) # Muestra la ventana de video

        if cv2.waitKey(1) & 0xFF == 27: # Espera 1ms; si se presiona la tecla ESC (código 27)
            break

    cam.release() # Libera la cámara
    cv2.destroyAllWindows() # Cierra todas las ventanas

if __name__ == "__main__":
    main() # Inicia la función principal al ejecutar el script