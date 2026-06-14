"""
ARQUITECTURA GENERAL:
  ┌─────────────────────────────────────────────────────────────────────┐
  │  ROBOT (Raspberry Pi)  ──TCP──►  ESTE PROGRAMA (PC / Jetson)        │
  │                                                                     │
  │  [Frame de cámara + sensor distancia]                               │
  │         │                                                           │
  │         ├──► detectar_pista()   → error lateral (píxeles)          │
  │         ├──► red_senales.predict() → FLECHA / STOP / CEDA          │
  │         ├──► red_objetos.predict() → personas / autos / semáforos  │
  │         │                                                           │
  │         └──► decidir() ──► "GIRAR_IZQ|CUELLO:0"  ──TCP──► Robot   │
  └─────────────────────────────────────────────────────────────────────┘

MÓDULOS:
  1. DETECCIÓN DE PISTA  : filtro de color HSV + operaciones morfológicas + PID
  2. DETECCIÓN DE SEÑALES: red neuronal convolucional entrenada (entrenar_senales.py)
  3. DETECCIÓN OBJETOS   : red neuronal pre-entrenada en 80 clases COCO
  4. PILOTO              : máquina de estados (SEGUIR / FLECHA / STOP / ESQUIVAR …)
"""

import socket
import struct
import cv2
import numpy as np
import time
import os
import sys
import json
from collections import deque, Counter
from ultralytics import YOLO   # framework de redes neuronales para detección de objetos

print("[INFO] Iniciando Cerebro v2...")
cv2.setUseOptimized(True)

# ── Selección de dispositivo de cómputo ──────────────────────────────────────
# Si hay GPU NVIDIA disponible la usamos (mucho más rápida para redes neuronales).
# Si no, usamos CPU.
try:
    import torch
    torch.backends.cudnn.benchmark = True          # optimiza kernels CUDA automáticamente
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
    info   = torch.cuda.get_device_name(0) if DEVICE == 0 else "CPU"
    print(f"[OK] Dispositivo de cómputo: {info}")
except Exception:
    DEVICE = "cpu"
    print("[INFO] Dispositivo de cómputo: CPU")


# ─────────────────────────────────────────────────────────────────────────────
# RED TCP — Comunicación con el robot
# ─────────────────────────────────────────────────────────────────────────────
# El robot (Raspberry Pi) envía cada frame como:
#   HEADER: [timestamp | distancia_sensor | alto | ancho | canales]
#   PAYLOAD: bytes de la imagen (array numpy serializado)
#
# Después de procesar el frame, enviamos de vuelta UN STRING de orden:
#   Ejemplo: "GIRAR_IZQ|CUELLO:0"

HOST          = "0.0.0.0"      # escucha en todas las interfaces de red
PORT          = 8485
HEADER_FORMAT = ">QddIIB"      # Q=uint64 d=double d=double I=uint32 I=uint32 B=uint8
HEADER_SIZE   = struct.calcsize(HEADER_FORMAT)


# ─────────────────────────────────────────────────────────────────────────────
# ARCHIVOS DE MODELOS DE REDES NEURONALES
# ─────────────────────────────────────────────────────────────────────────────
# red_objetos  → detecta personas, autos, semáforos (entrenada en COCO, 80 clases)
# red_senales  → detecta flechas, stop, ceda (entrenada con entrenar_senales.py)
#
# Si existe .engine (TensorRT optimizado para GPU Nvidia) lo preferimos.
ARCHIVO_RED_OBJETOS = "yolov8m.engine" if os.path.exists("yolov8m.engine") else "yolov8m.pt"
ARCHIVO_RED_SENALES = "senales_model.pt"


# ─────────────────────────────────────────────────────────────────────────────
# DETECCIÓN DE PISTA — Filtro de color HSV
# ─────────────────────────────────────────────────────────────────────────────
#
# ¿POR QUÉ HSV Y NO BGR?
#   En BGR un mismo amarillo puede tener valores muy distintos
#   dependiendo de la iluminación (sombras, luz directa, etc.).
#   HSV separa el COLOR (Hue) del brillo (Value) y la saturación (Saturation),
#   lo que hace el filtro mucho más robusto ante cambios de luz.
#
#   HSV:  H (0–179) = tono del color   → el amarillo está en H ≈ 15–40
#         S (0–255) = saturación        → 0=gris, 255=color puro
#         V (0–255) = brillo/valor      → 0=negro, 255=blanco brillante
#
# ROI = Region Of Interest (Región de Interés)
# Ignoramos el % superior del frame donde no hay pista (solo cielo/pared).
ROI_INICIO   = 0.35    # descarta el 35% superior del frame

PERFIL_JSON  = "perfil_pista.json"                          # guardado por calibrar_pista.py

# Rangos HSV por defecto si no existe perfil calibrado
HSV_BAJO_DEF = np.array([12,  40,  60], dtype=np.uint8)    # límite inferior [H, S, V]
HSV_ALTO_DEF = np.array([45, 255, 255], dtype=np.uint8)    # límite superior [H, S, V]

# Kernels para operaciones morfológicas
KERNEL_OPEN  = np.ones((3,  3),  np.uint8)   # elimina ruido pequeño (apertura)
KERNEL_CLOSE = np.ones((15, 7),  np.uint8)   # rellena huecos en líneas (cierre)

PIX_MIN = 30    # mínimo de píxeles amarillos para considerar que hay un borde válido


def _cargar_perfil():
    """
    Carga los parámetros HSV calibrados desde perfil_pista.json.
    Si no existe el archivo, usa los valores por defecto.

    El perfil es generado por calibrar_pista.py aprendiendo el color
    exacto del amarillo de la pista real bajo las condiciones de luz locales.
    """
    if os.path.exists(PERFIL_JSON):
        try:
            p    = json.load(open(PERFIL_JSON))
            bajo = np.array(p["hsv_bajo"], dtype=np.uint8)
            alto = np.array(p["hsv_alto"], dtype=np.uint8)
            hw   = int(p.get("hw_mediana", 120))   # semiancho de pista en píxeles
            print(f"[OK] Perfil de pista cargado: {PERFIL_JSON}")
            return bajo, alto, hw
        except Exception as e:
            print(f"[WARN] Perfil inválido: {e}")

    print("[INFO] Sin perfil — usando HSV por defecto.")
    print("       Corre calibrar_pista.py para mejorar la detección.")
    return HSV_BAJO_DEF.copy(), HSV_ALTO_DEF.copy(), 120


hsv_bajo, hsv_alto, _hw_init = _cargar_perfil()
_half_width = _hw_init   # estimado dinámico del semiancho de pista en píxeles


def detectar_pista(frame: np.ndarray):
    """
    Detecta los dos bordes amarillos de la pista y calcula el error lateral.

    PIPELINE DE PROCESAMIENTO:
      1. Recortar ROI (ignorar zona superior)
      2. CLAHE → normalizar iluminación
      3. Convertir BGR → HSV
      4. cv2.inRange() → máscara binaria del amarillo
      5. Morfología → limpiar ruido
      6. Momentos → calcular centroide de cada borde
      7. Error = posición del centro de pista − centro del frame

    RETORNA:
        encontrada (bool)     — ¿se detectó la pista?
        error_px   (int)      — positivo = pista a la derecha del centro
        cx_pista   (int|None) — píxel X del centro de pista
        mask       (ndarray)  — máscara binaria para visualización
        lineas     (str)      — "AMBAS" / "IZQ" / "DER" / "NINGUNA"
        cx_izq     (int|None) — posición X del borde izquierdo
        cx_der     (int|None) — posición X del borde derecho
    """
    global _half_width
    alto, ancho = frame.shape[:2]

    # ── Paso 1: Recortar ROI ──────────────────────────────────────────────────
    # Solo analizamos el 65% inferior del frame (donde está la pista)
    y0  = int(alto * ROI_INICIO)
    roi = frame[y0:, :]
    w_r   = roi.shape[1]
    mitad = w_r // 2   # separamos el frame en mitad izquierda y derecha

    # ── Paso 2: CLAHE — normalización adaptativa de iluminación ──────────────
    # CLAHE (Contrast Limited Adaptive Histogram Equalization) ajusta el
    # contraste localmente en bloques de 8×8 píxeles.
    # Resultado: el amarillo aparece consistente aunque haya sombras o luz directa.
    lab       = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)  # espacio LAB separa brillo (L) de color (AB)
    l, a, b_c = cv2.split(lab)
    l         = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    roi_eq    = cv2.cvtColor(cv2.merge([l, a, b_c]), cv2.COLOR_LAB2BGR)

    # ── Paso 3 y 4: Conversión HSV + filtro de color ──────────────────────────
    # cv2.inRange crea una máscara binaria:
    #   255 (blanco) donde el píxel está DENTRO del rango HSV del amarillo
    #   0   (negro)  donde el píxel está fuera
    hsv  = cv2.cvtColor(roi_eq, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_bajo, hsv_alto)

    # ── Paso 5: Morfología — limpiar la máscara ───────────────────────────────
    # OPENING  (erosión → dilatación): elimina píxeles aislados de ruido
    # CLOSING  (dilatación → erosión): rellena huecos internos de las líneas
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  KERNEL_OPEN)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL_CLOSE)

    # ── Paso 6: Momentos para encontrar el centroide de cada borde ───────────
    # Los MOMENTOS de imagen son sumas ponderadas de los píxeles.
    # El centroide (centro de masa) se calcula:
    #   cx = m10 / m00    (m00 = área, m10 = suma de x·píxel)
    #   cy = m01 / m00
    # Esto nos da la posición X promedio de cada borde de la pista.
    cx_izq = cx_der = None

    izq = mask[:, :mitad]   # mitad izquierda de la máscara
    der = mask[:, mitad:]   # mitad derecha de la máscara

    if cv2.countNonZero(izq) >= PIX_MIN:
        m = cv2.moments(izq)
        if m["m00"] > 0:
            cx_izq = int(m["m10"] / m["m00"])      # centroide del borde izquierdo

    if cv2.countNonZero(der) >= PIX_MIN:
        m = cv2.moments(der)
        if m["m00"] > 0:
            cx_der = int(m["m10"] / m["m00"]) + mitad   # centroide del borde derecho (+mitad por offset)

    # ── Paso 7: Calcular el centro de pista y el error lateral ───────────────
    # Si vemos AMBOS bordes → el centro es el promedio entre ellos.
    # Si solo vemos UNO → estimamos el otro usando el semiancho aprendido.
    if cx_izq is not None and cx_der is not None:
        hw = (cx_der - cx_izq) // 2
        if hw > 20:
            # Actualización suave del semiancho (promedio móvil exponencial)
            # Esto "aprende" dinámicamente el ancho de la pista sin necesidad
            # de reentrenamiento: nuevo_valor = 85% anterior + 15% observación
            _half_width = int(0.85 * _half_width + 0.15 * hw)
        cx_pista = (cx_izq + cx_der) // 2
        lineas   = "AMBAS"
    elif cx_izq is not None:
        # Solo vemos el borde izquierdo → el centro está a half_width hacia la derecha
        cx_pista = cx_izq + _half_width
        lineas   = "IZQ"
    elif cx_der is not None:
        # Solo vemos el borde derecho → el centro está a half_width hacia la izquierda
        cx_pista = cx_der - _half_width
        lineas   = "DER"
    else:
        return False, 0, None, mask, "NINGUNA", None, None

    cx_pista = int(np.clip(cx_pista, 0, ancho - 1))

    # ERROR LATERAL = distancia entre el centro de pista y el centro del frame
    # error > 0 → pista está a la DERECHA del centro → hay que girar a la derecha
    # error < 0 → pista está a la IZQUIERDA → hay que girar a la izquierda
    # error ≈ 0 → estamos perfectamente centrados
    error = cx_pista - (ancho // 2)

    return True, error, cx_pista, mask, lineas, cx_izq, cx_der


# ─────────────────────────────────────────────────────────────────────────────
# CONTROLADOR PID — Convierte el error en corrección de dirección
# ─────────────────────────────────────────────────────────────────────────────
#
# PID = Proporcional + Integral + Derivativo
#
#  ┌─────────────────────────────────────────────────────────────────────┐
#  │  error(t) = posición_pista − centro_frame                          │
#  │                                                                     │
#  │  P = KP × error(t)               ← reacciona al error ACTUAL       │
#  │  I = KI × ∫ error(t) dt          ← corrige desviaciones ACUMULADAS │
#  │  D = KD × d(error)/dt            ← frena correcciones BRUSCAS      │
#  │                                                                     │
#  │  salida = P + I + D                                                 │
#  └─────────────────────────────────────────────────────────────────────┘
#
# Analogía: imagina que conduces un auto mirando una línea en el suelo.
#   P → giras el volante proporcionalmente a qué tan lejos estás de la línea
#   I → si llevas mucho tiempo desviado a la izquierda, corriges más fuerte
#   D → si te estás acercando rápido a la línea, empiezas a soltar el volante

KP, KI, KD = 0.009, 0.0001, 0.005   # constantes de ajuste del PID

INT_LIMIT    = 8000    # límite del término integral (evita "integral windup")
ERROR_SUAVE  = 55      # error en píxeles donde considera que es curva suave
ERROR_FUERTE = 190     # error en píxeles donde considera que es curva fuerte

# Umbrales de la salida del PID para clasificar la corrección necesaria
OUT_SUAVE  = 0.25
OUT_MEDIO  = 0.55
OUT_FUERTE = 0.95


class PID:
    """Implementación del controlador PID con anti-windup."""

    def __init__(self):
        self.integral = 0.0    # acumulador del término integral
        self.prev     = 0.0    # error del frame anterior (para término derivativo)
        self.t        = time.time()

    def reset(self):
        """Reinicia el integrador y el derivativo (al cambiar de estado)."""
        self.integral = 0.0
        self.prev     = 0.0
        self.t        = time.time()

    def update(self, error: float) -> float:
        """
        Calcula la corrección PID dado el error actual.

        La derivada d(error)/dt aproxima la VELOCIDAD DE CAMBIO del error:
          - Si el error crece rápido → el robot se está desviando → D frena la corrección
          - Si el error decrece rápido → el robot se acerca a la pista → D reduce el volante

        Anti-windup: np.clip limita el integral para evitar que se acumule
        demasiado cuando el robot está bloqueado o en un estado especial.
        """
        now = time.time()
        dt  = max(0.001, now - self.t)   # tiempo transcurrido desde la última actualización

        # Término integral: acumula el error en el tiempo (con límite anti-windup)
        self.integral = float(
            np.clip(self.integral + error * dt, -INT_LIMIT, INT_LIMIT)
        )

        # Fórmula PID completa:
        #   P = KP × error
        #   I = KI × integral
        #   D = KD × (cambio_de_error / tiempo)
        salida = (
            KP * error +
            KI * self.integral +
            KD * (error - self.prev) / dt
        )

        self.prev = error
        self.t    = now
        return float(salida)


pid = PID()


def orden_pid(error: float):
    """
    Convierte el error lateral y la salida del PID en una orden de movimiento.

    La salida del PID es un número continuo; aquí lo clasificamos en
    6 niveles de giro (3 izquierda, 3 derecha) + avanzar recto.
    """
    ctrl = pid.update(error)

    # Velocidad base: si el error es pequeño vamos rápido, si es grande vamos lento
    base = "AVANZAR_RAPIDO" if abs(error) < ERROR_SUAVE else "AVANZAR_LENTO"

    if   ctrl < -OUT_FUERTE: return f"GIRAR_IZQ|CUELLO:0",      f"{base} PID↑IZQ"
    elif ctrl >  OUT_FUERTE: return f"GIRAR_DER|CUELLO:0",      f"{base} PID↑DER"
    elif ctrl < -OUT_MEDIO:  return f"GIRO_MEDIO_IZQ|CUELLO:0", f"{base} PID→IZQ"
    elif ctrl >  OUT_MEDIO:  return f"GIRO_MEDIO_DER|CUELLO:0", f"{base} PID→DER"
    elif ctrl < -OUT_SUAVE:  return f"GIRO_SUAVE_IZQ|CUELLO:0", f"{base} PID~IZQ"
    elif ctrl >  OUT_SUAVE:  return f"GIRO_SUAVE_DER|CUELLO:0", f"{base} PID~DER"
    return f"{base}|CUELLO:0", "Centrado"


# ─────────────────────────────────────────────────────────────────────────────
# GESTOR DE SEÑALES — Lee las detecciones de la red neuronal de señales
# ─────────────────────────────────────────────────────────────────────────────
#
# La red neuronal no es perfecta: puede detectar una señal en un frame
# y no verla en el siguiente (falsos positivos intermitentes).
# Para evitar reaccionar a detecciones erróneas usamos:
#
#   1. UMBRAL DE CONFIANZA (CONF_SENAL_MIN):
#      La red neuronal asigna una confianza 0.0–1.0 a cada detección.
#      Esta confianza viene de la función SIGMOID aplicada a la salida de la red:
#        confianza = σ(logit) = 1 / (1 + e^(-logit))
#      Solo aceptamos detecciones con confianza ≥ 45%.
#
#   2. VOTACIÓN POR FRAMES (FRAMES_CONFIRMAR):
#      La señal debe aparecer en al menos 2 frames seguidos para confirmarse.
#      Esto elimina detecciones fugaces.
#
#   3. TTL (Time To Live):
#      Una vez confirmada, la señal permanece activa TTL_SENAL segundos
#      aunque la red no la vea (útil cuando el robot ya pasó la señal).

NOMBRES_SENAL    = ["FLECHA_IZQ", "FLECHA_DER", "STOP", "CEDA"]
CONF_SENAL_MIN   = 0.45     # confianza mínima (salida de sigmoid): 45%
TTL_SENAL        = 2.5      # segundos que la señal queda activa sin redetectarse
FRAMES_CONFIRMAR = 2        # cuántos frames seguidos necesita para confirmar
TIEMPO_MIN_GIRO  = 1.2      # segundos mínimos ejecutando un giro de flecha
COOLDOWN_STOP    = 6.0      # segundos entre dos detecciones de STOP (evita loops)

_COL_SENAL = {
    "FLECHA_IZQ": (0, 255, 255),
    "FLECHA_DER": (0, 200, 255),
    "STOP":       (0,   0, 255),
    "CEDA":       (0, 140, 255),
}


class GestorSenal:
    """
    Administra el estado de la señal de tráfico detectada.

    Implementa el patrón de votación por mayoría para filtrar
    detecciones falsas de la red neuronal.
    """

    def __init__(self):
        self.tipo   = None
        self.conf   = 0.0
        self.t      = 0.0
        self.bbox   = None
        self._votos = deque(maxlen=FRAMES_CONFIRMAR + 2)   # ventana deslizante de votos
        self.viz    = []   # cajas para dibujar en pantalla

    def actualizar(self, tipo_det, conf, bbox):
        """
        Recibe la detección del frame actual y actualiza el estado.

        tipo_det: nombre de la señal detectada (o None si no se detectó nada)
        conf: confianza de la red neuronal [0.0 – 1.0]
        bbox: coordenadas (x1, y1, x2, y2) del bounding box
        """
        self._votos.append(tipo_det)   # agrega el voto de este frame a la ventana
        ahora = time.time()

        if tipo_det:
            # Cuenta cuántos de los últimos frames votaron por esta misma señal
            votos_a_favor = sum(1 for v in self._votos if v == tipo_det)

            if votos_a_favor >= FRAMES_CONFIRMAR and conf >= CONF_SENAL_MIN:
                # Señal confirmada: suficientes votos Y confianza alta
                self.tipo = tipo_det
                self.conf = conf
                self.t    = ahora
                self.bbox = bbox
        elif ahora - self.t > TTL_SENAL:
            # La señal venció: no se detecta hace demasiado tiempo
            self.tipo = None
            self.conf = 0.0
            self.bbox = None

        # Actualizar cajas para visualización
        self.viz = []
        if self.activa and self.bbox:
            x1, y1, x2, y2 = self.bbox
            col = _COL_SENAL.get(self.tipo, (200, 200, 200))
            self.viz.append((x1, y1, x2, y2, col, f"{self.tipo} {self.conf:.0%}"))

    def resumen(self):
        return f"{self.tipo} {self.conf:.0%}" if self.activa else "—"

    @property
    def activa(self):
        """True si la señal fue detectada recientemente y no venció el TTL."""
        return self.tipo is not None and time.time() - self.t <= TTL_SENAL

    @property
    def hay_flecha(self):
        return self.activa and self.tipo.startswith("FLECHA")

    @property
    def dir_flecha(self):
        return self.tipo.replace("FLECHA_", "") if self.hay_flecha else None

    @property
    def hay_stop(self):
        return self.activa and self.tipo == "STOP"

    @property
    def hay_ceda(self):
        return self.activa and self.tipo == "CEDA"


senal = GestorSenal()


# ─────────────────────────────────────────────────────────────────────────────
# DETECTOR DE OBJETOS — Red neuronal pre-entrenada en dataset COCO
# ─────────────────────────────────────────────────────────────────────────────
#
# La red detecta 80 clases de objetos. Nos interesan solo:
#   clase 0  → personas (PEATON)
#   clase 2  → autos    (CARRO)
#   clase 9  → semáforos
#   clase 11 → señal de stop (del dataset COCO, diferente a la nuestra)
#
# La salida de la red para cada detección incluye:
#   - Bounding box (x1, y1, x2, y2) en píxeles
#   - Confianza: probabilidad de que sea ese objeto [0–1] (via sigmoid)
#   - Clase: índice del objeto detectado
#
# "Proximidad" = qué porcentaje del frame ocupa el bounding box.
# Un objeto grande (alta proximidad) está CERCA del robot.

_CLASES_INTERES  = {0: "PEATON", 2: "CARRO", 9: "SEMAFORO", 11: "STOP_SEÑAL"}
_CLASES_OBSTACULO = {0, 2}    # clases que se consideran obstáculos físicos
_COLORES_DETECCION = {
    0:  (0, 165, 255),   # naranja = peatón
    2:  (255, 0, 0),     # azul    = carro
    9:  (0, 255, 255),   # amarillo= semáforo
    11: (0, 0, 255),     # rojo    = stop COCO
}


def _clasificar_color_semaforo(recorte_imagen) -> str:
    """
    Determina el color del semáforo usando filtros HSV sobre el recorte.

    No usa red neuronal: aplica el mismo principio de filtro HSV que
    la detección de pista, pero para detectar rojo/amarillo/verde.
    Devuelve el color con más píxeles detectados.
    """
    if recorte_imagen is None or recorte_imagen.size == 0:
        return "DESCONOCIDO"

    recorte = cv2.resize(recorte_imagen, (80, 160))
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)

    # Filtros por color (rangos HSV):
    rojo1 = cv2.inRange(hsv, (0,   80, 80), (10,  255, 255))   # rojo bajo
    rojo2 = cv2.inRange(hsv, (170, 80, 80), (180, 255, 255))   # rojo alto (el rojo "parte" en HSV)
    amarillo = cv2.inRange(hsv, (18,  80, 80), (35,  255, 255))
    verde    = cv2.inRange(hsv, (40,  70, 70), (90,  255, 255))

    px_rojo    = cv2.countNonZero(cv2.bitwise_or(rojo1, rojo2))
    px_amarillo = cv2.countNonZero(amarillo)
    px_verde   = cv2.countNonZero(verde)

    maximo = max(px_rojo, px_amarillo, px_verde)
    if maximo < 35:
        return "DESCONOCIDO"   # muy pocos píxeles → no es un semáforo claro

    if maximo == px_rojo:    return "ROJO"
    if maximo == px_amarillo: return "AMARILLO"
    return "VERDE"


class DetectorObjetos:
    """
    Almacena y gestiona las detecciones de la red neuronal de objetos.

    TTL: las detecciones viven 0.65 segundos antes de considerarse viejas.
    Esto evita que una detección de un frame antiguo afecte decisiones actuales.
    """
    TTL = 0.65   # segundos de vida de una detección

    def __init__(self):
        self.hay_stop    = False
        self.semaforo    = False
        self.color_sem   = "NINGUNO"
        self.obstaculo   = False
        self.cajas       = []      # lista de bounding boxes para dibujar
        self._timestamp  = 0.0

    def actualizar(self, frame, resultados_red):
        """
        Procesa los resultados crudos de la red neuronal y extrae información útil.

        resultados_red: lista de objetos Result devueltos por la red neuronal.
        Cada Result contiene .boxes con los bounding boxes detectados.
        """
        alto, ancho = frame.shape[:2]
        area_frame  = ancho * alto

        # Resetear estado antes de procesar el nuevo frame
        self.hay_stop  = False
        self.semaforo  = False
        self.color_sem = "NINGUNO"
        self.obstaculo = False
        self.cajas     = []
        self._timestamp = time.time()

        for resultado in resultados_red:
            if resultado.boxes is None:
                continue
            for caja in resultado.boxes:
                clase_id = int(caja.cls[0])
                if clase_id not in _CLASES_INTERES:
                    continue   # ignorar objetos que no nos interesan

                x1, y1, x2, y2 = map(int, caja.xyxy[0])

                # PROXIMIDAD: área del bounding box como % del frame
                # Un carro que ocupa el 5% del frame está cerca; el 0.5% está lejos.
                area_objeto = max(1, (x2 - x1) * (y2 - y1))
                proximidad  = area_objeto / area_frame * 100.0

                nombre = _CLASES_INTERES[clase_id]

                if clase_id == 11 and proximidad > 0.55:
                    # Stop detectado por la red COCO (complementa la red de señales propia)
                    self.hay_stop = True

                elif clase_id == 9 and proximidad > 0.20:
                    # Semáforo detectado: clasificar su color con HSV
                    self.semaforo  = True
                    self.color_sem = _clasificar_color_semaforo(
                        frame[max(0, y1):y2, max(0, x1):x2]
                    )

                elif clase_id in _CLASES_OBSTACULO:
                    # Obstáculo físico: solo bloqueante si está en la zona central
                    # y es suficientemente grande (proximidad > 1.8%)
                    cx_objeto = (x1 + x2) / 2
                    en_zona_central = ancho * 0.3 <= cx_objeto <= ancho * 0.7
                    en_zona_baja    = y2 >= alto * 0.35
                    if en_zona_central and en_zona_baja and proximidad > 1.8:
                        self.obstaculo = True

                color = _COLORES_DETECCION.get(clase_id, (200, 200, 200))
                self.cajas.append((x1, y1, x2, y2, color, f"{nombre} {proximidad:.1f}%"))

    def vigente(self):
        """True si la última detección fue hace menos de TTL segundos."""
        return (time.time() - self._timestamp) < self.TTL


mundo = DetectorObjetos()


# ─────────────────────────────────────────────────────────────────────────────
# PILOTO — Máquina de estados finitos
# ─────────────────────────────────────────────────────────────────────────────
#
# Una MÁQUINA DE ESTADOS define el comportamiento del robot como una serie
# de ESTADOS discretos y TRANSICIONES entre ellos.
#
# ESTADOS:
#   SEGUIR    → modo normal: sigue la pista usando PID
#   FLECHA    → ejecuta el giro indicado por la señal de flecha
#   BUSCAR    → pista perdida: intenta recuperarla girando
#   STOP      → detenido por señal STOP (espera TIEMPO_STOP segundos)
#   POST_STOP → avanza lento para cruzar la señal de stop
#   CEDA      → detenido brevemente por señal CEDA
#   POST_CEDA → avanza lento para salir del CEDA
#   SEMAFORO  → detenido por semáforo rojo o amarillo
#   ESQUIVAR  → maniobra para rodear un obstáculo físico
#
# PRIORIDADES (de mayor a menor):
#   Semáforo rojo/amarillo > STOP > CEDA > Obstáculo físico > Seguir pista

VENTANA_VOTOS    = 4    # cuántos frames usar para suavizar las órdenes PID
FRAMES_SIN_PISTA = 14   # frames consecutivos sin pista antes de entrar a BUSCAR
TIEMPO_STOP      = 3.0  # segundos detenido en señal de STOP
TIEMPO_CEDA      = 1.5  # segundos detenido en señal de CEDA
DIST_OBST_CM     = 32.0 # distancia en cm del sensor ultrasónico para frenar


class Piloto:
    """Controlador de la máquina de estados del robot."""

    def __init__(self):
        self.estado     = "SEGUIR"
        self.t_estado   = time.time()
        self.votos      = deque(maxlen=VENTANA_VOTOS)
        self.sin_pista  = 0
        self.ultima_dir = "DER"       # última dirección de curva conocida
        self.decision   = "INICIANDO"
        self.t_stop     = 0.0
        self.t_ceda     = 0.0
        self.maniobra   = "DER"
        self.esp_izq    = 100.0   # distancia escaneada hacia la izquierda (cm)
        self.esp_der    = 100.0   # distancia escaneada hacia la derecha (cm)

    def cambiar(self, nuevo_estado):
        """Cambia al nuevo estado e imprime la transición."""
        if self.estado != nuevo_estado:
            print(f"[ESTADO] {self.estado} → {nuevo_estado}")
            self.estado   = nuevo_estado
            self.t_estado = time.time()

    def votar(self, orden):
        """
        Suaviza las órdenes del PID usando votación por mayoría.

        Sin este filtro, una pequeña oscilación del PID puede hacer que
        el robot alterne entre GIRAR_IZQ y GIRAR_DER frame a frame.
        Con el voto de la ventana de los últimos N frames, la orden más
        frecuente "gana" y el movimiento es más suave.
        """
        self.votos.append(orden)
        return Counter(self.votos).most_common(1)[0][0]   # orden más votada


piloto = Piloto()


def decidir(pista_ok: bool, error: int, dist_sensor: float) -> str:
    """
    Cerebro de decisión: evalúa el estado del mundo y elige la acción.

    Implementa la máquina de estados. Cada frame:
      1. Evalúa si debe cambiar de estado (alta prioridad: semáforo, stop, etc.)
      2. Ejecuta la lógica del estado actual
      3. Retorna la orden en formato "ACCION|CUELLO:angulo"

    Argumentos:
        pista_ok    — ¿la detección HSV encontró la pista?
        error       — error lateral en píxeles (salida de detectar_pista)
        dist_sensor — distancia del sensor ultrasónico en cm
    """
    orden = "DETENER|CUELLO:0"
    ahora = time.time()
    dt    = ahora - piloto.t_estado    # tiempo que llevamos en el estado actual
    det   = mundo if mundo.vigente() else None   # detector de objetos (None si datos viejos)

    # ── TRANSICIONES DE ALTA PRIORIDAD ───────────────────────────────────────
    # Se evalúan ANTES de la lógica del estado actual.
    # Orden de prioridad (de mayor a menor):

    if det and det.semaforo and det.color_sem in ("ROJO", "AMARILLO"):
        # Semáforo en rojo o amarillo → parar inmediatamente
        if piloto.estado != "SEMAFORO":
            piloto.cambiar("SEMAFORO")

    elif (det and det.hay_stop) or senal.hay_stop:
        # Señal de STOP detectada (por red COCO o red de señales propia)
        # El cooldown evita que el robot frene múltiples veces por el mismo stop
        if (ahora - piloto.t_stop > COOLDOWN_STOP
                and piloto.estado not in ("STOP", "POST_STOP")):
            piloto.t_stop = ahora
            piloto.cambiar("STOP")

    elif senal.hay_ceda:
        if (ahora - piloto.t_ceda > COOLDOWN_STOP
                and piloto.estado not in ("CEDA", "POST_CEDA")):
            piloto.t_ceda = ahora
            piloto.cambiar("CEDA")

    elif dist_sensor < DIST_OBST_CM or (det and det.obstaculo):
        # Obstáculo físico → activar maniobra de evasión
        if piloto.estado in ("SEGUIR", "BUSCAR", "FLECHA"):
            piloto.cambiar("ESQUIVAR")

    # ── LÓGICA POR ESTADO ────────────────────────────────────────────────────
    e = piloto.estado

    if e == "SEGUIR":
        # Modo normal: seguir pista con PID
        if not pista_ok:
            piloto.sin_pista += 1
            orden = "AVANZAR_LENTO|CUELLO:0"
            piloto.decision = f"Pista perdida ({piloto.sin_pista})"
            if piloto.sin_pista > FRAMES_SIN_PISTA:
                pid.reset()
                piloto.cambiar("FLECHA" if senal.hay_flecha else "BUSCAR")
        elif senal.hay_flecha:
            # Flecha confirmada → priorizar giro sobre seguir la pista
            piloto.sin_pista = 0
            pid.reset()
            piloto.cambiar("FLECHA")
            orden = "AVANZAR_LENTO|CUELLO:0"
            piloto.decision = f"Flecha→{senal.dir_flecha}"
        else:
            piloto.sin_pista = 0
            if abs(error) > ERROR_SUAVE:
                piloto.ultima_dir = "DER" if error > 0 else "IZQ"
            raw, piloto.decision = orden_pid(error)
            orden = piloto.votar(raw)   # suaviza con votación

    elif e == "FLECHA":
        # Ejecutar el giro indicado por la flecha
        pid.reset()
        if not senal.hay_flecha and dt > 0.5:
            piloto.cambiar("BUSCAR")
            orden = "AVANZAR_LENTO|CUELLO:0"
            piloto.decision = "Flecha perdida → buscando"
        elif pista_ok and dt > TIEMPO_MIN_GIRO:
            # Giro completado: reencontró la pista y giró el mínimo de tiempo
            piloto.cambiar("SEGUIR")
            orden = "AVANZAR_LENTO|CUELLO:0"
            piloto.decision = "Giro completado"
        else:
            d = senal.dir_flecha or piloto.ultima_dir
            if   d == "IZQ": orden = "GIRAR_IZQ|CUELLO:0"
            elif d == "DER": orden = "GIRAR_DER|CUELLO:0"
            else:            orden = "AVANZAR_LENTO|CUELLO:0"
            piloto.decision = f"Girando→{d} ({dt:.1f}s)"

    elif e == "BUSCAR":
        # Pista perdida: girar progresivamente para reencontrarla
        pid.reset()
        if pista_ok:
            piloto.sin_pista = 0
            piloto.cambiar("SEGUIR")
            orden = "AVANZAR_LENTO|CUELLO:0"
            piloto.decision = "Pista reencontrada"
        elif senal.hay_flecha:
            piloto.cambiar("FLECHA")
            orden = "AVANZAR_LENTO|CUELLO:0"
            piloto.decision = "Flecha detectada"
        else:
            # Escalada progresiva: primero avanza, luego giro medio, luego giro fuerte
            d = piloto.ultima_dir
            if   dt < 0.8:  orden = "AVANZAR_LENTO|CUELLO:0";    piloto.decision = "Buscando…"
            elif dt < 1.8:  orden = f"GIRO_MEDIO_{d}|CUELLO:0";  piloto.decision = f"Giro med→{d}"
            elif dt < 3.2:  orden = f"GIRAR_{d}|CUELLO:0";       piloto.decision = f"Giro fuerte→{d}"
            else:           orden = "RETROCEDER|CUELLO:0";        piloto.decision = "Retrocediendo"

    elif e == "SEMAFORO":
        orden = "DETENER|CUELLO:0"
        piloto.decision = f"Semáforo {det.color_sem if det else '?'}"
        # Continúa cuando cambia a verde o si los datos son muy viejos
        if (det and det.semaforo and det.color_sem == "VERDE") or \
           (not (det and det.semaforo) and dt > 2.0):
            piloto.cambiar("SEGUIR")

    elif e == "STOP":
        orden = "DETENER|CUELLO:0"
        piloto.decision = f"STOP: {TIEMPO_STOP - dt:.1f}s"
        if dt > TIEMPO_STOP:
            piloto.cambiar("POST_STOP")

    elif e == "POST_STOP":
        orden = "AVANZAR_LENTO|CUELLO:0"
        piloto.decision = "Saliendo STOP"
        if dt > 1.0:
            piloto.cambiar("SEGUIR")

    elif e == "CEDA":
        orden = "DETENER|CUELLO:0"
        piloto.decision = f"CEDA: {TIEMPO_CEDA - dt:.1f}s"
        if dt > TIEMPO_CEDA:
            piloto.cambiar("POST_CEDA")

    elif e == "POST_CEDA":
        orden = "AVANZAR_LENTO|CUELLO:0"
        piloto.decision = "Saliendo CEDA"
        if dt > 0.8:
            piloto.cambiar("SEGUIR")

    elif e == "ESQUIVAR":
        # Maniobra de evasión: frenar → escanear → girar hacia el lado libre
        # El cuello del robot es un sensor ultrasónico giratorio que apunta
        # a izquierda (CUELLO:45) o derecha (CUELLO:-45) para medir el espacio.
        if   dt < 0.25:
            orden = "DETENER|CUELLO:0";   piloto.decision = "Frenando"
        elif dt < 1.0:
            orden = "DETENER|CUELLO:45";  piloto.decision = "Escaneando IZQ"
            piloto.esp_izq = dist_sensor   # guardar distancia a la izquierda
        elif dt < 1.8:
            orden = "DETENER|CUELLO:-45"; piloto.decision = "Escaneando DER"
            piloto.esp_der = dist_sensor   # guardar distancia a la derecha
        elif dt < 3.5:
            # Girar hacia el lado con más espacio libre
            d = "IZQ" if piloto.esp_izq > piloto.esp_der else "DER"
            piloto.maniobra = d
            orden = f"GIRAR_{d}|CUELLO:0"
            piloto.decision = f"Evasión→{d}"
        else:
            piloto.cambiar("BUSCAR")
            orden = "AVANZAR_LENTO|CUELLO:0"

    else:
        orden = "DETENER|CUELLO:0"
        piloto.decision = "Estado inválido"

    return orden


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DE REDES NEURONALES
# ─────────────────────────────────────────────────────────────────────────────
# Las redes neuronales ya fueron ENTRENADAS previamente.
# Aquí solo CARGAMOS los pesos (archivo .pt) para hacer inferencia.
#
# Inferencia = pasar un frame por la red y obtener detecciones.
# No hay aprendizaje en tiempo real: los pesos son fijos durante la conducción.

print("[INFO] Cargando redes neuronales...")

try:
    red_objetos = YOLO(ARCHIVO_RED_OBJETOS)   # red detectora de objetos COCO
    print(f"[OK] Red de objetos cargada: {ARCHIVO_RED_OBJETOS}")
except Exception as e:
    print(f"[ERROR] No se pudo cargar red de objetos: {e}")
    sys.exit(1)

red_senales = None
if os.path.exists(ARCHIVO_RED_SENALES):
    try:
        red_senales = YOLO(ARCHIVO_RED_SENALES)   # red detectora de señales propia
        print(f"[OK] Red de señales cargada: {ARCHIVO_RED_SENALES}")
    except Exception as e:
        print(f"[WARN] No se pudo cargar red de señales: {e}")
else:
    print(f"[WARN] Sin modelo de señales ({ARCHIVO_RED_SENALES} no encontrado).")
    print("       Para generarlo: python entrenar_senales.py")


# ─────────────────────────────────────────────────────────────────────────────
# SERVIDOR TCP — Recibe frames del robot y envía órdenes de movimiento
# ─────────────────────────────────────────────────────────────────────────────

def recvall(sock, n: int):
    """Lee exactamente n bytes del socket (TCP puede fragmentar los datos)."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None   # conexión cerrada
        buf.extend(chunk)
    return bytes(buf)


# Configurar socket TCP con buffer grande para no perder frames
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)      # sin buffering de Nagle
srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024 * 1024)  # buffer 32 MB
srv.bind((HOST, PORT))
srv.listen(1)
print(f"\n[INFO] Esperando conexión del robot en puerto {PORT}...")

conn, addr = srv.accept()
conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024 * 1024)
print(f"[OK] Robot conectado desde: {addr}")


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZACIÓN — HUD (Heads-Up Display)
# ─────────────────────────────────────────────────────────────────────────────
MOSTRAR   = True     # mostrar ventana gráfica
MAX_ANCHO = 1100     # ancho máximo de la ventana en píxeles


def dibujar(frame, pista_ok, cx_pista, cx_izq, cx_der,
            error, mask, orden, dist, fps, ping):
    """Dibuja el estado del sistema sobre el frame para monitoreo visual."""
    alto, ancho = frame.shape[:2]
    viz  = frame.copy()
    y0   = int(alto * ROI_INICIO)
    cx_f = ancho // 2   # centro horizontal del frame

    # Línea horizontal: inicio del ROI de detección
    cv2.line(viz, (0, y0), (ancho, y0), (80, 80, 200), 1)
    # Línea vertical: centro del frame (referencia para el error)
    cv2.line(viz, (cx_f, y0), (cx_f, alto), (180, 180, 180), 1)

    # Centro de pista y bordes detectados
    if pista_ok and cx_pista is not None:
        cy_v = y0 + (alto - y0) // 2
        cv2.line(viz,   (cx_pista, y0), (cx_pista, alto), (0, 255, 0), 2)   # línea verde = centro pista
        cv2.circle(viz, (cx_pista, cy_v), 10, (0, 255, 0), -1)
        if cx_izq is not None:
            cv2.circle(viz, (cx_izq, cy_v), 6, (0, 255, 255), 2)   # cian = borde izquierdo
        if cx_der is not None:
            cv2.circle(viz, (cx_der, cy_v), 6, (255, 255, 0), 2)   # amarillo = borde derecho

    # Bounding boxes de objetos detectados por la red neuronal
    if mundo.vigente():
        for x1, y1b, x2, y2b, col, etq in mundo.cajas:
            cv2.rectangle(viz, (x1, y1b), (x2, y2b), col, 2)
            cv2.putText(viz, etq, (x1, max(18, y1b - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)

    # Bounding boxes de señales detectadas
    for x1, y1b, x2, y2b, col, etq in senal.viz:
        cv2.rectangle(viz, (x1, y1b), (x2, y2b), col, 3)
        cv2.putText(viz, etq, (x1, max(18, y1b - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

    # HUD: panel de información en la parte superior
    s_col   = _COL_SENAL.get(senal.tipo, (120, 120, 120)) if senal.activa else (100, 100, 100)
    red_txt = "Señales: OK" if red_senales else "Señales: SIN MODELO — ejecuta entrenar_senales.py"
    red_col = (0, 200, 0) if red_senales else (0, 80, 255)

    cv2.rectangle(viz, (0, 0), (ancho, 130), (0, 0, 0), -1)
    for txt, pos, sz, col in [
        (f"Estado: {piloto.estado}   {piloto.decision}",
         (8, 25), 0.58, (0, 255, 0)),
        (f"Orden: {orden}   Dist:{dist:.1f}cm   FPS:{fps:.0f}   Ping:{ping:.0f}ms",
         (8, 50), 0.48, (220, 220, 220)),
        (f"Pista: {'OK' if pista_ok else 'PERDIDA'}   Err:{error:+d}px   hw:{_half_width}px",
         (8, 75), 0.48, (0, 220, 220)),
        (f"Señal activa: {senal.resumen()}",
         (8, 100), 0.55, s_col),
        (red_txt,
         (8, 122), 0.40, red_col),
    ]:
        cv2.putText(viz, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, sz, col, 2)

    # Redimensionar si el frame es muy ancho
    if ancho > MAX_ANCHO:
        esc = MAX_ANCHO / ancho
        viz = cv2.resize(viz, (MAX_ANCHO, int(alto * esc)))
    return viz


# ─────────────────────────────────────────────────────────────────────────────
# LOOP PRINCIPAL — Procesa cada frame recibido del robot
# ─────────────────────────────────────────────────────────────────────────────
#
# Por cada frame:
#   1. Recibir header + imagen via TCP
#   2. Detectar pista (HSV + morfología + momentos)
#   3. Pasar por la red de objetos → obstáculos, semáforos
#   4. Pasar por la red de señales → flechas, stop, ceda
#   5. Decidir acción (máquina de estados + PID)
#   6. Enviar orden al robot via TCP
#   7. Actualizar visualización

frame_id = 0
fps_t    = time.time()
fps_cnt  = 0
fps      = 0.0

print("\n[INFO] Iniciando loop principal. Presiona 'q' para salir.\n")

while True:
    try:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # ── 1. Recibir datos del robot ────────────────────────────────────────
        header_bytes = recvall(conn, HEADER_SIZE)
        if header_bytes is None:
            break

        pay_sz, t_envio, dist, alto, ancho, canales = struct.unpack(
            HEADER_FORMAT, header_bytes
        )

        imagen_bytes = recvall(conn, pay_sz)
        if imagen_bytes is None:
            break

        # Latencia de red = tiempo desde que el robot envió el frame hasta ahora
        ping = (time.time() - t_envio) * 1000.0   # ms

        # Reconstruir la imagen desde bytes
        frame = np.frombuffer(imagen_bytes, dtype=np.uint8)
        try:
            frame = frame.reshape((alto, ancho, canales))
        except ValueError:
            print("[WARN] Frame corrupto, descartando")
            continue
        if canales != 3:
            frame = frame[:, :, :3]

        frame_id += 1

        # ── 2. Detectar pista mediante filtro HSV ────────────────────────────
        pista_ok, error, cx_pista, mask, lineas, cx_izq, cx_der = detectar_pista(frame)

        # ── 3. Red neuronal de objetos (personas, autos, semáforos) ──────────
        # predict() hace la INFERENCIA: pasa el frame por la red y devuelve detecciones.
        # imgsz=640: escala el frame a 640×640 antes de pasarlo por la red.
        # conf=0.38: descarta detecciones con confianza < 38%.
        try:
            resultados_objetos = red_objetos.predict(
                frame, imgsz=640, conf=0.38, iou=0.60, verbose=False, device=DEVICE
            )
            mundo.actualizar(frame, resultados_objetos)
        except Exception as e:
            print(f"[WARN] Red de objetos: {e}")

        # ── 4. Red neuronal de señales (flechas, stop, ceda) ─────────────────
        if red_senales is not None:
            try:
                resultados_senales = red_senales.predict(
                    frame, imgsz=640, conf=CONF_SENAL_MIN, verbose=False, device=DEVICE
                )
                # Quedarnos con la detección de mayor confianza
                mejor_tipo  = None
                mejor_conf  = 0.0
                mejor_bbox  = None
                for resultado in resultados_senales:
                    if resultado.boxes is None:
                        continue
                    for caja in resultado.boxes:
                        clase_id = int(caja.cls[0])
                        conf     = float(caja.conf[0])   # confianza vía sigmoid [0–1]
                        if clase_id < len(NOMBRES_SENAL) and conf > mejor_conf:
                            mejor_conf = conf
                            mejor_tipo = NOMBRES_SENAL[clase_id]
                            mejor_bbox = tuple(map(int, caja.xyxy[0]))
                senal.actualizar(mejor_tipo, mejor_conf, mejor_bbox)
            except Exception as e:
                print(f"[WARN] Red de señales: {e}")

        # ── 5. Decidir acción y enviar al robot ───────────────────────────────
        orden = decidir(pista_ok, error, dist)
        conn.sendall(orden.encode())   # enviar orden como texto via TCP

        # ── 6. Calcular FPS ───────────────────────────────────────────────────
        fps_cnt += 1
        now = time.time()
        if now - fps_t >= 1.0:
            fps     = fps_cnt / (now - fps_t)
            fps_cnt = 0
            fps_t   = now

        # ── 7. Visualización ──────────────────────────────────────────────────
        if MOSTRAR:
            viz = dibujar(frame, pista_ok, cx_pista, cx_izq, cx_der,
                          error, mask, orden, dist, fps, ping)
            cv2.imshow("Autopilot v2 — Cerebro RTX", viz)
            if mask is not None:
                cv2.imshow("Máscara HSV (amarillo detectado)", mask)

    except Exception as e:
        import traceback
        print("[ERROR]", e)
        traceback.print_exc()
        break

# ── Cierre limpio ─────────────────────────────────────────────────────────────
conn.close()
srv.close()
cv2.destroyAllWindows()
print("[INFO] Cerebro v2 apagado correctamente.")
