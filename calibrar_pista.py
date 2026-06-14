"""
╔══════════════════════════════════════════════════════════════════════════════╗
║             CALIBRADOR DE PISTA — CEREBRO RTX                              ║
║                                                                             ║
║  ¿QUÉ HACE ESTE SCRIPT?                                                    ║
║    Aprende automáticamente el color exacto del amarillo de la pista         ║
║    bajo las condiciones de luz de tu ambiente específico.                   ║
║                                                                             ║
║    Es una forma de CALIBRACIÓN DE PARÁMETROS por observación:               ║
║    en lugar de ajustar parámetros a mano, el script los APRENDE             ║
║    analizando estadísticamente cientos de frames reales.                    ║
║                                                                             ║
║  USO:                                                                       ║
║    1. Ejecutá este script ANTES que el cerebro principal                    ║
║    2. Mové el carro manualmente por toda la pista UNA vez                   ║
║    3. Presioná ENTER en la consola cuando termines                          ║
║    4. El script analiza los frames y guarda perfil_pista.json               ║
║    5. El cerebro carga ese perfil automáticamente al iniciar                ║
║                                                                             ║
║  PARÁMETROS QUE APRENDE (los "pesos" de nuestro detector de color):         ║
║    • Rango HSV del amarillo real (H bajo/alto, S bajo/alto, V bajo/alto)   ║
║    • Semiancho de la pista en píxeles (hw_mediana)                          ║
║    • Aspect-ratio típico de los blobs amarillos                             ║
║    • Posición vertical esperada de la pista en el ROI                      ║
║    • Mínimo de píxeles para considerar una detección válida                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import socket
import struct
import cv2
import numpy as np
import time
import json
import threading
import sys
import os
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE RED (debe coincidir con cerebro_rtx.py)
# ─────────────────────────────────────────────────────────────────────────────
HOST           = "0.0.0.0"
PORT           = 8485
HEADER_FORMAT  = ">QddIIB"
HEADER_SIZE    = struct.calcsize(HEADER_FORMAT)
ARCHIVO_PERFIL = "perfil_pista.json"   # donde guardaremos los parámetros aprendidos

# ─────────────────────────────────────────────────────────────────────────────
# REGIÓN DE INTERÉS — igual que en cerebro_rtx.py
# ─────────────────────────────────────────────────────────────────────────────
# Solo analizamos el 70% inferior del frame.
# La parte superior suele ser pared o fondo, no pista.
ROI_INICIO = 0.30

# ─────────────────────────────────────────────────────────────────────────────
# RANGO DE BÚSQUEDA INICIAL — amplio para capturar todos los amarillos
# ─────────────────────────────────────────────────────────────────────────────
# Durante la calibración usamos un rango HSV MUY AMPLIO para no perdernos
# ningún píxel del amarillo real. Luego, el análisis estadístico nos dará
# el rango PRECISO para ese ambiente específico.
#
# ¿POR QUÉ HSV?
#   H (Hue/Matiz): el "color puro" sin mezcla de brillo. El amarillo = H ≈ 8–50
#   S (Saturation): qué tan "puro" es el color. 0 = gris, 255 = color puro
#   V (Value/Brillo): luminosidad. 0 = negro, 255 = máximo brillo
#
#   En BGR el amarillo puede verse completamente distinto bajo una lámpara
#   fluorescente vs. luz solar. En HSV, el Hue del amarillo siempre cae
#   en el mismo rango aunque cambie la iluminación.
AMARILLO_BUSQUEDA_BAJO = np.array([8,  30, 50],  dtype=np.uint8)
AMARILLO_BUSQUEDA_ALTO = np.array([50, 255, 255], dtype=np.uint8)

print("=" * 60)
print("  CALIBRADOR DE PISTA — CEREBRO RTX")
print("=" * 60)
print()


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIÓN AUXILIAR: Recibir datos TCP completos
# ─────────────────────────────────────────────────────────────────────────────
def recvall(conn, n):
    """
    Lee exactamente n bytes del socket TCP.
    TCP puede fragmentar los datos en múltiples paquetes,
    por eso leemos en loop hasta completar n bytes.
    """
    data = bytearray()
    while len(data) < n:
        paquete = conn.recv(n - len(data))
        if not paquete:
            return None   # conexión cerrada
        data.extend(paquete)
    return bytes(data)


# ─────────────────────────────────────────────────────────────────────────────
# HILO PARALELO: Espera ENTER para terminar la calibración
# ─────────────────────────────────────────────────────────────────────────────
# Usamos un hilo (thread) separado para poder escuchar el teclado
# MIENTRAS el loop principal sigue recibiendo y analizando frames.
# Un threading.Event es un flag compartido entre hilos: cuando se hace
# .set() en un hilo, el otro puede detectarlo con .is_set().
terminar = threading.Event()

def esperar_enter():
    print("\n  >>> Mové el carro por toda la pista (ida y vuelta si es posible).")
    print("  >>> Cuando termines de recorrer la pista, presioná ENTER <<<\n")
    input()
    terminar.set()   # señala al loop principal que pare de capturar
    print("\n[CALIBRADOR] Señal recibida — analizando datos...")

hilo_enter = threading.Thread(target=esperar_enter, daemon=True)
hilo_enter.start()


# ─────────────────────────────────────────────────────────────────────────────
# SERVIDOR TCP
# ─────────────────────────────────────────────────────────────────────────────
servidor = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
servidor.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
servidor.bind((HOST, PORT))
servidor.listen(1)
print(f"[CALIBRADOR] Esperando conexión del robot en :{PORT}...")

conn, addr = servidor.accept()
conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
print(f"[CALIBRADOR] Robot conectado desde {addr}")
print("[CALIBRADOR] Recibiendo frames y analizando pista...\n")


# ─────────────────────────────────────────────────────────────────────────────
# BUFFERS DE MUESTRAS — Acumulamos estadísticas de todos los frames
# ─────────────────────────────────────────────────────────────────────────────
# En lugar de guardar cada frame (demasiado costoso en memoria),
# guardamos solo las ESTADÍSTICAS que necesitamos para calcular los rangos HSV.
#
# Estos buffers son equivalentes a los "datos de entrenamiento" de un modelo:
# cada entrada al buffer es una observación del mundo real.
muestras_hsv   = []   # valores HSV de cada píxel amarillo detectado
muestras_hw    = []   # semi-anchos de pista observados (en píxeles)
muestras_ratio = []   # aspect-ratio de blobs amarillos (ancho/alto)
muestras_pix   = []   # cantidad de píxeles amarillos por detección
muestras_cy    = []   # posición Y normalizada del centroide del blob

frames_capturados = 0
frames_con_pista  = 0

cv2.namedWindow("Calibración — vista en vivo", cv2.WINDOW_NORMAL)


# ─────────────────────────────────────────────────────────────────────────────
# LOOP DE CAPTURA
# ─────────────────────────────────────────────────────────────────────────────
# Capturamos frames del robot y analizamos el color de la pista
# hasta que el usuario presione ENTER.
while not terminar.is_set():
    try:
        # Recibir header del frame
        header = recvall(conn, HEADER_SIZE)
        if header is None:
            break

        (payload_size, t_envio, dist,
         alto, ancho, canales) = struct.unpack(HEADER_FORMAT, header)

        # Recibir la imagen
        frame_data = recvall(conn, payload_size)
        if frame_data is None:
            break

        frame = np.frombuffer(frame_data, dtype=np.uint8)
        try:
            frame = frame.reshape((alto, ancho, canales))
        except ValueError:
            continue
        if canales != 3:
            frame = frame[:, :, :3]

        # Enviar DETENER para que el carro no se mueva solo (modo manual)
        conn.sendall(b"DETENER|CUELLO:0")

        frames_capturados += 1

        # ── ANÁLISIS DEL FRAME ────────────────────────────────────────────────
        # Recortamos el ROI (parte inferior del frame donde está la pista)
        y0   = int(alto * ROI_INICIO)
        roi  = frame[y0:alto, :]
        h_r, w_r = roi.shape[:2]
        mitad = w_r // 2

        # ── PASO 1: CLAHE — normalización de iluminación ─────────────────────
        # CLAHE (Contrast Limited Adaptive Histogram Equalization) iguala
        # el contraste localmente en bloques de 8×8 píxeles.
        # Esto hace que el mismo amarillo aparezca consistente en distintas
        # condiciones de luz (sombras, reflejo, diferente hora del día).
        #
        # Trabajamos en espacio LAB porque el canal L es puramente luminosidad,
        # independiente del color. Al ecualizar solo L no cambiamos el color real.
        lab      = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l, a, b_ch = cv2.split(lab)
        clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq     = clahe.apply(l)
        bgr_eq   = cv2.cvtColor(cv2.merge([l_eq, a, b_ch]), cv2.COLOR_LAB2BGR)

        # ── PASO 2: Convertir a HSV y aplicar máscara de color ───────────────
        hsv_roi = cv2.cvtColor(bgr_eq, cv2.COLOR_BGR2HSV)
        mask    = cv2.inRange(hsv_roi, AMARILLO_BUSQUEDA_BAJO, AMARILLO_BUSQUEDA_ALTO)

        # ── PASO 3: Morfología — limpiar ruido ────────────────────────────────
        # OPENING (erosión+dilatación): elimina pequeños puntos de ruido
        # CLOSING (dilatación+erosión): rellena huecos dentro de las líneas
        k3   = np.ones((3, 3),  np.uint8)
        k15  = np.ones((15, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k15)

        # Contar píxeles amarillos en cada mitad del frame
        pix_izq = cv2.countNonZero(mask[:, :mitad])
        pix_der = cv2.countNonZero(mask[:, mitad:])

        MIN_PIX = 60   # mínimo de píxeles para considerar que hay un borde válido
        hay_izq = pix_izq > MIN_PIX
        hay_der = pix_der > MIN_PIX

        if hay_izq or hay_der:
            frames_con_pista += 1

            # ── RECOLECCIÓN DE MUESTRAS HSV ────────────────────────────────────
            # Tomamos hasta 50 píxeles aleatorios del amarillo detectado.
            # La aleatoriedad evita sesgo por píxeles de la misma zona repetida.
            # Al final tendremos miles de muestras HSV del amarillo REAL de la pista.
            pixels_amarillos = hsv_roi[mask > 0]
            if len(pixels_amarillos) > 0:
                idx = np.random.choice(
                    len(pixels_amarillos),
                    min(50, len(pixels_amarillos)),
                    replace=False
                )
                muestras_hsv.extend(pixels_amarillos[idx].tolist())

            # ── CÁLCULO DE CENTROIDES Y SEMI-ANCHO ─────────────────────────────
            # Los MOMENTOS de imagen permiten calcular el centroide de cada borde.
            # m00 = área, m10 = suma ponderada por X → centroide_x = m10/m00
            cx_izq = cx_der = None
            if hay_izq:
                m = cv2.moments(mask[:, :mitad])
                if m["m00"] > 0:
                    cx_izq = int(m["m10"] / m["m00"])
                muestras_pix.append(pix_izq)

            if hay_der:
                m = cv2.moments(mask[:, mitad:])
                if m["m00"] > 0:
                    cx_der = int(m["m10"] / m["m00"]) + mitad
                muestras_pix.append(pix_der)

            if cx_izq is not None and cx_der is not None:
                # Semi-ancho = distancia entre los dos bordes dividida entre 2
                hw = (cx_der - cx_izq) // 2
                if 20 < hw < w_r * 0.8:
                    muestras_hw.append(hw)

            # ── ASPECT-RATIO DE BLOBS ─────────────────────────────────────────
            # Las líneas de la pista son más anchas que altas → ratio > 1
            # Guardamos esto para filtrar falsos positivos en el futuro.
            contornos, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contornos:
                area = cv2.contourArea(cnt)
                if area < 200:
                    continue   # ignorar blobs muy pequeños
                x, y, ww, hh = cv2.boundingRect(cnt)
                if hh > 0:
                    muestras_ratio.append(ww / hh)   # relación ancho/alto del blob
                # Posición Y normalizada (0=arriba del ROI, 1=abajo)
                cy_cnt = y + hh / 2
                muestras_cy.append(cy_cnt / h_r)

        # ── VISUALIZACIÓN EN TIEMPO REAL ──────────────────────────────────────
        viz = frame.copy()
        cv2.line(viz, (0, y0), (ancho, y0), (100, 100, 255), 1)

        # Superponer la máscara sobre el frame para ver qué detecta
        mask_completa = np.zeros((alto, ancho), dtype=np.uint8)
        mask_completa[y0:alto, :] = mask
        overlay = cv2.cvtColor(mask_completa, cv2.COLOR_GRAY2BGR)
        overlay[mask_completa > 0] = (0, 200, 255)   # píxeles detectados en naranja
        viz = cv2.addWeighted(viz, 0.7, overlay, 0.3, 0)

        estado_txt = (f"Frames: {frames_capturados}  "
                      f"Con pista: {frames_con_pista}  "
                      f"Muestras HSV: {len(muestras_hsv)}")
        cv2.rectangle(viz, (0, 0), (ancho, 50), (0, 0, 0), -1)
        cv2.putText(viz, estado_txt, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(viz, "Presiona ENTER en consola cuando termines",
                    (10, alto - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)

        if ancho > 1100:
            esc = 1100 / ancho
            viz = cv2.resize(viz, (1100, int(alto * esc)))

        cv2.imshow("Calibración — vista en vivo", viz)
        cv2.waitKey(1)

    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        break

conn.close()
servidor.close()
cv2.destroyAllWindows()

# ─────────────────────────────────────────────────────────────────────────────
# ANÁLISIS ESTADÍSTICO — Calcular los parámetros óptimos
# ─────────────────────────────────────────────────────────────────────────────
#
# Aquí está el corazón de la calibración:
# Con todas las muestras HSV recolectadas, calculamos los rangos óptimos
# usando PERCENTILES en lugar de mínimo/máximo absolutos.
#
# ¿POR QUÉ PERCENTILES Y NO MIN/MAX?
#   Min/Max son extremamente sensibles a outliers (píxeles de ruido, reflexos).
#   Los percentiles ignoran el X% de valores extremos en cada lado.
#
#   Ejemplo: si el 95% de los píxeles amarillos tienen H entre 15 y 38,
#   usar min/max podría dar H: 5–48 (por culpa de 2-3 píxeles raros).
#   El percentil 5%–95% nos da H: 15–38, mucho más preciso y robusto.
#
# Esto es análogo a cómo en redes neuronales se usan técnicas como
# la normalización por lotes (batch normalization) para ignorar outliers
# y hacer el aprendizaje más estable.

print(f"\n[CALIBRADOR] ─────────────────────────────")
print(f"[CALIBRADOR] Frames analizados : {frames_capturados}")
print(f"[CALIBRADOR] Frames con pista  : {frames_con_pista}")
print(f"[CALIBRADOR] Muestras HSV      : {len(muestras_hsv)}")

if len(muestras_hsv) < 100:
    print("\n[ERROR] Muy pocas muestras.")
    print("        Asegurate de que el carro recorrió la pista completa.")
    print("        Revisá que el amarillo sea visible en la vista en vivo.")
    sys.exit(1)

arr = np.array(muestras_hsv, dtype=np.float32)   # shape: (N, 3) → N muestras [H, S, V]


def rango_percentil(columna, p_bajo=5, p_alto=95, margen=5):
    """
    Calcula el rango [bajo, alto] de una columna usando percentiles.

    p_bajo/p_alto: percentiles a usar (5% y 95% ignoran el 10% extremo)
    margen: píxeles extra de holgura para no ser demasiado estrictos

    Ejemplo para el canal H (matiz) de 1000 muestras:
      - Si el 5% de muestras tiene H < 16 y el 95% tiene H < 37
      - El rango sería: [16-margen, 37+margen] = [11, 42]
    """
    bajo = max(0,   int(np.percentile(columna, p_bajo))  - margen)
    alto = min(255, int(np.percentile(columna, p_alto))  + margen)
    return bajo, alto


# Calcular rangos HSV óptimos para cada canal
# arr[:, 0] = columna de H (matiz)
# arr[:, 1] = columna de S (saturación)
# arr[:, 2] = columna de V (brillo)
h_bajo, h_alto = rango_percentil(arr[:, 0], p_bajo=3,  p_alto=97, margen=4)   # matiz: margen estrecho
s_bajo, s_alto = rango_percentil(arr[:, 1], p_bajo=5,  p_alto=95, margen=8)   # saturación
v_bajo, v_alto = rango_percentil(arr[:, 2], p_bajo=5,  p_alto=95, margen=10)  # brillo: más holgura

# ── SEMI-ANCHO DE LA PISTA ────────────────────────────────────────────────────
# hw_mediana = valor central de todos los semi-anchos observados.
# hw_std = desviación estándar (qué tanto varía el ancho de la pista).
# Usamos la mediana (no el promedio) porque es más robusta ante frames
# donde el carro estaba en ángulo y el ancho aparecía distorsionado.
hw_arr  = np.array(muestras_hw) if muestras_hw else np.array([100])
hw_med  = int(np.median(hw_arr))    # semi-ancho más representativo
hw_std  = int(np.std(hw_arr)) + 5   # variabilidad observada (+ margen de seguridad)

# ── ASPECT-RATIO DE BLOBS ────────────────────────────────────────────────────
# Las líneas de pista son horizontales → ratio ancho/alto típicamente > 2
ratio_arr = np.array(muestras_ratio) if muestras_ratio else np.array([3.0])
ratio_min = max(0.5,  float(np.percentile(ratio_arr, 5))  - 0.5)
ratio_max = min(30.0, float(np.percentile(ratio_arr, 95)) + 1.0)

# ── POSICIÓN VERTICAL EN EL ROI ───────────────────────────────────────────────
# La pista debe aparecer en la parte baja del ROI (valor Y alto).
# Esto permite filtrar detecciones falsas en el techo o paredes.
cy_arr = np.array(muestras_cy) if muestras_cy else np.array([0.5])
cy_min = max(0.0, float(np.percentile(cy_arr, 3))  - 0.1)
cy_max = min(1.0, float(np.percentile(cy_arr, 97)) + 0.1)

# ── MÍNIMO DE PÍXELES POR BLOB ───────────────────────────────────────────────
# Bajo este umbral descartamos detecciones como ruido.
pix_arr = np.array(muestras_pix) if muestras_pix else np.array([200])
pix_min = max(50, int(np.percentile(pix_arr, 10)) - 30)


# ─────────────────────────────────────────────────────────────────────────────
# GUARDAR PERFIL — Los "parámetros calibrados" de nuestro detector de color
# ─────────────────────────────────────────────────────────────────────────────
# Este JSON es el equivalente a los "pesos" de una red neuronal pero
# para nuestro detector de color basado en reglas HSV.
# Al cargarlo en cerebro_rtx.py no hace falta re-calibrar en cada ejecución.
perfil = {
    "version"      : "V11",
    "fecha"        : time.strftime("%Y-%m-%d %H:%M:%S"),
    "frames_total" : frames_capturados,
    "frames_pista" : frames_con_pista,
    "muestras_hsv" : len(muestras_hsv),

    # ── Rangos HSV aprendidos estadísticamente ─────────────────────────────
    # Estos son los "pesos" principales: definen exactamente qué tono de
    # amarillo tiene la pista en este ambiente bajo esta iluminación.
    "hsv_bajo"     : [h_bajo, s_bajo, v_bajo],
    "hsv_alto"     : [h_alto, s_alto, v_alto],

    # ── Geometría de la pista ─────────────────────────────────────────────
    "hw_mediana"   : hw_med,
    "hw_std"       : hw_std,
    "hw_min"       : max(10, hw_med - hw_std * 3),   # rango válido de anchos
    "hw_max"       : hw_med + hw_std * 3,

    # ── Forma de los blobs amarillos ──────────────────────────────────────
    "ratio_min"    : round(ratio_min, 2),
    "ratio_max"    : round(ratio_max, 2),

    # ── Posición vertical esperada en el ROI ──────────────────────────────
    "cy_min"       : round(cy_min, 3),
    "cy_max"       : round(cy_max, 3),

    # ── Umbral mínimo de píxeles ──────────────────────────────────────────
    "pix_min"      : pix_min,
}

with open(ARCHIVO_PERFIL, "w") as f:
    json.dump(perfil, f, indent=2)

# ─────────────────────────────────────────────────────────────────────────────
# RESUMEN DE LA CALIBRACIÓN
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  PARÁMETROS APRENDIDOS (perfil de la pista)")
print("=" * 60)
print(f"  HSV bajo  : H={h_bajo}  S={s_bajo}  V={v_bajo}")
print(f"  HSV alto  : H={h_alto}  S={s_alto}  V={v_alto}")
print(f"")
print(f"  Interpretación del rango HSV:")
print(f"    H {h_bajo}–{h_alto}  → tono de amarillo de la pista en este ambiente")
print(f"    S {s_bajo}–{s_alto}  → saturación (qué tan 'amarillo puro' debe verse)")
print(f"    V {v_bajo}–{v_alto}  → brillo aceptable (de sombra a luz directa)")
print(f"")
print(f"  Semi-ancho pista : {hw_med} px  ±{hw_std} px")
print(f"  Ratio blob       : {ratio_min:.1f} – {ratio_max:.1f}  (ancho/alto)")
print(f"  Pos. Y en ROI    : {cy_min:.2f} – {cy_max:.2f}  (0=arriba, 1=abajo)")
print(f"  Mínimo píxeles   : {pix_min}")
print(f"")
print(f"  Archivo guardado : {ARCHIVO_PERFIL}")
print("=" * 60)
print("\n[OK] Calibración completa. Ahora podés correr: python cerebro_rtx.py")
