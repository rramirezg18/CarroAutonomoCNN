"""
═══════════════════════════════════════════════════════════════════════════════
  ENTRENADOR DE SEÑALES — Red Neuronal Convolucional para Robot Autónomo
═══════════════════════════════════════════════════════════════════════════════

¿QUÉ HACE ESTE SCRIPT?
  1. Genera un dataset sintético de imágenes con señales sobre fondos variados
  2. Entrena una red neuronal convolucional para detectar esas señales
  3. Guarda el modelo entrenado como senales_model.pt

SEÑALES QUE APRENDE A DETECTAR:
  Clase 0: FLECHA_IZQ  → girar a la izquierda
  Clase 1: FLECHA_DER  → girar a la derecha
  Clase 2: STOP        → detenerse 3 segundos
  Clase 3: CEDA        → detenerse brevemente

USO:
  python entrenar_senales.py
  (requiere imágenes en la carpeta senales/)

SALIDA:
  senales_model.pt  — listo para usar en cerebro_rtx.py

───────────────────────────────────────────────────────────────────────────────
¿CÓMO FUNCIONA UNA RED NEURONAL CONVOLUCIONAL? (para la explicación del video)
───────────────────────────────────────────────────────────────────────────────

La red neuronal que entrenamos es una CNN (Convolutional Neural Network).
Procesa imágenes en capas sucesivas para aprender a detectar objetos.

┌─────────────────────────────────────────────────────────────────────────────┐
│  IMAGEN 640×640                                                             │
│       │                                                                     │
│       ▼                                                                     │
│  [Capa Conv 1] → detecta bordes, gradientes simples                        │
│       │          filtro: pixel_salida = Σ(peso_i × pixel_i) + sesgo        │
│       ▼                                                                     │
│  [Función de Activación ReLU] → f(x) = max(0, x)  ← activa neuronas       │
│       │                                                                     │
│       ▼                                                                     │
│  [Capa Conv 2] → detecta formas, esquinas, texturas                        │
│       │                                                                     │
│       ▼  ···  (muchas capas más) ···                                        │
│       │                                                                     │
│       ▼                                                                     │
│  [Capa de Detección] → para cada zona de la imagen predice:                │
│       • ¿Hay un objeto aquí?  (confianza via SIGMOID)                      │
│       • ¿Qué clase es?        (probabilidades via SOFTMAX)                 │
│       • ¿Dónde exactamente?   (bounding box x, y, w, h)                   │
└─────────────────────────────────────────────────────────────────────────────┘

FUNCIÓN DE ACTIVACIÓN SIGMOID:
  Usada para la confianza de detección (¿hay un objeto aquí?):

    σ(x) = 1 / (1 + e^(-x))

  Propiedades clave:
    • Convierte CUALQUIER número real a un valor entre 0 y 1
    • Interpretamos el resultado como PROBABILIDAD
    • σ(0) = 0.50  → "no sé si hay un objeto"
    • σ(5) = 0.99  → "estoy 99% seguro de que hay un objeto"
    • σ(-5) = 0.01 → "99% seguro de que NO hay objeto"

  Ejemplo: si la red produce logit = 2.8 para una celda:
    confianza = σ(2.8) = 1/(1+e^-2.8) = 0.94 → 94% de confianza

PROCESO DE ENTRENAMIENTO — BACKPROPAGATION:
  El entrenamiento es un ciclo de N épocas. En cada época, la red ve
  todas las imágenes y ajusta sus pesos para reducir el error.

  ┌─────────────────────────────────────────────────────────────────────────┐
  │  Por cada batch de imágenes:                                            │
  │                                                                         │
  │  1. FORWARD PASS (propagación hacia adelante):                          │
  │     Imagen → capas de la red → predicción (bbox + clase + confianza)   │
  │                                                                         │
  │  2. CÁLCULO DEL ERROR (Loss):                                           │
  │     Error = Pérdida_bbox + Pérdida_clase + Pérdida_confianza            │
  │     Compara la predicción con el "ground truth" (anotación correcta)   │
  │                                                                         │
  │  3. BACKPROPAGATION (retropropagación del gradiente):                   │
  │     Usando la REGLA DE LA CADENA (cálculo diferencial):                 │
  │     ∂Error/∂peso = ∂Error/∂salida × ∂salida/∂peso                      │
  │     Calcula cuánto contribuyó cada peso al error total.                 │
  │                                                                         │
  │  4. DESCENSO DEL GRADIENTE (actualización de pesos):                   │
  │     peso_nuevo = peso_viejo - tasa_aprendizaje × ∂Error/∂peso          │
  │     Los pesos se mueven en la dirección que REDUCE el error.            │
  │                                                                         │
  │  Después de 70 épocas (~56,000 imágenes), la red aprende a reconocer   │
  │  las señales en condiciones muy variadas (luz, ángulo, tamaño, fondo). │
  └─────────────────────────────────────────────────────────────────────────┘

¿POR QUÉ GENERAMOS DATOS SINTÉTICOS?
  Entrenar una red neuronal requiere MILES de imágenes etiquetadas.
  Fotografiar señales reales en todas las condiciones posibles llevaría semanas.
  En cambio, generamos imágenes sintéticas automáticamente:
    • 4 imágenes originales de señales (una por clase)
    • × 400 variaciones por clase = 1600 imágenes de entrenamiento
    • + 80 de validación por clase = 320 imágenes de validación
    = 1920 imágenes en total, generadas en segundos

  Las variaciones incluyen: fondos distintos, rotación, brillo,
  perspectiva, desenfoque → la red aprende a ser robusta ante ellas.
═══════════════════════════════════════════════════════════════════════════════
"""

import cv2
import numpy as np
import os
import shutil
import random
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────
SENALES_DIR   = "senales"           # carpeta con las 4 imágenes originales
DATASET_DIR   = "dataset_senales"   # carpeta donde se genera el dataset sintético
MODELO_SALIDA = "senales_model.pt"  # archivo del modelo entrenado (pesos de la red)
BASE_MODEL    = "yolov8n.pt"        # arquitectura base pre-entrenada (nano = rápida)

# Las 4 clases que aprende a detectar la red
# El índice de la lista es el ID de clase: FLECHA_IZQ=0, FLECHA_DER=1, STOP=2, CEDA=3
CLASES = ["FLECHA_IZQ", "FLECHA_DER", "STOP", "CEDA"]

# Nombre de archivo por cada clase (deben existir en la carpeta SENALES_DIR)
ARCHIVOS = {
    "FLECHA_IZQ": "flecha_izq.png",
    "FLECHA_DER": "flecha_der.png",
    "STOP":       "stop.png",
    "CEDA":       "ceda.png",
}

# Parámetros de entrenamiento
IMG_SIZE = 640    # tamaño de entrada de la red (640×640 píxeles)
N_TRAIN  = 400    # imágenes sintéticas por clase para entrenamiento
N_VAL    = 80     # imágenes sintéticas por clase para validación
EPOCHS   = 70     # épocas de entrenamiento (cuántas veces la red ve todo el dataset)
BATCH    = 16     # imágenes procesadas juntas en cada paso de backpropagation


# ─────────────────────────────────────────────────────────────────────────────
# PASO 1: Carga de las imágenes originales de señales
# ─────────────────────────────────────────────────────────────────────────────

def cargar_senal(ruta: str) -> np.ndarray:
    """
    Carga una imagen PNG con transparencia (canal alpha) y la convierte a BGR.

    Las señales suelen tener fondo transparente (PNG con alpha).
    Aquí componemos la señal sobre un fondo blanco para obtener una imagen BGR.

    Fórmula de composición alpha:
      pixel_final = pixel_señal × alpha + 255 × (1 - alpha)

    Donde alpha va de 0.0 (totalmente transparente) a 1.0 (totalmente opaco).
    """
    img = cv2.imread(ruta, cv2.IMREAD_UNCHANGED)   # leer con canal alpha si existe
    if img is None:
        raise FileNotFoundError(f"No se encontró la imagen: {ruta}")

    if img.ndim == 3 and img.shape[2] == 4:
        # Imagen BGRA (4 canales): componer sobre fondo blanco
        alpha = img[:, :, 3].astype(np.float32) / 255.0   # normalizar alpha a [0,1]
        bgr   = img[:, :, :3].astype(np.float32)           # canales de color
        # Composición: mezcla la señal con el blanco (255) según transparencia
        compuesto = bgr * alpha[:, :, None] + 255.0 * (1.0 - alpha[:, :, None])
        return compuesto.astype(np.uint8)

    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)   # escala de grises → BGR

    return img[:, :, :3]   # ya es BGR de 3 canales


# ─────────────────────────────────────────────────────────────────────────────
# PASO 2: Generación de fondos variados (simulan el entorno real del robot)
# ─────────────────────────────────────────────────────────────────────────────

def generar_fondo(sz: int) -> np.ndarray:
    """
    Genera un fondo aleatorio de sz×sz píxeles.

    La variedad de fondos es CRÍTICA para el entrenamiento:
    Si solo entrenamos con fondos blancos, la red solo funcionará
    cuando las señales estén sobre fondos blancos (overfitting).
    Con fondos variados, la red aprende a detectar la FORMA de la señal
    independientemente del fondo → mejor generalización.

    Tipos de fondo: sólido, gradiente, piso gris, madera, ruido suavizado.
    También agrega líneas amarillas ocasionalmente (simula borde de pista).
    """
    tipo = random.choice(["solido", "gradiente", "piso_gris", "madera", "ruido"])

    if tipo == "solido":
        # Fondo de un solo color gris aleatorio
        v     = random.randint(40, 215)
        fondo = np.full((sz, sz, 3), v, dtype=np.uint8)

    elif tipo == "gradiente":
        # Gradiente de claro a oscuro en un canal de color aleatorio
        c1    = random.randint(30, 180)
        c2    = random.randint(80, 230)
        linea = np.linspace(c1, c2, sz).astype(np.uint8)
        canal = random.randint(0, 2)
        fondo = np.zeros((sz, sz, 3), dtype=np.uint8)
        if random.random() > 0.5:
            fondo[:, :, canal] = np.tile(linea, (sz, 1))         # gradiente horizontal
        else:
            fondo[:, :, canal] = np.tile(linea[:, None], (1, sz)) # gradiente vertical
        base = random.randint(60, 160)
        for c in range(3):
            if c != canal:
                fondo[:, :, c] = base

    elif tipo == "piso_gris":
        # Superficie tipo piso de concreto con variaciones de textura
        base  = random.randint(100, 190)
        fondo = np.full((sz, sz, 3), base, dtype=np.uint8)
        ruido = np.random.randint(-25, 25, (sz, sz, 3))
        fondo = np.clip(fondo.astype(int) + ruido, 0, 255).astype(np.uint8)
        # Agregar líneas de cemento aleatorias
        for _ in range(random.randint(1, 5)):
            x  = random.randint(0, sz - 1)
            dy = random.randint(-60, 60)
            cv2.line(fondo, (x, 0), (x + dy, sz),
                     (base + random.randint(-30, 30),) * 3,
                     random.randint(1, 4))

    elif tipo == "madera":
        # Superficie de madera con vetas
        r     = random.randint(120, 180)
        g     = random.randint(70,  110)
        b     = random.randint(30,  70)
        fondo = np.full((sz, sz, 3), [b, g, r], dtype=np.uint8)
        ruido = np.random.randint(-12, 12, (sz, sz, 3))
        fondo = np.clip(fondo.astype(int) + ruido, 0, 255).astype(np.uint8)
        for _ in range(random.randint(4, 14)):
            y = random.randint(0, sz - 1)
            cv2.line(fondo, (0, y), (sz, y + random.randint(-20, 20)),
                     (b - 15, g - 15, r + 25), 1)

    else:   # ruido gaussiano suavizado
        # Ruido aleatorio suavizado → simula paredes o fondos texturados
        base  = random.randint(80, 160)
        fondo = np.random.randint(max(0, base - 35), min(255, base + 35),
                                  (sz, sz, 3), dtype=np.uint8)
        fondo = cv2.GaussianBlur(fondo, (21, 21), 0)

    # 30% de probabilidad de agregar una línea amarilla (simula borde de pista)
    # Esto entrena a la red a NO confundir la línea amarilla con una señal.
    if random.random() < 0.30:
        y_l    = random.randint(sz // 2, sz - 20)
        grosor = random.randint(3, 10)
        col_am = (0, random.randint(140, 225), random.randint(150, 235))   # BGR amarillo
        cv2.line(fondo, (0, y_l), (sz, y_l + random.randint(-50, 50)), col_am, grosor)

    return fondo


# ─────────────────────────────────────────────────────────────────────────────
# PASO 3: Pegar señal sobre fondo con aumentos (data augmentation)
# ─────────────────────────────────────────────────────────────────────────────

def pegar_senal(fondo: np.ndarray, senal: np.ndarray, esc_min=0.07, esc_max=0.40):
    """
    Pega la señal sobre el fondo aplicando transformaciones aleatorias.

    DATA AUGMENTATION — ¿por qué es importante?
      Una red neuronal aprende exactamente lo que le mostramos.
      Si siempre le mostramos la señal del mismo tamaño y ángulo,
      fallará cuando en la realidad aparezca más pequeña, rotada o borrosa.
      Con augmentation generamos miles de variaciones de una sola imagen.

    Transformaciones aplicadas:
      1. Escala aleatoria       → señal a distancia variable del robot
      2. Rotación leve (±25°)  → señal ligeramente inclinada
      3. Perspectiva (45%)     → señal vista en ángulo
      4. Brillo aleatorio      → condiciones de luz variables
      5. Desenfoque (35%)      → señal a distancia o en movimiento
      6. Posición aleatoria    → señal en cualquier parte del frame

    Retorna:
        imagen_resultado (np.ndarray): imagen con la señal pegada
        (cx, cy, bw, bh): bounding box en formato YOLO (valores normalizados 0–1)
                          cx, cy = centro de la señal relativo al tamaño del fondo
                          bw, bh = ancho y alto relativos al tamaño del fondo
    """
    h_f, w_f = fondo.shape[:2]

    # ── 1. Escala aleatoria ────────────────────────────────────────────────────
    # esc_min=0.07 → señal muy pequeña (lejos del robot)
    # esc_max=0.40 → señal grande (cerca del robot)
    esc  = random.uniform(esc_min, esc_max)
    sz_s = max(40, int(min(h_f, w_f) * esc))
    s    = cv2.resize(senal, (sz_s, sz_s))

    # ── 2. Rotación leve ──────────────────────────────────────────────────────
    # getRotationMatrix2D crea una matriz de transformación 2D para rotar
    # la imagen alrededor de su centro en `ang` grados.
    ang = random.uniform(-25, 25)
    M   = cv2.getRotationMatrix2D((sz_s // 2, sz_s // 2), ang, 1.0)
    s   = cv2.warpAffine(s, M, (sz_s, sz_s),
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(235, 235, 235))

    # ── 3. Transformación de perspectiva ──────────────────────────────────────
    # Simula ver la señal desde un ángulo lateral o hacia arriba.
    # getPerspectiveTransform calcula la matriz de perspectiva entre los
    # 4 puntos originales y los 4 puntos destino (ligeramente desplazados).
    if random.random() < 0.45:
        pts_s = np.float32([[0, 0], [sz_s, 0], [sz_s, sz_s], [0, sz_s]])
        j     = sz_s * 0.09   # desplazamiento máximo = 9% del tamaño
        pts_d = pts_s + np.random.uniform(-j, j, pts_s.shape).astype(np.float32)
        Mp    = cv2.getPerspectiveTransform(pts_s, pts_d)
        s     = cv2.warpPerspective(s, Mp, (sz_s, sz_s),
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(235, 235, 235))

    # ── 4. Variación de brillo ────────────────────────────────────────────────
    # Multiplicar todos los píxeles por un factor aleatorio simula
    # distintas condiciones de iluminación (0.45=muy oscuro, 1.45=muy brillante)
    bright = random.uniform(0.45, 1.45)
    s = np.clip(s.astype(float) * bright, 0, 255).astype(np.uint8)

    # ── 5. Desenfoque gaussiano (opcional) ───────────────────────────────────
    # Simula señal a distancia, movimiento del robot, o cámara desenfocada.
    if random.random() < 0.35:
        ks = random.choice([3, 5])   # kernel de 3×3 o 5×5 píxeles
        s  = cv2.GaussianBlur(s, (ks, ks), 0)

    # ── 6. Posición aleatoria en el fondo ────────────────────────────────────
    x = random.randint(0, max(0, w_f - sz_s))
    y = random.randint(0, max(0, h_f - sz_s))

    resultado = fondo.copy()
    resultado[y:y + sz_s, x:x + sz_s] = s

    # ── 7. Ruido global leve (opcional) ──────────────────────────────────────
    if random.random() < 0.25:
        n        = np.random.randint(-12, 12, resultado.shape)
        resultado = np.clip(resultado.astype(int) + n, 0, 255).astype(np.uint8)

    # ── Calcular bounding box en formato YOLO (normalizado 0–1) ──────────────
    # YOLO espera: clase  cx  cy  bw  bh
    # Donde todos los valores están NORMALIZADOS al tamaño de la imagen:
    #   cx = centro_x / ancho_imagen    cy = centro_y / alto_imagen
    #   bw = ancho_señal / ancho_imagen  bh = alto_señal / alto_imagen
    cx = (x + sz_s / 2) / w_f
    cy = (y + sz_s / 2) / h_f
    bw = sz_s / w_f
    bh = sz_s / h_f

    return resultado, (cx, cy, bw, bh)


# ─────────────────────────────────────────────────────────────────────────────
# PASO 4: Generar el dataset completo
# ─────────────────────────────────────────────────────────────────────────────

def generar_dataset() -> str:
    """
    Genera todas las imágenes sintéticas y sus anotaciones en formato YOLO.

    Estructura del dataset generado:
      dataset_senales/
        images/
          train/  → imágenes de entrenamiento (N_TRAIN × clases)
          val/    → imágenes de validación    (N_VAL × clases)
        labels/
          train/  → anotaciones .txt de entrenamiento
          val/    → anotaciones .txt de validación
        data.yaml → configuración del dataset (clases, rutas)

    Cada archivo .txt de anotación contiene UNA línea por objeto:
      clase_id  cx  cy  bw  bh
      (todos los valores numéricos normalizados entre 0 y 1)
    """
    print(f"\n[DATASET] Generando dataset sintético en '{DATASET_DIR}/'...")

    # Cargar las imágenes originales de señales
    senales = {}
    for nombre_clase, nombre_archivo in ARCHIVOS.items():
        ruta = os.path.join(SENALES_DIR, nombre_archivo)
        if os.path.exists(ruta):
            senales[nombre_clase] = cargar_senal(ruta)
            h, w = senales[nombre_clase].shape[:2]
            print(f"  [OK] {nombre_clase}: {w}×{h} px → {ruta}")
        else:
            print(f"  [SKIP] {nombre_clase}: no se encontró {ruta}")

    if not senales:
        raise RuntimeError(
            "No hay imágenes en 'senales/' — "
            "verificá que existan flecha_izq.png, flecha_der.png, stop.png, ceda.png"
        )

    # Crear estructura de carpetas (borrar y recrear si ya existe)
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    for split in ("train", "val"):
        Path(f"{DATASET_DIR}/images/{split}").mkdir(parents=True)
        Path(f"{DATASET_DIR}/labels/{split}").mkdir(parents=True)

    # Generar imágenes sintéticas para cada split y cada clase
    total = 0
    for split, n_imgs in [("train", N_TRAIN), ("val", N_VAL)]:
        for nombre_clase, img_senal in senales.items():
            cls_id = CLASES.index(nombre_clase)   # ID numérico de la clase

            for i in range(n_imgs):
                # Generar fondo aleatorio + pegar señal con augmentation
                fondo = generar_fondo(IMG_SIZE)
                img, bbox = pegar_senal(fondo, img_senal)

                # Nombre de archivo: "clase_split_numero" (ej: "0_train_0023")
                nombre_base = f"{cls_id}_{split}_{i:04d}"

                # Guardar imagen como JPEG con alta calidad
                cv2.imwrite(
                    f"{DATASET_DIR}/images/{split}/{nombre_base}.jpg", img,
                    [cv2.IMWRITE_JPEG_QUALITY, 93],
                )

                # Guardar anotación en formato YOLO:
                # Una línea por objeto: "clase_id  cx  cy  bw  bh"
                cx, cy, bw, bh = bbox
                with open(f"{DATASET_DIR}/labels/{split}/{nombre_base}.txt", "w") as f:
                    f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

                total += 1

        print(f"  '{split}': {len(senales) * n_imgs} imágenes generadas")

    # Crear archivo data.yaml — le dice a la red dónde están las imágenes y clases
    yaml_path = f"{DATASET_DIR}/data.yaml"
    with open(yaml_path, "w") as f:
        f.write(
            f"path: {os.path.abspath(DATASET_DIR)}\n"
            f"train: images/train\n"
            f"val:   images/val\n\n"
            f"nc: {len(CLASES)}\n"          # nc = number of classes (número de clases)
            f"names: {CLASES}\n"            # nombres de cada clase
        )

    print(f"  Total: {total} imágenes generadas")
    print(f"  Configuración guardada en: {yaml_path}")
    return yaml_path


# ─────────────────────────────────────────────────────────────────────────────
# PASO 5: Entrenamiento de la red neuronal
# ─────────────────────────────────────────────────────────────────────────────

def entrenar(yaml_path: str) -> bool:
    """
    Entrena la red neuronal convolucional usando el dataset generado.

    PROCESO DE ENTRENAMIENTO (lo que ocurre internamente en cada época):

    Por cada batch de BATCH=16 imágenes:

      ① FORWARD PASS (propagación hacia adelante):
         La imagen pasa por todas las capas de la red, de principio a fin.
         En cada capa: salida = activación(pesos × entrada + sesgo)
         Activaciones usadas:
           - ReLU en capas intermedias:  f(x) = max(0, x)
           - Sigmoid en la capa de confianza: σ(x) = 1/(1+e^-x)
         Al final la red produce: predicciones de bbox + clase + confianza.

      ② CÁLCULO DEL LOSS (función de pérdida):
         Loss total = α·Loss_localización + β·Loss_confianza + γ·Loss_clasificación
         Compara lo que predijo la red con las anotaciones reales del dataset.
         Loss = 0 → predicción perfecta.  Loss alto → necesita mejorar.

      ③ BACKPROPAGATION (retropropagación del gradiente):
         La REGLA DE LA CADENA calcula el gradiente de cada peso:
           ∂Loss/∂peso = ∂Loss/∂capa_final × ∂capa_final/∂capa_anterior × …
         Propagamos este gradiente hacia atrás, desde la última capa
         hasta la primera, capa por capa.
         Esto nos dice: "¿cuánto contribuyó este peso al error?"

      ④ DESCENSO DEL GRADIENTE (actualización de pesos):
         Para cada peso en la red (hay millones):
           peso_nuevo = peso_viejo - tasa_aprendizaje × ∂Loss/∂peso
         Si el gradiente es positivo → reducir el peso (iba en dirección incorrecta)
         Si el gradiente es negativo → aumentar el peso
         Después de muchos batches, los pesos convergen al mínimo del error.

    TRANSFER LEARNING:
      Empezamos desde BASE_MODEL (yolov8n.pt) que ya fue entrenado en millones
      de imágenes generales. Sus primeras capas ya saben detectar bordes,
      texturas y formas básicas. Solo re-entrenamos para nuestras 4 clases.
      Esto reduce el tiempo de entrenamiento de días a minutos.

    Argumentos:
        yaml_path: ruta al archivo data.yaml del dataset
    Retorna:
        True si el entrenamiento fue exitoso, False si hubo algún error
    """
    # Seleccionar dispositivo de cómputo
    try:
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"
        nombre_device = torch.cuda.get_device_name(0) if device == 0 else "CPU"
    except Exception:
        device, nombre_device = "cpu", "CPU"

    from ultralytics import YOLO

    print(f"\n[ENTRENAMIENTO] ──────────────────────────────────────────────────")
    print(f"  Arquitectura base : {BASE_MODEL}  (transfer learning)")
    print(f"  Dispositivo       : {nombre_device}")
    print(f"  Épocas            : {EPOCHS}")
    print(f"  Batch size        : {BATCH}  imágenes por paso de backpropagation")
    print(f"  Tamaño de imagen  : {IMG_SIZE}×{IMG_SIZE} px")
    print(f"  Clases a aprender : {CLASES}")
    print(f"[ENTRENAMIENTO] ──────────────────────────────────────────────────\n")

    # Cargar la arquitectura base con sus pesos pre-entrenados (transfer learning)
    red = YOLO(BASE_MODEL)

    # Iniciar el entrenamiento
    # augment=True: aplica augmentation adicional durante el entrenamiento
    # patience=20: para el entrenamiento si el loss no mejora en 20 épocas seguidas
    # workers=4: usa 4 hilos paralelos para cargar imágenes del disco
    red.train(
        data=yaml_path,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        name="senales_robot",
        project="runs_senales",
        patience=20,
        workers=4,
        device=device,
        verbose=False,
        augment=True,     # augmentation extra durante el entrenamiento
    )

    # El entrenamiento guarda automáticamente los mejores pesos (menor loss en validación)
    mejor_modelo = Path("runs_senales/senales_robot/weights/best.pt")
    if mejor_modelo.exists():
        shutil.copy(mejor_modelo, MODELO_SALIDA)
        print(f"\n[OK] Modelo guardado como '{MODELO_SALIDA}'")
        print(f"     Contiene los PESOS FINALES de la red neuronal.")
        print(f"     Cárgalo en cerebro_rtx.py para detectar señales en tiempo real.")
        return True

    print("[ERROR] No se encontró el archivo de pesos (weights/best.pt)")
    print("        Revisá los logs de entrenamiento en runs_senales/")
    return False


# ─────────────────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  ENTRENADOR DE SEÑALES — ROBOT AUTÓNOMO")
    print("=" * 60)
    print()
    print("  Flujo completo:")
    print("    1. Cargar imágenes originales de señales")
    print("    2. Generar dataset sintético con augmentation")
    print("    3. Entrenar red neuronal (forward + backpropagation)")
    print("    4. Guardar pesos del modelo entrenado")
    print()

    yaml_path = generar_dataset()
    exito     = entrenar(yaml_path)

    if exito:
        print("\n[LISTO] Entrenamiento completado con éxito.")
        print("        Ahora corré: python cerebro_rtx.py")
    else:
        print("\n[ERROR] El entrenamiento no se completó correctamente.")
        print("        Revisá los mensajes de error anteriores.")
