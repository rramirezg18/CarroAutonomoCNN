# Robot Autónomo de Pista — Cerebro RTX v2

Robot que sigue una pista de bordes amarillos, detecta señales de tráfico y evita obstáculos. El procesamiento corre en una PC o Jetson; el robot (Raspberry Pi) solo envía la cámara y recibe órdenes de movimiento.

---

## Archivos principales

| Archivo | Qué hace |
|---|---|
| `calibrar_pista.py` | Aprende el color amarillo de la pista real |
| `entrenar_senales.py` | Entrena la red neuronal para detectar señales |
| `cerebro_rtx.py` | Programa principal — conduce el robot en tiempo real |

---

## Orden de uso

### 1. Calibrar la pista
```bash
python calibrar_pista.py
```
Conectá el robot, recorrés la pista manualmente y presionás ENTER.
Genera `perfil_pista.json` con los parámetros HSV del amarillo de tu ambiente.

### 2. Entrenar el detector de señales
```bash
python entrenar_senales.py
```
Requiere la carpeta `senales/` con 4 imágenes:
- `flecha_izq.png`
- `flecha_der.png`
- `stop.png`
- `ceda.png`

Genera `senales_model.pt` (pesos de la red neuronal entrenada).

### 3. Correr el cerebro
```bash
python cerebro_rtx.py
```
Conectá el robot. El cerebro recibe frames por TCP, toma decisiones y envía órdenes.

---

## Conceptos clave

**Filtro HSV** — detecta el amarillo de la pista separando color (Hue) de brillo (Value), lo que lo hace robusto ante cambios de iluminación.

**Controlador PID** — calcula la corrección de dirección sumando tres términos:
- P (Proporcional): reacciona al error actual
- I (Integral): corrige desviaciones acumuladas
- D (Derivativo): frena correcciones bruscas

**Red neuronal convolucional** — aprende a detectar señales procesando la imagen en capas sucesivas. Usa la función Sigmoid `σ(x) = 1/(1+e⁻ˣ)` para producir una confianza entre 0 y 1 por cada detección.

**Backpropagation** — algoritmo que entrena la red calculando el gradiente del error respecto a cada peso y actualizándolos para reducir el error.

**Máquina de estados** — el piloto tiene 9 estados (SEGUIR, FLECHA, STOP, ESQUIVAR…) y reglas de transición según lo que detectan los sensores y las redes neuronales.

---

## Estructura de carpetas

```
carroV2/
├── cerebro_rtx.py        # programa principal
├── calibrar_pista.py     # calibrador de color de pista
├── entrenar_senales.py   # entrenador de red neuronal
├── senales/              # imágenes originales de señales (PNG)
├── perfil_pista.json     # generado por calibrar_pista.py
├── senales_model.pt      # generado por entrenar_senales.py
└── dataset_senales/      # generado durante el entrenamiento
```

---

## Requisitos

```bash
pip install ultralytics opencv-python numpy torch
```
