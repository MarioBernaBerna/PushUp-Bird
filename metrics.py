"""
Metricas de rehabilitacion y fragilidad.

SessionRecorder recoge, durante PLAYING, los angulos de cada frame y el
estado del PushUpGestureController. Con ellos calcula:

- Una fila por repeticion (reps.csv): rango de movimiento, tempo de
  bajada/subida, velocidad de extension, alineacion del cuerpo...
- Una fila por sesion (sessions.csv): el resumen de la partida, que es
  lo que se representa como progresion en el tiempo.

Los CSV se abren en modo "append": cada partida añade filas al final.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure #crear gráfico
from matplotlib.backends.backend_agg import FigureCanvasAgg #pasar a matriz
import cv2

DATA_DIR = Path(__file__).parent / "data"


ACTIVE_STATES = ("UP", "DOWN")

#ángulo plancha
GOOD_ALIGNMENT = 165 #siempre que sea mayor o igual

# margen respecto al angulo maximo para decidir cuando empieza la bajada
# (evita contar como bajada el tiempo quieto arriba)
TOP_MARGIN = 5

# Frames de la media movil para suavizar el ruido de MediaPipe
SMOOTH_FRAMES = 3

# repeticiones minimas para calcular el indice de fatiga
MIN_REPS_FATIGUE = 6


def _smooth(values, window=SMOOTH_FRAMES):
    #Media movil centrada

    values = np.asarray(values, dtype=float)

    if window <= 1 or len(values) < window:
        return values

    pad = window // 2
    padded = np.pad(values, pad, mode="edge") #los extremos repiten valor del borde
    kernel = np.ones(window) / window

    return np.convolve(padded, kernel, mode="valid")


def _mean(values):
    return float(np.mean(values)) if len(values) else np.nan


def _cv(values):
    #Coeficiente de variacion: desviacion tipica / media

    values = np.asarray(values, dtype=float)

    if len(values) < 2 or np.mean(values) == 0:
        return np.nan

    return float(np.std(values) / np.mean(values))


def _fatigue_index(values):
    #Cambio relativo entre el primer y el ultimo tercio de las repeticiones.

    if len(values) < MIN_REPS_FATIGUE:
        return np.nan

    third = len(values) // 3
    first = np.mean(values[:third])
    last = np.mean(values[-third:])

    if first == 0:
        return np.nan

    return float((last - first) / first)


class SessionRecorder:

    def __init__(self, data_dir=DATA_DIR, user="default"):
        self.data_dir = Path(data_dir)
        self.user = user
        self._clear()

    def _clear(self):
        self.session_id = None
        self.side = None
        self.start_time = None
        self.last_time = None

        self.prev_state = "WAITING"
        # Muestras (t, ángulo codo, ángulo cuerpo) de la repeticion en curso
        self.buffer = []
        self.reps = []

        self.posture_losses = 0
        self.reps_before_first_loss = None
        self.plank_time = 0.0

    def start(self, side, t):

        self._clear()

        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.side = side
        self.start_time = t
        self.last_time = t

    def update(self, t, angles, state, rep_depth=None):
        """
        angles: angulos del frame ({} si no se detecta a nadie).
        state: estado del controlador tras actualizarlo.
        rep_depth: profundidad devuelta por el controlador; solo es
                   distinta de None en el frame en que se completa una
                   repeticion.
        """

        if self.start_time is None:
            return

        dt = t - self.last_time
        self.last_time = t

        # Tiempo en plancha (estado del frame anterior durante este dt)
        if self.prev_state in ACTIVE_STATES:
            self.plank_time += dt

        # Perdida de postura: estaba en plancha y el controlador la cancela
        if self.prev_state in ACTIVE_STATES and state == "WAITING":
            self.posture_losses += 1

            if self.reps_before_first_loss is None:
                self.reps_before_first_loss = len(self.reps)

            # La repeticion en curso se descarta
            self.buffer = []

        self.prev_state = state

        elbow = angles.get(f"{self.side}_elbow")
        body = angles.get(f"{self.side}_body_alignment")

        if elbow is not None and body is not None:
            self.buffer.append((t, elbow, body))

        if rep_depth is not None:
            self._close_rep(rep_depth)

    def _close_rep(self, depth):

        samples = self.buffer
        # El ultimo frame (arriba) es tambien el inicio de la siguiente
        self.buffer = samples[-1:]

        if len(samples) < 3:
            return

        times = np.array([s[0] for s in samples])
        elbow = _smooth([s[1] for s in samples])
        body = np.array([s[2] for s in samples])

        i_min = int(np.argmin(elbow))
        angle_min = float(elbow[i_min])

        # Inicio de la bajada: ultimo frame antes del minimo que aun
        # estaba cerca del angulo maximo (descarta la pausa arriba)
        top = float(np.max(elbow[:i_min + 1]))
        near_top = np.nonzero(elbow[:i_min + 1] >= top - TOP_MARGIN)[0]
        i_start = int(near_top[-1])

        angle_end = float(elbow[-1])

        # Alineacion solo durante el movimiento (sin la pausa arriba ni el
        # frame heredado de la repeticion anterior)
        body = body[i_start:]

        descent = float(times[i_min] - times[i_start])
        ascent = float(times[-1] - times[i_min])

        self.reps.append({
            "session_id": self.session_id,
            "repeticion": len(self.reps) + 1,
            "t_inicio_s": round(float(times[i_start] - self.start_time), 3),
            "angulo_max": round(top, 1),
            "angulo_min": round(angle_min, 1),
            "rom": round(top - angle_min, 1),
            "profundidad": round(float(depth), 3),
            "bajada_s": round(descent, 3),
            "subida_s": round(ascent, 3),
            "velocidad_subida": (
                round((angle_end - angle_min) / ascent, 1) if ascent > 0 else np.nan
            ),
            "alineacion_media": round(float(np.mean(body)), 1),
            "alineacion_min": round(float(np.min(body)), 1),
        })

    def summary(self, score, t):
        """Resumen de la sesion como diccionario (una fila del CSV)."""

        duration = t - self.start_time
        reps = pd.DataFrame(self.reps)

        def col(name):
            return reps[name].to_numpy() if len(reps) else np.array([])

        rep_durations = col("bajada_s") + col("subida_s")

        return {
            "session_id": self.session_id,
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "usuario": self.user,
            "lado": self.side,
            "duracion_s": round(duration, 2),
            "score": score,
            "repeticiones": len(reps),
            "reps_por_min": round(len(reps) / (duration / 60), 2) if duration > 0 else np.nan,
            "rom_medio": _mean(col("rom")),
            "profundidad_media": _mean(col("profundidad")),
            "alineacion_media": _mean(col("alineacion_media")),
            "pct_reps_correctas": (
                100 * float(np.mean(col("alineacion_min") >= GOOD_ALIGNMENT))
                if len(reps) else np.nan
            ),
            "tempo_bajada_medio": _mean(col("bajada_s")),
            "tempo_subida_medio": _mean(col("subida_s")),
            "velocidad_subida_media": _mean(col("velocidad_subida")),
            "indice_fatiga": _fatigue_index(col("velocidad_subida")),
            "cv_duracion": _cv(rep_durations),
            "cv_profundidad": _cv(col("profundidad")),
            "perdidas_postura": self.posture_losses,
            "reps_antes_primera_perdida": (
                self.reps_before_first_loss
                if self.reps_before_first_loss is not None else len(reps)
            ),
            "pct_tiempo_en_plancha": (
                round(100 * self.plank_time / duration, 1) if duration > 0 else np.nan
            ),
        }

    def save(self, score, t, prefix=""):
        """
        Anade la sesion a sessions.csv y sus repeticiones a reps.csv.
        prefix permite separar datos (p. ej. "debug_").
        Devuelve la fila de la sesion.
        """

        if self.start_time is None:
            return None

        self.data_dir.mkdir(parents=True, exist_ok=True)

        session = pd.DataFrame([self.summary(score, t)]).round(3)
        _append_csv(session, self.data_dir / f"{prefix}sessions.csv")

        if self.reps:
            _append_csv(pd.DataFrame(self.reps), self.data_dir / f"{prefix}reps.csv")

        # Evitar guardar dos veces la misma sesion
        self.start_time = None

        return session.iloc[0].to_dict()

PLOT_METRICS = [
    "score",
    "repeticiones",
    "duracion_s",
    "reps_por_min",
    "rom_medio",
    "profundidad_media",
    "alineacion_media",
    "pct_reps_correctas",
    "tempo_bajada_medio",
    "tempo_subida_medio",
    "velocidad_subida_media",
    "indice_fatiga",
    "cv_duracion",
    "cv_profundidad",
    "perdidas_postura",
    "reps_antes_primera_perdida",
    "pct_tiempo_en_plancha",
]


def _append_csv(df, path):

    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def load_sessions(data_dir=DATA_DIR, prefix=""):

    path = Path(data_dir) / f"{prefix}sessions.csv"

    if not path.exists():
        return pd.DataFrame()
    
    return pd.read_csv(path, parse_dates=["fecha"])

def render_stats(user, df, metrica, size):

    h, w = size
    #x, y = df["session_id"], df[metrica]

    y = df.loc[df["usuario"] == user, metrica]
    x = [i for i in range(len(y))]

    fig = Figure(figsize=(w / 100, h / 100), dpi=100, layout="constrained") #DPI: pixeles / puntos por pulgada
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    fig.autofmt_xdate() # para que no se pisen las fechas
    fig.patch.set_alpha(0.0) #Exterior transparente
    ax.patch.set_facecolor('white')

    ax.plot(x, y, color='b')
    ax.set_title(f'Evolución de {metrica}')
    ax.set_xlabel('sesion')
    ax.set_ylabel(metrica)
    #ax.legend()
    ax.grid(True)
    canvas.draw()

    grafica = np.asarray(canvas.buffer_rgba())
    grafica = cv2.cvtColor(grafica, cv2.COLOR_RGBA2BGRA)

    return grafica

def draw_stats(grafica, frame):

    height, width = grafica.shape[:2]
    
    fh, fw = frame.shape[:2]

    y, x = (fh // 2) - height // 2, (fw // 2) - width // 2
    x2, y2 = x + width, y + height

    roi = frame[y:y2, x:x2]
    alpha = grafica[:, :, 3:].astype(np.float32) / 255.0

    roi[:] = (1 - alpha) * roi + alpha * grafica[:, :, :3]
    