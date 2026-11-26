import numpy as np
import math
from cv2 import (putText, line, circle, ellipse, addWeighted,
                 FONT_HERSHEY_SIMPLEX, LINE_AA)
from itertools import chain

# region CONSTANTES
NOSE = 0

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

LEFT_ELBOW = 13
RIGHT_ELBOW = 14

LEFT_WRIST = 15
RIGHT_WRIST = 16

LEFT_HIP = 23
RIGHT_HIP = 24

LEFT_KNEE = 25
RIGHT_KNEE = 26

LEFT_ANKLE = 27
RIGHT_ANKLE = 28

LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

# Catalogo de angulos

JOINTS = {

    # Codos
    "left_elbow": (
        LEFT_SHOULDER,
        LEFT_ELBOW,
        LEFT_WRIST
    ),

    "right_elbow": (
        RIGHT_SHOULDER,
        RIGHT_ELBOW,
        RIGHT_WRIST
    ),

    # Hombros
    "left_shoulder": (
        LEFT_ELBOW,
        LEFT_SHOULDER,
        LEFT_HIP
    ),

    "right_shoulder": (
        RIGHT_ELBOW,
        RIGHT_SHOULDER,
        RIGHT_HIP
    ),

    # Caderas
    "left_hip": (
        LEFT_SHOULDER,
        LEFT_HIP,
        LEFT_KNEE
    ),

    "right_hip": (
        RIGHT_SHOULDER,
        RIGHT_HIP,
        RIGHT_KNEE
    ),

    # Rodillas
    "left_knee": (
        LEFT_HIP,
        LEFT_KNEE,
        LEFT_ANKLE
    ),

    "right_knee": (
        RIGHT_HIP,
        RIGHT_KNEE,
        RIGHT_ANKLE
    ),

    # Tobillos
    "left_ankle": (
        LEFT_KNEE,
        LEFT_ANKLE,
        LEFT_FOOT_INDEX
    ),

    "right_ankle": (
        RIGHT_KNEE,
        RIGHT_ANKLE,
        RIGHT_FOOT_INDEX
    ),

    "left_body_alignment": (
    LEFT_SHOULDER,
    LEFT_HIP,
    LEFT_ANKLE
    ),

    "right_body_alignment": (
    RIGHT_SHOULDER,
    RIGHT_HIP,
    RIGHT_ANKLE
    )

}

INCLINACIONES = {

    "left_body_inclination": (
    LEFT_SHOULDER,
    LEFT_ANKLE
    ),
    
    "right_body_inclination": (
    RIGHT_SHOULDER,
    RIGHT_ANKLE
    )
}

# endregion

# region cálculos geométricos
def calculate_angle(a, b, c):
    """
    Calcula el angulo ABC en grados.

    a, b, c: coordenadas 2D de tres puntos.
    b es el vertice del angulo.
    """

    # Crear los vectores con origen en B
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)

    # Calcular las magnitudes de los vectores
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    # Evitar divisiones por cero
    if norm_ba == 0 or norm_bc == 0:
        return None

    # Producto escalar
    dot_product = np.dot(ba, bc)

    # Calcular coseno del angulo
    cosine = dot_product / (norm_ba * norm_bc)

    # Evitar errores numericos en arccos
    cosine = np.clip(cosine, -1.0, 1.0)

    # Convertir a grados
    angle = np.degrees(np.arccos(cosine))

    return angle

def get_landmark_point(landmarks, index, image_shape,
                       min_visibility=0.5):

    landmark = landmarks[index]

    # Comprobar visibilidad
    if landmark.visibility < min_visibility:
        return None

    height, width = image_shape[:2]

    # Convertir coordenadas normalizadas a pixeles
    x = landmark.x * width
    y = landmark.y * height

    return np.array([x, y], dtype=float)

def get_joint_angle(landmarks, indices, image_shape,
                    min_visibility=0.5):

    # Obtener los tres puntos
    a = get_landmark_point(
        landmarks, indices[0], image_shape, min_visibility
    )

    b = get_landmark_point(
        landmarks, indices[1], image_shape, min_visibility
    )

    c = get_landmark_point(
        landmarks, indices[2], image_shape, min_visibility
    )

    # Si algun punto no es suficientemente visible
    if a is None or b is None or c is None:
        return None

    # Calcular el angulo
    return calculate_angle(a, b, c)

def classify_angle(angle, extended=160, flexed=100):
    
    if angle is None:
        return "No detectado"

    if angle >= extended:
        return "Extendido"

    elif angle <= flexed:
        return "Flexionado"

    else:
        return "Intermedio"

def draw_angles(frame, landmarks):

    angles = get_all_angles(frame, landmarks)

    # Angulos que queremos visualizar
    displayed_angles = [
        "left_elbow",
        "right_elbow",
        "left_shoulder",
        "right_shoulder",
        "left_knee",
        "right_knee"
    ]

    # Dibujar los angulos en pantalla
    y_position = 30

    for name in displayed_angles:

        angle = angles[name]

        if angle is None:
            text = f"{name}: N/A"
        else:
            text = f"{name}: {angle:.1f} deg"

        putText(
            frame,
            text,
            (20, y_position),
            FONT_HERSHEY_SIMPLEX,
            0.65, #Size
            (0, 0, 255),
            2,
            LINE_AA #Suavizado de los bordes
        )

        y_position += 30

    return angles

def angulo_eje_horizontal(dx, dy):
    return math.degrees(math.atan2(dy, dx))

def get_all_angles(frame, landmarks):

    angles = {}
    
    # Calcular todos los angulos del catalogo
    for name, indices in JOINTS.items():

        angle = get_joint_angle(
            landmarks,
            indices,
            frame.shape
        )

        angles[name] = angle

    #ángulos con la horizontal

    for k, v in INCLINACIONES.items():
        a, b = (
            get_landmark_point(landmarks, v[0], frame.shape), 
            get_landmark_point(landmarks, v[1], frame.shape)
            )
        
        if a is None or b is None:
                angles[k] = None
                continue
        
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        angles[k] = angulo_eje_horizontal(dx, dy)

    return angles

#endregion

# Conexiones del esqueleto completo de MediaPipe
CONNECTIONS = [
    # Cara
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),

    # Tronco
    (11, 12),
    (11, 23), (12, 24),
    (23, 24),

    # Brazo izquierdo
    (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21),

    # Brazo derecho
    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22),

    # Pierna izquierda
    (23, 25), (25, 27),
    (27, 29), (29, 31), (27, 31),

    # Pierna derecha
    (24, 26), (26, 28),
    (28, 30), (30, 32), (28, 32)
]

GREEN = (0, 255, 0)
RED = (0, 0, 255)


def draw_angle_arc(frame, a, b, c, color, radius=None, thickness=2,
                   fill_alpha=0.35, radius_ratio=0.3,
                   min_radius=15, max_radius=60):
    """
    Dibuja el arco del angulo ABC (vertice en b), entre los segmentos BA y BC.

    radius:       radio del arco en pixeles. Si es None se calcula como
                  radius_ratio * (lado mas corto), limitado a
                  [min_radius, max_radius].
    fill_alpha:   opacidad del sector relleno (0 = solo el arco).
    """

    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))

    ba = a - b
    bc = c - b

    len_ba = np.linalg.norm(ba)
    len_bc = np.linalg.norm(bc)

    if len_ba == 0 or len_bc == 0:
        return

    # 1. Direccion de cada lado respecto al eje X de la imagen.
    #    Como la Y crece hacia abajo, atan2 da el angulo en sentido
    #    horario, que es el mismo criterio que usa cv2.ellipse.
    angle_a = math.degrees(math.atan2(ba[1], ba[0]))
    angle_c = math.degrees(math.atan2(bc[1], bc[0]))

    # 2. Recorrido de A a C en sentido horario, entre 0 y 360
    sweep = (angle_c - angle_a) % 360

    # 3. Quedarse con el arco pequeño (el angulo interior, <= 180)
    if sweep <= 180:
        start = angle_a
    else:
        start = angle_c
        sweep = 360 - sweep

    end = start + sweep

    # 4. Radio proporcional al lado mas corto, para que no se salga de las rectas
    if radius is None:
        radius = radius_ratio * min(len_ba, len_bc)
        radius = max(min_radius, min(max_radius, radius))

    r = int(round(radius))
    cx, cy = int(round(b[0])), int(round(b[1]))

    # 5. Sector relleno semitransparente (solo en la zona del arco)
    if fill_alpha > 0:

        frame_h, frame_w = frame.shape[:2]
        x0, y0 = max(cx - r - 2, 0), max(cy - r - 2, 0)
        x1, y1 = min(cx + r + 3, frame_w), min(cy + r + 3, frame_h)

        if x0 < x1 and y0 < y1:
            roi = frame[y0:y1, x0:x1]
            overlay = roi.copy()

            # thickness=-1 rellena el sector (forma de "porcion de tarta")
            ellipse(overlay, (cx - x0, cy - y0), (r, r), 0,
                    start, end, color, -1, LINE_AA)

            addWeighted(overlay, fill_alpha, roi, 1 - fill_alpha, 0, dst=roi)

    # 6. Contorno del arco
    ellipse(frame, (cx, cy), (r, r), 0, start, end, color, thickness, LINE_AA)


class Skeleton():

    JOINTS = JOINTS

    def __init__(self, image_shape, joints=None, min_visibility=0.5,
                 line_color=GREEN, point_color=RED, enabled=True,
                 arc_joints=None):

        # Si es False, draw() no dibuja nada (opcion de ocultar el esqueleto)
        self.enabled = enabled

        if joints is None:
            self.joints_name = []
            self.connections = {"body": CONNECTIONS}
            self.point_indices = None
        else:
            self.joints_name = joints
            self.joints = {joint: self.JOINTS[joint] for joint in self.joints_name}
            self.connections = {
                joint: [
                    (indices[0], indices[1]),
                    (indices[1], indices[2])
                ] for joint, indices in self.joints.items()
            }
            self.point_indices = list(dict.fromkeys(
                chain.from_iterable(self.joints.values())
            ))

        # Angulos que se dibujan como arco. Por defecto, los mismos
        # que las articulaciones dibujadas; [] para no dibujar ninguno.
        if arc_joints is None:
            arc_joints = self.joints_name

        self.arc_joints = {joint: self.JOINTS[joint] for joint in arc_joints}

        self.min_visibility = min_visibility
        self.line_color = line_color
        self.point_color = point_color

        self.landmarks = []
        self.points = []
        self.angles = {}

        self.height = image_shape[0]
        self.width = image_shape[1]

    def update(self, landmarks, angles=None):
        angles = angles or {}

        self.landmarks = landmarks
        self.angles = {
            joint: angles.get(joint)
            for joint in chain(self.joints_name, self.arc_joints)
        }

        self.points = [
            (int(landmark.x * self.width), int(landmark.y * self.height))
            for landmark in landmarks
        ]

    def is_visible(self, index):
        return self.landmarks[index].visibility >= self.min_visibility

    def get_connection_color(self, joint):
        return self.line_color

    def draw(self, frame):

        if not self.enabled or not self.landmarks:
            return

        # Dibujar conexiones
        for joint, connections in self.connections.items():

            color = self.get_connection_color(joint)

            for start, end in connections:

                # Evitar dibujar puntos poco visibles
                if not self.is_visible(start) or not self.is_visible(end):
                    continue

                line(
                    frame,
                    self.points[start],
                    self.points[end],
                    color,
                    2  # grosor
                )

        # Dibujar arcos de los angulos (antes que los puntos,
        # para que el punto del vertice quede encima)
        for joint, (ia, ib, ic) in self.arc_joints.items():

            if not all(self.is_visible(i) for i in (ia, ib, ic)):
                continue

            draw_angle_arc(
                frame,
                self.points[ia],
                self.points[ib],
                self.points[ic],
                self.get_connection_color(joint)
            )

        # Dibujar articulaciones
        indices = (
            range(len(self.landmarks))
            if self.point_indices is None
            else self.point_indices
        )

        for i in indices:

            if not self.is_visible(i):
                continue

            circle(
                frame,
                self.points[i],
                5,  # Radio
                self.point_color,  # (B, G, R)
                -1  # Rellena completamente
            )

class PushUpSkeleton(Skeleton):

    def __init__(self, image_shape, side="left",
                 elbow_threshold=150, body_threshold=160, **kwargs):

        self.side = side

        # Angulo minimo para que cada articulacion se considere correcta
        self.thresholds = {
            f"{side}_elbow": elbow_threshold,
            f"{side}_body_alignment": body_threshold
        }

        super().__init__(
            image_shape,
            joints=list(self.thresholds),
            **kwargs
        )

    def get_connection_color(self, joint):

        angle = self.angles.get(joint)
        threshold = self.thresholds.get(joint)

        if angle is not None and threshold is not None and angle <= threshold:
            return RED

        return self.line_color
