import cv2 
import numpy as np
import math
import time
from functools import lru_cache

# Fraccion del ancho/alto del texto que hay que restar a (x, y)
# segun el punto de anclaje elegido
ANCHORS = {
    "topleft":     (0.0, 0.0),
    "midtop":      (0.5, 0.0),
    "topright":    (1.0, 0.0),
    "midleft":     (0.0, 0.5),
    "center":      (0.5, 0.5),
    "midright":    (1.0, 0.5),
    "bottomleft":  (0.0, 1.0),
    "midbottom":   (0.5, 1.0),
    "bottomright": (1.0, 1.0),
}

def _is_ttf(font):
    return isinstance(font, cv2.FontFace)

def _put(img, text, origin, font, scale, color, thickness):
    """
    putText para los dos tipos de fuente:
    - Hershey (cv2.FONT_HERSHEY_*): scale es un factor de escala.
    - TrueType (cv2.FontFace, OpenCV 5): scale es el tamaño en pixeles
      y thickness se ignora (el grosor depende del archivo de la fuente).
    """
    if _is_ttf(font):
        cv2.putText(img, text, origin, color, font, int(round(scale)))
    else:
        cv2.putText(img, text, origin, font, scale, color, thickness, cv2.LINE_AA)

def _text_size(text, font, scale, thickness):
    """Tamaño aproximado (ancho, alto sobre la linea base, alto bajo ella)."""
    if _is_ttf(font):
        size = int(round(scale))
        _, _, w, h = cv2.getTextSize((10000, 10000), text, (0, 0), font, size)
        # La caja de FontFace no incluye lo que baja de la linea base
        # se reserva medio tamaño de margen para ello
        return w, h, size // 2

    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    return w, h, baseline

@lru_cache(maxsize=256)
def _ink_box(text, font, scale, thickness):
    """
    Rectangulo que ocupan realmente los trazos del texto, relativo al
    origen de putText: (dx, dy, ancho, alto).

    getTextSize no sirve para centrar con precision: el alto que devuelve
    incluye un margen superior y no coincide con los trazos dibujados.
    Por eso se dibuja el texto en una mascara y se mide. Se cachea para
    no repetirlo cada frame con el mismo texto.
    """

    w, h, baseline = _text_size(text, font, scale, thickness)
    pad = thickness + 2

    mask = np.zeros((h + baseline + 2 * pad, w + 2 * pad), np.uint8)
    origin = (pad, pad + h)
    _put(mask, text, origin, font, scale, 255, thickness)

    ys, xs = np.nonzero(mask)

    if len(xs) == 0:  # texto vacio o solo espacios
        return 0, 0, w, h

    return (
        int(xs.min()) - origin[0],
        int(ys.min()) - origin[1],
        int(xs.max() - xs.min()) + 1,
        int(ys.max() - ys.min()) + 1,
    )

def _draw_border(frame, text, origin, font, scale, thickness,
                 box, border, border_color):
    """
    Dibuja el borde del texto engordando su silueta `border` pixeles.

    No se usa putText con mas grosor porque en OpenCV 5 el grosor del
    trazo deja de crecer a partir de thickness=3, y el borde no aumenta.
    En su lugar: se dibuja el texto en una mascara, se dilata con un
    nucleo circular y se pinta la mascara dilatada con el color del borde.
    """

    frame_h, frame_w = frame.shape[:2]
    x, top, text_w, text_h = box

    # Zona de trabajo: el texto mas el borde (y un margen), recortada al frame
    pad = border + 2
    x0, y0 = max(x - pad, 0), max(top - pad, 0)
    x1 = min(x + text_w + pad, frame_w)
    y1 = min(top + text_h + pad, frame_h)

    if x0 >= x1 or y0 >= y1:  # texto fuera de la imagen
        return

    # Texto en una mascara del tamaño de la zona
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    _put(
        mask, text, (origin[0] - x0, origin[1] - y0),
        font, scale, 255, thickness
    )

    # Engordar la silueta `border` pixeles en todas direcciones
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * border + 1, 2 * border + 1)
    )
    mask = cv2.dilate(mask, kernel)

    # Mezclar el color del borde usando la mascara como transparencia
    # (asi el borde conserva el suavizado de los bordes)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    roi = frame[y0:y1, x0:x1]
    roi[:] = (
        roi * (1.0 - alpha) +
        np.array(border_color, np.float32) * alpha
    ).astype(np.uint8)

def draw_text(frame, text, position, scale=1.0, color=(255, 255, 255),
              thickness=2, border_color=(0, 0, 0), border=2,
              anchor="center", font=cv2.FONT_HERSHEY_SIMPLEX):
    """
    Dibuja texto con borde.

    position: punto (x, y) donde se coloca el texto segun `anchor`
              ("center" por defecto: (x, y) es el centro del texto).
    border:   grosor del borde en pixeles a cada lado (0 = sin borde).
    font:     una fuente Hershey (cv2.FONT_HERSHEY_*) o una fuente
              TrueType cargada con cv2.FontFace("ruta.ttf"). Con TrueType,
              `scale` es el tamaño en pixeles y `thickness` no se usa.

    Devuelve el rectangulo ocupado (x, y, ancho, alto).
    """

    # putText coloca el texto por la esquina inferior izquierda de la
    # linea base, no por su centro. Se mide el rectangulo real del texto
    # y se calcula que origen hace que ese rectangulo quede en su sitio.
    dx, dy, text_w, text_h = _ink_box(text, font, scale, thickness)

    fx, fy = ANCHORS[anchor]
    x = round(position[0] - fx * text_w)
    top = round(position[1] - fy * text_h)
    origin = (x - dx, top - dy)

    if border > 0:
        _draw_border(
            frame, text, origin, font, scale, thickness,
            (x, top, text_w, text_h), border, border_color
        )

    _put(frame, text, origin, font, scale, color, thickness)

    return x, top, text_w, text_h

def load_image(path, size=None, interpolation=cv2.INTER_AREA):
    """
    Carga una imagen (PNG con o sin transparencia) lista para blit_alpha().

    size: (ancho, alto) al que redimensionarla; None = tamaño original.
    interpolation: INTER_AREA suaviza al reducir; para pixel art
    ampliado, INTER_NEAREST mantiene los pixeles nitidos.

    Devuelve (bgr, alpha) en float32:
    - bgr: (h, w, 3)
    - alpha: (h, w, 1) en [0, 1], o None si la imagen no tiene alfa.
    Se convierten una sola vez aqui para no repetirlo en cada frame.
    """

    # IMREAD_UNCHANGED conserva el canal alfa (BGRA) si el PNG lo tiene
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if image is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {path}")

    if image.ndim == 2:  # escala de grises
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if size is not None:
        image = cv2.resize(image, size, interpolation=interpolation)

    if image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        # Forma (h, w, 1) para multiplicar los 3 canales a la vez
        alpha = image[:, :, 3:].astype(np.float32) / 255.0
    else:
        bgr = image.astype(np.float32)
        alpha = None

    return bgr, alpha

def blit_alpha(frame, bgr, alpha, x, y):
    """
    Pega la imagen (bgr, alpha) de load_image() en el frame, con su
    esquina superior izquierda en (x, y), mezclando la transparencia.
    La parte que se salga del frame se recorta.
    """

    x, y = int(x), int(y)
    h, w = bgr.shape[:2]
    fh, fw = frame.shape[:2]

    # zona visible (interseccion con el frame), en coordenadas del frame
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, fw), min(y + h, fh)

    if x1 >= x2 or y1 >= y2:
        return

    # la misma zona en coordenadas de la imagen
    image = bgr[y1 - y:y2 - y, x1 - x:x2 - x]
    roi = frame[y1:y2, x1:x2]

    if alpha is None:
        roi[:] = image.astype(np.uint8)
        return

    a = alpha[y1 - y:y2 - y, x1 - x:x2 - x]

    # imagen donde es opaca, fondo donde es transparente
    roi[:] = (image * a + roi * (1.0 - a)).astype(np.uint8)

BUTTON_FONT_PATH = "fonts/04B_19__.TTF"
BUTTON_COLOR = (127, 57, 41)
BUTTON_HOVER_COLOR = (162, 65, 43)
BUTTON_BORDER_COLOR = (0, 0, 0)
BUTTON_TEXT_COLOR = (255, 255, 255)
BUTTON_HOVER_TEXT_COLOR = (121, 222, 255)

@lru_cache(maxsize=1)
def button_font():
    return cv2.FontFace(BUTTON_FONT_PATH)

class Button:

    def __init__(self, x, y, width, height, text, font=None):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.text = text
        # fuente TTF: None = la fuente de los botones
        self.font = font

        self.hovered = False

        # Tamaño de texto calculado para el ultimo texto: (texto, escala)
        self._fit = (None, None)

    def contains(self, px, py):
        return (
            self.x <= px <= self.x + self.width and
            self.y <= py <= self.y + self.height
        )

    def update(self, mouse_pos):
        if mouse_pos:
            xpos, ypos = mouse_pos
            if self.contains(xpos, ypos):
                self.hovered = True
            else:
                self.hovered = False

    def _fit_text(self, font, border, padding_x=0.08, padding_y=0.22, max_size=40):
        """
        Tamaño (en pixeles, fuente TTF) para que el texto quepa dentro del
        boton dejando un margen interior.

        El tamaño del texto es proporcional a la escala: se mide una vez
        con una escala de referencia y se escala en proporcion. Se guarda
        el resultado y solo se recalcula si cambia el texto.
        """

        if self._fit[0] == self.text:
            return self._fit[1]

        # Espacio disponible descontando el margen y el borde del texto
        available_w = self.width * (1 - 2 * padding_x) - 2 * border
        available_h = self.height * (1 - 2 * padding_y) - 2 * border

        reference = 100
        _, _, text_w, text_h = _ink_box(self.text, font, reference, 1)

        size = reference * min(
            available_w / max(text_w, 1),
            available_h / max(text_h, 1)
        )
        size = int(max(8, min(max_size, size)))

        self._fit = (self.text, size)
        return size

    def draw(self, frame):

        fill = BUTTON_HOVER_COLOR if self.hovered else BUTTON_COLOR
        p1 = (self.x, self.y)
        p2 = (self.x + self.width, self.y + self.height)

        cv2.rectangle(frame, p1, p2, fill, -1)
        cv2.rectangle(frame, p1, p2, BUTTON_BORDER_COLOR, 3)

        if not self.text:
            return

        # Texto TTF ajustado al boton, centrado y con borde negro
        font = self.font or button_font()
        border = 2
        size = self._fit_text(font, border)

        draw_text(
            frame,
            self.text,
            (self.x + self.width // 2, self.y + self.height // 2),
            scale=size,
            font=font,
            color=BUTTON_HOVER_TEXT_COLOR if self.hovered else BUTTON_TEXT_COLOR,
            border=border,
            border_color=BUTTON_BORDER_COLOR,
        )

class ToggleButton(Button):

    """
    Boton que recorre una lista de opciones en cada pulsacion.

    options: lista de valores posibles, p. ej. ["left", "right"].
    El ultimo argumento (text) es la opcion inicial.
    """

    def __init__(self, options, x, y, width, height, text):
        super().__init__(x, y, width, height, text)

        self.options = list(options)
        # Empezar en la opcion inicial para que la primera pulsacion
        self.index = self.options.index(text)

    @property
    def value(self):
        return self.options[self.index]

    def toggle(self):
        self.index = (self.index + 1) % len(self.options)
        self.text = self.value
        return self.value

class ImageButton(Button):
    """
    Boton con un icono (PNG, con o sin transparencia) en lugar de texto.
    """

    def __init__(self, image, x, y, width, height, text="", padding_ratio=0.1):
        super().__init__(x, y, width, height, text)

        # Margen interior para que el icono no tape el borde del boton
        pad_x = int(width * padding_ratio)
        pad_y = int(height * padding_ratio)
        size = (max(1, width - 2 * pad_x), max(1, height - 2 * pad_y))

        self.icon, self.alpha = load_image(image, size)

        self.icon_x = x + pad_x
        self.icon_y = y + pad_y

    def draw(self, frame):
        # Fondo y borde del boton (sin texto si text == "")
        super().draw(frame)

        blit_alpha(frame, self.icon, self.alpha, self.icon_x, self.icon_y)

class ClickableImage(Button):
    """
    Icono clickable (no tiene rectángulo)
    """
    def __init__(self, image, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        
        size = (width , height)

        self.icon, self.alpha = load_image(image, size)

        self.icon_x = x
        self.icon_y = y

    def draw(self, frame):
        blit_alpha(frame, self.icon, self.alpha, self.icon_x, self.icon_y)

class LoopingVideo:
    """
    Reproduce un video en bucle a su velocidad real, independientemente
    de los FPS del bucle principal.

    read() devuelve (frame, es_nuevo):
    - frame: copia del frame actual (se puede dibujar encima sin
      estropear el original), o None si el video no se puede leer.
    - es_nuevo: True si es un frame distinto al de la llamada anterior.
      Sirve para no repetir trabajo (p. ej. MediaPipe) con el mismo frame.
    """

    def __init__(self, path, size=None):
        self.cap = cv2.VideoCapture(path)

        if not self.cap.isOpened():
            raise FileNotFoundError(f"No se pudo abrir el video: {path}")

        # Tamaño de salida (ancho, alto); None = el del video
        self.size = size

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_time = 1.0 / fps if fps > 0 else 1.0 / 30

        self.frame = None
        self.next_time = 0.0

    def read(self):

        now = time.perf_counter()

        # Aun no toca el siguiente frame: repetir el actual
        if self.frame is not None and now < self.next_time:
            return self.frame.copy(), False

        ok, frame = self.cap.read()

        # Fin del video: volver al principio
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()

            if not ok:
                return None, False

        if self.size is not None and (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)

        self.frame = frame

        # Programar el siguiente frame. Si vamos con retraso (primer frame,
        # o el bucle va mas lento que el video) se cuenta desde ahora, en
        # vez de leer varios frames seguidos para recuperar el retraso.
        self.next_time += self.frame_time

        if self.next_time < now:
            self.next_time = now + self.frame_time

        return frame.copy(), True

    def release(self):
        self.cap.release()

class Countdown:
    def __init__(self, fps=60, seconds_per_number=1):
        self.fps = fps
        self.frames_per_number = int(fps * seconds_per_number)
        self.total_frames = self.frames_per_number * 4

    def draw(self, frame, current_frame):
        h, w = frame.shape[:2]
        center = (w // 2, h // 2)

        # Fondo ligeramente oscurecido
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

        # Determinar número actual
        if current_frame >= self.total_frames:
            return frame, True

        section = current_frame // self.frames_per_number
        progress = (current_frame % self.frames_per_number) / self.frames_per_number

        if section < 3:
            number = 3 - section
            color = (255, 200, 50)  # Azul/cian BGR
            text = str(number)
        else:
            text = "GO!"
            color = (50, 255, 50)

        # Animación de escala: zoom de entrada y salida
        scale = 1.0 + 1.2 * math.sin(math.pi * progress)
        scale *= 1.0 - 0.25 * progress

        # Efecto de rebote vertical
        bounce = int(-25 * math.sin(math.pi * progress))

        # Tamaño del texto
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 3.0 * scale if text != "GO!" else 2.5 * scale
        thickness = max(2, int(6 * scale))

        (tw, th), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        text_x = center[0] - tw // 2
        text_y = center[1] + th // 2 + bounce

        # Círculo animado
        radius = int(95 + 25 * math.sin(math.pi * progress))
        angle = int(360 * progress)

        cv2.ellipse(
            frame,
            center,
            (radius, radius),
            -90,
            0,
            angle,
            color,
            5,
            cv2.LINE_AA
        )

        # Brillo exterior
        glow = frame.copy()
        cv2.circle(glow, center, radius, color, 12, cv2.LINE_AA)
        frame = cv2.addWeighted(glow, 0.20, frame, 0.80, 0)

        # Sombra del texto
        cv2.putText(
            frame, text,
            (text_x + 4, text_y + 4),
            font, font_scale,
            (0, 0, 0), thickness + 3,
            cv2.LINE_AA
        )

        # Texto principal
        cv2.putText(
            frame, text,
            (text_x, text_y),
            font, font_scale,
            color, thickness,
            cv2.LINE_AA
        )

        return frame, False

def make_grid(y, x, h, w, column_n, n):
    """
    Devulve una lista de posiciones donde colocar bottones, 
    junto con su height and width.
    Si la fila no esta llena posiciona desde el centro.
    """
    column_n = max(1, min(column_n, n))
    row_n = math.ceil(n / column_n)

    bh, bw = h // row_n, w // column_n

    y0 = y + (h - row_n * bh) // 2
    x0 = x + (w - column_n * bw) // 2

    positions = []

    for i in range(row_n):

        in_row = min(column_n, n - i * column_n)
        offset = (column_n - in_row) * bw // 2

        for j in range(in_row):
            positions.append((y0 + i * bh, x0 + offset + j * bw))

    return positions, (bh, bw)