import cv2
import math
import random
import time
from datetime import datetime

import numpy as np

from interfaz import load_image, blit_alpha

# Sprites del pajaro en orden de aleteo (alas abajo -> medio -> arriba)
BIRD_SPRITES = [
    "assets/yellowbird-downflap.png",
    "assets/yellowbird-midflap.png",
    "assets/yellowbird-upflap.png",
]


class SpriteAnimation:
    """
    Animacion por fotogramas que avanza con el tiempo (dt), no con los
    frames del bucle: la velocidad no depende de los FPS del juego.

    No sabe nada del objeto que anima; quien la usa decide la velocidad
    (fps) en cada update().
    """

    def __init__(self, paths, size=None, ping_pong=True,
                 interpolation=cv2.INTER_NEAREST):

        frames = [load_image(p, size, interpolation) for p in paths]

        # Vaiven: 0 1 2 -> 0 1 2 1, para no saltar de golpe 
        # del último fotograma al primero (aletear del pájaro)
        if ping_pong and len(frames) > 2:
            frames += frames[-2:0:-1]

        self.frames = frames
        self.width = frames[0][0].shape[1]
        self.height = frames[0][0].shape[0]

        # Posicion en la animacion: la parte entera es el fotograma
        # actual y la decimal, cuanto falta para el siguiente
        self.phase = 0.0

    def update(self, dt, fps):
        self.phase = (self.phase + fps * dt) % len(self.frames)

    def current(self):
        return self.frames[int(self.phase)]

    def reset(self):
        self.phase = 0.0

    def draw(self, frame, cx, cy):
        bgr, alpha = self.current()
        blit_alpha(frame, bgr, alpha, cx - self.width // 2, cy - self.height // 2)

class Bird:
    """
    Esta clase controla la física el dibujado y el renderizado del pájaro.
    También se encarga de la colisión con el suelo.
    Gestiona SpriteAnimation: velocidad de reprodución en base a velocity_y.
    """
    def __init__(self, x=200, y=300, sprites=BIRD_SPRITES, sprite_scale=1.3):

        self.x = x
        self.y = float(y)

        self.velocity_y = 0.0

        self.gravity = 165

        self.min_power = 30.0
        self.max_power = 300.0

        # Radio del pajaro (circulo de colision)
        self.radius = 20

        # Animacion: el sprite se escala respecto al circulo de colision
        # (algo mayor, porque el dibujo no llena toda la imagen)
        # manteniendo la proporcion de la imagen original.
        # sprites=None (sin assets): se dibuja un circulo
        self.animation = None

        if sprites is not None:
            sprite_h, sprite_w = cv2.imread(sprites[0]).shape[:2]
            width = int(2 * self.radius * sprite_scale)
            height = int(width * sprite_h / sprite_w)

            self.animation = SpriteAnimation(sprites, size=(width, height))

        # Aleteo normal y extra con un salto de potencia maxima
        self.base_flap_fps = 8
        self.max_extra_flap_fps = 16

    def jump(self, depth):

        if depth is None or depth < 0.15:
            return

        # Convertir profundidad en impulso
        power = (
            self.min_power +
            depth * (self.max_power - self.min_power)
        )

        # Aplicar impulso hacia arriba
        self.velocity_y = -power

    def collides_with_ground(self, screen_height):
        # Choca cuando la parte inferior del circulo alcanza
        # el borde inferior de la pantalla (la Y crece hacia abajo)
        return self.y + self.radius >= screen_height
    
    def update(self, dt):

        # Aplicar gravedad
        self.velocity_y += self.gravity * dt

        # Actualizar posicion
        self.y += self.velocity_y * dt

        # Aleteo: mas rapido cuanto mas impulso hacia arriba le queda
        boost = max(0.0, -self.velocity_y) / self.max_power
        flap_fps = self.base_flap_fps + boost * self.max_extra_flap_fps

        if self.animation is not None:
            self.animation.update(dt, flap_fps)

    def reset(self, x, y):
        self.x = x
        self.y = float(y)
        self.velocity_y = 0.0
        if self.animation is not None:
            self.animation.reset()

    def draw(self, frame, show_hitbox=False):

        center = (int(self.x), int(self.y))

        if self.animation is not None:
            self.animation.draw(frame, *center)
        else:
            # Sin sprites: circulo amarillo con borde negro
            cv2.circle(frame, center, self.radius, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, center, self.radius, (0, 0, 0), 2, cv2.LINE_AA)

        # Circulo de colision (util para ajustar sprite_scale)
        if show_hitbox:
            cv2.circle(
                frame,
                (int(self.x), int(self.y)),
                self.radius,
                (0, 0, 255),
                1
            )

class ChargedJump:
    """
    Salto cargado (modo debug): mientras se mantiene pulsado se acumula
    carga de 0 a 1, y al soltar se devuelve como profundidad del salto,
    igual que la que calcula el detector de flexiones.
    """

    def __init__(self, full_charge_time=1.0):
        self.full_charge_time = full_charge_time # Segundos
        self.charge = 0.0
        self.charging = False

    def update(self, pressed, dt):

        if pressed:
            self.charging = True
            self.charge = min(1.0, self.charge + dt / self.full_charge_time)
            return None

        if self.charging:
            depth = self.charge
            self.reset()
            return depth

        return None

    def reset(self):
        self.charge = 0.0
        self.charging = False

def circle_rect_collision(cx, cy, radius, x, y, w, h):

    """
    Detecta si el pájaro colisiona con alguna tubería
    """

    # Punto del rectángulo más cercano al centro del círculo
    closest_x = max(x, min(cx, x + w))
    closest_y = max(y, min(cy, y + h))

    # Distancia entre ambos puntos
    dx = cx - closest_x
    dy = cy - closest_y

    # Comprobar si la distancia es menor que el radio
    return dx**2 + dy**2 <= radius**2

PIPE_SPRITE = "assets/pipe-green.png"


class PipeSprite:
    """
    Imagen de la tuberia preparada una sola vez para dibujar tuberias de
    cualquier altura sin deformar la boca:

    - Se escala al ancho de la tuberia (manteniendo la proporcion).
    - Si queda mas corta que la pantalla, se alarga repitiendo la ultima
      fila del cuerpo (el cuerpo es uniforme, asi que no se nota).
    - Para dibujar se recorta el trozo necesario empezando por la boca,
      en vez de estirar la imagen.
    """

    def __init__(self, path, width, min_height):

        # Alto escalado manteniendo la proporcion de la imagen original
        src_h, src_w = cv2.imread(path).shape[:2]
        height = round(src_h * width / src_w)

        bgr, alpha = load_image(path, (width, height), cv2.INTER_NEAREST)

        if height < min_height:
            pad = ((0, min_height - height), (0, 0), (0, 0))
            bgr = np.pad(bgr, pad, mode="edge")
            if alpha is not None:
                alpha = np.pad(alpha, pad, mode="edge")

        self.bottom = (bgr, alpha)
        self.top = (bgr[::-1], alpha[::-1] if alpha is not None else None)

    @staticmethod
    def _crop(image, rows):
        bgr, alpha = image
        return bgr[rows], (alpha[rows] if alpha is not None else None)

    def draw_bottom(self, frame, x, y, height):
        if height <= 0:
            return
        bgr, alpha = self._crop(self.bottom, slice(0, height))
        blit_alpha(frame, bgr, alpha, x, y)

    def draw_top(self, frame, x, height):
        if height <= 0:
            return
        # Las ultimas `height` filas de la imagen volteada (las de la boca)
        bgr, alpha = self._crop(self.top, slice(-height, None))
        blit_alpha(frame, bgr, alpha, x, 0)

class PipePair:

    def __init__(self, x, gap_y, gap_height=180, width=70, speed=250,
                 sprite=None):
        self.x = float(x)
        self.gap_y = gap_y
        self.gap_height = gap_height
        self.width = width
        self.speed = speed

        # PipeSprite compartido por todas las tuberias (None = rectangulos)
        self.sprite = sprite

        self.scored = False

    def update(self, dt):
        self.x -= self.speed * dt

    def draw(self, frame):

        height, _ = frame.shape[:2]

        # Límites del hueco
        gap_top = int(self.gap_y - self.gap_height / 2)
        gap_bottom = int(self.gap_y + self.gap_height / 2)

        x1 = int(self.x)
        x2 = int(self.x + self.width)

        if self.sprite is not None:
            self.sprite.draw_top(frame, x1, gap_top)
            self.sprite.draw_bottom(frame, x1, gap_bottom, height - gap_bottom)
            return

        # Sin sprite: rectangulos
        # Tubería superior
        cv2.rectangle(
            frame,
            (x1, 0),
            (x2, gap_top),
            (0, 200, 0),
            -1
        )

        # Tubería inferior
        cv2.rectangle(
            frame,
            (x1, gap_bottom),
            (x2, height),
            (0, 200, 0),
            -1
        )

    def is_off_screen(self):
        return self.x + self.width < 0

    def is_passed_by(self, player):
        return player.x > self.x + self.width

    def collides_with(self, frame, player):

        # Límites del hueco
        gap_top = int(self.gap_y - self.gap_height / 2)
        gap_bottom = int(self.gap_y + self.gap_height / 2)

        p1 = circle_rect_collision(
            player.x,
            player.y,
            player.radius,
            self.x,
            0,
            self.width,
            gap_top
        )

        p2 = circle_rect_collision(
                    player.x,
                    player.y,
                    player.radius,
                    self.x,
                    gap_bottom,
                    self.width,
                    frame.shape[0] - gap_bottom
                )

        return p1 or p2
        
class PipeManager:

    def __init__(
        self,
        screen_width,
        screen_height,
        spawn_interval=2.0,
        gap_height=180,
        speed=250,
        pipe_width=70,
        sprite_path=PIPE_SPRITE
    ):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.pipe_width = pipe_width

        # Una sola imagen para todas las tuberias: se hacen recortes
        self.sprite = (
            PipeSprite(sprite_path, pipe_width, screen_height)
            if sprite_path is not None else None
        )

        self.spawn_interval = spawn_interval
        self.gap_height = gap_height
        self.speed = speed

        self.pipes = []
        self.spawn_timer = 0

    def spawn_pipe(self):

        margin = 80

        min_y = margin + self.gap_height // 2
        max_y = self.screen_height - margin - self.gap_height // 2

        gap_y = random.randint(min_y, max_y)

        pipe = PipePair(
            x=self.screen_width,
            gap_y=gap_y,
            gap_height=self.gap_height,
            width=self.pipe_width,
            speed=self.speed,
            sprite=self.sprite
        )

        self.pipes.append(pipe)

    def update(self, dt):

        self.spawn_timer += dt

        if self.spawn_timer >= self.spawn_interval:
            self.spawn_pipe()
            self.spawn_timer -= self.spawn_interval

        for pipe in self.pipes:
            pipe.update(dt)

        self.pipes = [
            pipe for pipe in self.pipes
            if not pipe.is_off_screen()
        ]

    def count_passed(self, player):

        passed = 0

        for pipe in self.pipes:

            if not pipe.scored and pipe.is_passed_by(player):
                pipe.scored = True
                passed += 1

        return passed

    def reset(self):
        self.pipes.clear()
        self.spawn_timer = 0
            
    def draw(self, frame):

        for pipe in self.pipes:
            pipe.draw(frame)

    def __iter__(self):
        for pipe in self.pipes:
            yield pipe


# --------------------------------------------------
# Fondo con parallax
# --------------------------------------------------

BACKGROUND_DIR = "assets/city background"

# Capas de atras hacia delante: (nombre, velocidad, filas a recortar abajo)
# El arbusto trae abajo una franja verde a medias que no forma parte del dibujo y se recorta.
BACKGROUND_LAYERS = [
    ("sky", 0,  0),
    ("buildings back", 6, 0),
    ("buildings front", 12, 0),
    ("bush", 24, 26),
    ("fence", 36,  0),
]

# Altura de las imagenes originales (la del cielo, que ocupa todo el alto)
BACKGROUND_HEIGHT = 180


def theme_for_hour(hour):
    """Tema del fondo segun la hora del dia (0-23)."""

    if 8 <= hour < 18:
        return "day"
    if 18 <= hour < 21 or 6 <= hour < 8:   # atardecer y amanecer
        return "evening"
    return "night"


class _ParallaxLayer:

    def __init__(self, path, speed, trim_bottom, scale, screen_w, screen_h):

        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if image is None:
            raise FileNotFoundError(f"No se pudo cargar la imagen: {path}")

        if trim_bottom:
            image = image[:-trim_bottom]

        h, w = image.shape[:2]
        tile_w = max(1, round(w * scale))
        tile_h = max(1, round(h * scale))
        image = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)

        #número de duplicados para cubrir la resolución de la cámara
        reps = math.ceil((screen_w + tile_w) / tile_w)
        image = np.tile(image, (1, reps, 1))

        self.bgr = np.ascontiguousarray(image[:, :, :3])

        alpha = image[:, :, 3] if image.shape[2] == 4 else None

        if alpha is None or alpha.min() == 255:
            self.mask = None
        else:
            self.mask = np.ascontiguousarray((alpha > 127).astype(np.uint8))

        self.tile_w = tile_w
        # Alineada abajo: todas las capas comparten la linea del suelo
        self.y = screen_h - tile_h
        self.speed = speed * scale
        self.offset = 0.0

    def update(self, dt):
        self.offset = (self.offset + self.speed * dt) % self.tile_w

    def draw(self, frame):

        _, fw = frame.shape[:2]
        x0 = int(self.offset)

        window = self.bgr[:, x0:x0 + fw]

        # Recortar si la capa sobresale por arriba de la pantalla
        top = max(self.y, 0)
        window = window[top - self.y:]
        dst = frame[top:top + window.shape[0], :fw]

        if self.mask is None:
            dst[:] = window
        else:
            #se usa máscara porque el alpha es 0 o 255
            mask = self.mask[top - self.y:, x0:x0 + fw]
            #copiar solo el objeto
            cv2.copyTo(window, mask, dst)

class ParallaxBackground:
    """
    Fondo de varias capas que se desplazan a distinta velocidad.

    Lleva su propio reloj (como LoopingVideo), asi que basta con llamar a
    draw(frame) cada frame. El tema (dia, atardecer, noche) se cambia con
    set_theme(); solo se cargan las imagenes del tema actual.
    """

    def __init__(self, screen_w, screen_h, theme=None, layers=BACKGROUND_LAYERS,
                 folder=BACKGROUND_DIR):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.layer_config = layers
        self.folder = folder

        # Factor para que el fondo ocupe todo el alto de la pantalla
        self.scale = screen_h / BACKGROUND_HEIGHT

        self.theme = None
        self.layers = []
        self.last_time = None

        self.set_theme(theme or theme_for_hour(datetime.now().hour))

    def set_theme(self, theme):
        """Carga las capas del tema (solo si cambia)."""

        if theme == self.theme:
            return

        self.layers = [
            _ParallaxLayer(
                f"{self.folder}/{theme}/{theme} {name}.png",
                speed, trim, self.scale, self.screen_w, self.screen_h
            )
            for name, speed, trim in self.layer_config
        ]
        self.theme = theme

    def update_theme(self):
        self.set_theme(theme_for_hour(datetime.now().hour))

    def draw(self, frame):

        now = time.perf_counter()

        # Limitar dt: al volver al menú desde settings despues de un rato no debe dar un
        # salto de golpe
        dt = 0.0 if self.last_time is None else min(now - self.last_time, 0.05)
        self.last_time = now

        for layer in self.layers:
            layer.update(dt)
            layer.draw(frame)
