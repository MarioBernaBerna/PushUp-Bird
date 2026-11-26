import mediapipe as mp #Detección corporal
import cv2 #Webcam y procesamiento de imagen
import pygame #interfaz y mecánicas de juego
import numpy as np  #cálculos geométricos
import time
import argparse
from math import inf

from geometry import get_all_angles, Skeleton, PushUpSkeleton
from exercise import PushUpGestureController
from game import (Bird, PipeManager, ChargedJump, ParallaxBackground,
                  BIRD_SPRITES, PIPE_SPRITE)
from metrics import DATA_DIR, PLOT_METRICS, SessionRecorder, load_sessions, render_stats, draw_stats

# --------------------------------------------------
# 0. Argumentos: python main.py --debug
# --------------------------------------------------

parser = argparse.ArgumentParser(description="PushUp Bird")
parser.add_argument(
    "--debug",
    action="store_true",
    help="En partida: mantener ESPACIO carga el salto (se suelta para "
         "saltar) y el click izquierdo salta sin hacer flexiones"
)
parser.add_argument(
    "--user",
    default="default",
    help="Nombre del usuario con el que se guardan las metricas"
)
parser.add_argument(
    "--no-video",
    action="store_true",
    help="Permite correr el juego sin disponer de los archivos de video"
)
parser.add_argument(
    "--no-assets",
    action="store_true",
    help="Permite correr el juego sin la carpeta assets: botones de texto "
         "en lugar de iconos, pajaro y tuberias dibujados y sin fondo"
)
args = parser.parse_args()

DEBUG = args.debug
VIDEO = not args.no_video
ASSETS = not args.no_assets

DEBUG_CLICK_DEPTH = 0.6   # profundidad del salto con click (0..1)
from interfaz import Button, ImageButton, ToggleButton, ClickableImage, Countdown, LoopingVideo, draw_text, make_grid
from sound import SoundManager

# --------------------------------------------------
# 1. Configuracion de MediaPipe
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# --------------------------------------------------
# 2. Captura y deteccion en tiempo real
# --------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la camara")
    exit()

WIDTH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

window_name = "PushUp Bird"

frame_count = 0

FPS = 40
FRAME_TIME = 1.0 / FPS

# --------------------------------------------------
# 3. Interfaz y estados
# --------------------------------------------------
pygame.display.init()
pygame.display.set_caption(window_name)

pygame.display.set_icon(pygame.image.load("assets/icon.png"))

screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.SCALED | pygame.RESIZABLE)

def show_frame(frame):
    """Muestra un frame de OpenCV (BGR) en la ventana de pygame."""
    surface = pygame.image.frombuffer(
        np.ascontiguousarray(frame),
        (frame.shape[1], frame.shape[0]),
        "BGR"
    )
    screen.blit(surface, (0, 0))
    pygame.display.flip()

def handle_events():
    """
    Procesa los eventos de la ventana (hay que hacerlo cada frame o el
    sistema la marca como "no responde"). Devuelve False para salir.
    """
    global mouse_pos

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            return False

        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return False

        if event.type == pygame.MOUSEMOTION:
            mouse_pos = event.pos

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                mouse_pos = event.pos
                handle_click(*event.pos)
            elif event.button in (4, 5):
                mouse_pos = event.pos
                handle_scroll(*event.pos, 1 if event.button == 4 else -1)

    return True

current_cursor = None

def update_cursor(hovering):
    global current_cursor
    cursor = pygame.SYSTEM_CURSOR_HAND if hovering else pygame.SYSTEM_CURSOR_ARROW
    if cursor != current_cursor:
        pygame.mouse.set_cursor(cursor)
        current_cursor = cursor

# Modo debug
charged_jump = ChargedJump(full_charge_time=1.0)
debug_click_jump = False

MENU = 0
PLAYING = 1
STARTING = 2
GAME_OVER = 3
SETTINGS = 4
ESTATISTICS = 5

game_state = MENU
mouse_pos = (inf, inf)

# Puntuacion: tuberias superadas
score = 0

# Metricas de la partida
play_start_time = None
final_stats = {"score": 0, "repetitions": 0, "time": 0.0}

# Metricas de rehabilitacion
recorder = SessionRecorder(user=args.user)

def format_time(seconds):
    # segundos a minutos y segundos
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:04.1f}"

sound = SoundManager(music_volume=0.2, sfx_volume=0.8)

# fuente original de flappy bird
TITLE_FONT = cv2.FontFace("fonts/04B_19__.TTF")

#Botones
start_button = Button(
    WIDTH // 2 - 200,
    HEIGHT - (HEIGHT // 3) - 40,
    400,
    80,
    "EMPEZAR"
)
#==========================================
#                 SETTINGS
#==========================================

if ASSETS:
    settings_button = ClickableImage(
        "assets/configure.png",
        WIDTH - (WIDTH // 10) - 30,
        HEIGHT - (HEIGHT // 10) - 30,
        60,
        60
    )
else:
    settings_button = Button(
        WIDTH - (WIDTH // 10) - 130,
        HEIGHT - (HEIGHT // 10) - 30,
        160,
        60,
        "AJUSTES"
    )


N_SETTINGS = 6 if ASSETS else 5
button_pos, (bh, bw) = make_grid(HEIGHT // 10, WIDTH // 4, 80, WIDTH // 2, 3, N_SETTINGS)
#region Settings buttons
side_button = ToggleButton(["left", "right"],
    button_pos[0][1],
    button_pos[0][0],
    bw,
    bh,
    "left"
)
side_button.text = "Side: left"
skeleton_button = ToggleButton(["ON", "OFF"],
    button_pos[1][1],
    button_pos[1][0],
    bw,
    bh,
    "ON"
)
skeleton_button.text = "Skeleton: ON"

background_button = None

if ASSETS:
    background_button = ToggleButton(["ON", "OFF"],
        button_pos[2][1],
        button_pos[2][0],
        bw,
        bh,
        "ON"
    )
    background_button.text = "Fondo: ON"

settings = {
    "side": side_button.value,
    "show_skeleton": skeleton_button.value == "ON",
    # Fondo con parallax (siempre desactivado sin assets)
    "background": background_button is not None and background_button.value == "ON",
    # Ajustables con la rueda del raton
    "theta": 35,             # inclinacion maxima del cuerpo (grados)
    "gravity": 165,          # gravedad del pajaro (px/s^2)
    "spawn_interval": 2.0,   # segundos entre tuberias
}

SCROLL_SETTINGS = {
    "theta":          {"step": 1,    "min": 10,  "max": 60,  "label": "Theta: {}"},
    "gravity":        {"step": 5,    "min": 50,  "max": 360, "label": "Gravedad: {}"},
    "spawn_interval": {"step": 0.25, "min": 1.0, "max": 5.0, "label": "Tubos: {:.2f}s"},
}

def scroll_label(key):
    return SCROLL_SETTINGS[key]["label"].format(settings[key])

scroll_buttons = {
    key: Button(button_pos[i][1], button_pos[i][0], bw, bh, scroll_label(key))
    for i, key in enumerate(SCROLL_SETTINGS, start=N_SETTINGS - len(SCROLL_SETTINGS))
}
#endregion

def make_skeleton(side, enabled):
    # Esqueleto de la partida (y de la vista previa de ajustes)
    return Skeleton(
        (HEIGHT, WIDTH),
        joints=[f"{side}_elbow", f"{side}_body_alignment"],
        enabled=enabled
    )

def apply_settings():
    global skeleton, pushup_skeleton

    side = settings["side"]

    # El lado afecta a la deteccion y a los dos esqueletos
    gesture.side = side
    gesture.theta = settings["theta"]

    bird.gravity = settings["gravity"]
    pipes.spawn_interval = settings["spawn_interval"]

    skeleton = make_skeleton(side, settings["show_skeleton"])
    pushup_skeleton = PushUpSkeleton(
        (HEIGHT, WIDTH),
        side=side,
        enabled=True
    )

PREVIEW_VIDEOS = {
    "left": "videos/flexiones_left.mp4",
    "right": "videos/flexiones_right.mp4",
}

preview = None # LoopingVideo del lado actual (solo en SETTINGS)
preview_skeleton = None
preview_timestamp = 0

def open_preview():
    global preview, preview_skeleton

    close_preview()

    side = settings["side"]
    preview = LoopingVideo(PREVIEW_VIDEOS[side], size=(WIDTH, HEIGHT))
    preview_skeleton = make_skeleton(side, settings["show_skeleton"])

def close_preview():
    global preview

    if preview is not None:
        preview.release()
        preview = None

#==========================================
#==========================================

if ASSETS:
    back_button = ClickableImage(
        "assets/back-arrow.png",
        WIDTH // 2 - 30,
        HEIGHT - (HEIGHT // 10) - 30,
        85,
        85
    )
else:
    back_button = Button(
        WIDTH // 2 - 80,
        HEIGHT - (HEIGHT // 10) - 30,
        160,
        60,
        "VOLVER"
    )

stats_button = Button(
    WIDTH // 2 - 200,
    HEIGHT - (HEIGHT // 3) + 60, # 20 de separación con start
    400,
    80,
    "ESTADISTICAS"
)

#==========================================
#               ESTADISTICAS
#==========================================

stats_toggle = ToggleButton(
    PLOT_METRICS,
    WIDTH // 2 - 200,
    HEIGHT // 10 - 40,
    400,
    80,
    PLOT_METRICS[0]
)

stats_df = None
#buffer de graficas
plot_cache = {key : None for key in PLOT_METRICS}
#==========================================

STATE_BUTTONS = {
    MENU:        [start_button, settings_button, stats_button],
    SETTINGS:    [b for b in (back_button, side_button, skeleton_button,
                              background_button, *scroll_buttons.values())
                  if b is not None],
    GAME_OVER:   [back_button],
    ESTATISTICS: [back_button] #stats_toggle sólo si no stats_df.empty
}

def change_state(new_state):
    global game_state
    global score
    global play_start_time
    global stats_df
    global plot_cache

    # Al salir de ajustes, liberar el video de la vista previa
    if game_state == SETTINGS and new_state != SETTINGS and VIDEO:
        close_preview()

    if new_state == MENU:
        sound.play_menu_music()
        # Dia, atardecer o noche segun la hora (solo recarga si cambia)
        if background is not None:
            background.update_theme()
    elif new_state == STARTING:
        #RESETEAR
        bird.reset(WIDTH / 2, HEIGHT / 2)
        pipes.reset()
        gesture.reset()
        apply_settings()
        charged_jump.reset()
        score = 0
    elif new_state == PLAYING:
        sound.play_game_music()

        play_start_time = time.perf_counter()
        recorder.start(settings["side"], play_start_time)
    elif new_state == GAME_OVER:
        # Congelar las metricas en el momento de perder
        end_time = time.perf_counter()
        final_stats["score"] = score
        final_stats["repetitions"] = gesture.repetitions
        final_stats["time"] = end_time - play_start_time
        recorder.save(score, end_time, prefix="debug_" if DEBUG else "")
    elif new_state == SETTINGS:
        if VIDEO:
            open_preview()
    elif new_state == ESTATISTICS:
        plot_cache = dict.fromkeys(plot_cache, None)
        stats_df = load_sessions(DATA_DIR, prefix="debug_" if DEBUG else "")
        if not stats_df.empty and stats_toggle not in STATE_BUTTONS[ESTATISTICS]:
            STATE_BUTTONS[ESTATISTICS].append(stats_toggle)

    game_state = new_state

def handle_click(x, y):

    global debug_click_jump

    if game_state == PLAYING and DEBUG:
        debug_click_jump = True

    elif game_state == MENU:

        if start_button.contains(x, y):
            sound.play_sfx("click")
            change_state(STARTING)

            if DEBUG:
                # En debug no hace falta ponerse en plancha ni esperar la cuenta atras
                change_state(PLAYING)
        elif settings_button.contains(x, y):
            sound.play_sfx("click")
            change_state(SETTINGS)
        elif stats_button.contains(x, y):
            sound.play_sfx("click")
            change_state(ESTATISTICS)

    elif game_state == SETTINGS:
        if back_button.contains(x, y):
            sound.play_sfx("click")
            change_state(MENU)
        elif side_button.contains(x, y):
            sound.play_sfx("click")
            settings["side"] = side_button.toggle()
            side_button.text = f"Side: {side_button.value}"
            if VIDEO:
                # Cargar el video y el esqueleto del nuevo lado
                open_preview()

        elif skeleton_button.contains(x, y):
            sound.play_sfx("click")
            settings["show_skeleton"] = skeleton_button.toggle() == "ON"
            skeleton_button.text = f"Skeleton: {skeleton_button.value}"
            if VIDEO:
                # Mostrar u ocultar el esqueleto en la vista previa
                preview_skeleton.enabled = settings["show_skeleton"]

        elif background_button is not None and background_button.contains(x, y):
            sound.play_sfx("click")
            settings["background"] = background_button.toggle() == "ON"
            background_button.text = f"Fondo: {background_button.value}"

    elif game_state == GAME_OVER:
        if back_button.contains(x, y):
            sound.play_sfx("click")
            change_state(MENU)
    elif game_state == ESTATISTICS:
        if back_button.contains(x, y):
            sound.play_sfx("click")
            change_state(MENU)
        
        elif not stats_df.empty and stats_toggle.contains(x, y):
            sound.play_sfx("click")
            stats_toggle.toggle()

def handle_scroll(x, y, direction):

    if game_state != SETTINGS:
        return

    for key, button in scroll_buttons.items():

        if not button.contains(x, y):
            continue

        cfg = SCROLL_SETTINGS[key]
        value = settings[key] + direction * cfg["step"]
        value = round(min(cfg["max"], max(cfg["min"], value)), 2)

        settings[key] = value
        button.text = scroll_label(key)

with PoseLandmarker.create_from_options(options) as landmarker, \
     PoseLandmarker.create_from_options(options) as preview_landmarker:

    gesture = PushUpGestureController()

    bird = Bird(WIDTH / 2, HEIGHT / 2, sprites=BIRD_SPRITES if ASSETS else None)
    pipes = PipeManager(
        screen_width=WIDTH,
        screen_height=HEIGHT,
        spawn_interval=settings["spawn_interval"],
        gap_height=180,
        speed=250,
        sprite_path=PIPE_SPRITE if ASSETS else None
    )

    # Fondo con parallax (tema segun la hora)
    background = ParallaxBackground(WIDTH, HEIGHT) if ASSETS else None

    
    apply_settings()
    previous_time = time.perf_counter()

    fps, seconds_per_number = 50, 0.5
    frames_per_number = fps * seconds_per_number
    countdown = Countdown(fps=fps, seconds_per_number=seconds_per_number)
    countdown_frame = 0
    countdown_finished = False

    change_state(MENU)

    while True:

        loop_start = time.perf_counter()

        ret, frame = cap.read()

        if not ret:
            print("Error al capturar imagen")
            break

        # BGR -> RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Crear imagen compatible con MediaPipe
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Timestamp creciente en milisegundos
        timestamp_ms = frame_count * 33
        frame_count += 1

        if game_state == MENU:
            if settings["background"]:
                background.draw(frame)


            draw_text(
                frame,
                "PushUp Bird",
                (WIDTH // 2, HEIGHT // 4),
                scale=180,              
                font=TITLE_FONT,
                color=(0, 215, 255),
                border=10
            )

        elif game_state == STARTING:
            # Detectar postura
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            angles = {}

            # Calcular tiempo transcurrido
            current_time = time.perf_counter()

            dt = min(current_time - previous_time, 0.05)
            previous_time = current_time

            # Comprobar si se ha detectado alguna persona
            if result.pose_landmarks:

                landmarks = result.pose_landmarks[0]

                angles = get_all_angles(frame, landmarks)

                pushup_skeleton.update(landmarks, angles)
                pushup_skeleton.draw(frame)

                if gesture.check_posture(angles):
                    #EMPEZAR CUENTA ATRÁS
                    frame, countdown_finished = countdown.draw(
                                                frame, countdown_frame
                                            )
                    if not countdown_finished:

                        if (countdown_frame % frames_per_number == 0):
                            sound.play_sfx("countdown")
                        countdown_frame += 1
            
                    elif countdown_finished:
                        sound.play_sfx("go")
                        change_state(PLAYING)
                else:
                    countdown_frame = 0
                    countdown_finished = False
                    
        elif game_state == PLAYING:

            if settings["background"]:
                background.draw(frame)

            # Detectar postura
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            angles = {}

            # Calcular tiempo transcurrido
            current_time = time.perf_counter()

            dt = min(current_time - previous_time, 0.05)
            previous_time = current_time

            depth = None
            # Valores por defecto si en este frame no se detecta a nadie
            repetitions, state = gesture.repetitions, gesture.state

            # Encadenar la siguiente cancion cuando acabe la actual
            sound.update()

            # Comprobar si se ha detectado alguna persona
            if result.pose_landmarks:

                landmarks = result.pose_landmarks[0]

                skeleton.update(landmarks)
                skeleton.draw(frame)

                angles = get_all_angles(frame, landmarks)

                repetitions, state, depth = gesture.update(angles)

            # Metricas: angulos y estado del frame
            recorder.update(current_time, angles, gesture.state, depth)

            # Modo debug: saltar sin hacer flexiones
            if DEBUG:
                
                space_held = pygame.key.get_pressed()[pygame.K_SPACE]
                debug_depth = charged_jump.update(space_held, dt)

                if debug_click_jump:
                    debug_click_jump = False
                    debug_depth = DEBUG_CLICK_DEPTH

                # La flexion real tiene prioridad si coincide en el frame
                if depth is None:
                    depth = debug_depth

            if depth is not None:
                bird.jump(depth)

            # Actualizar física del pájaro
            bird.update(dt)

            # Actualizar tuberías
            pipes.update(dt)

            # Puntuar las tuberias superadas
            passed = pipes.count_passed(bird)

            if passed:
                score += passed
                sound.play_sfx("point")

            # Colisiones: suelo y tuberias
            if bird.collides_with_ground(HEIGHT) or any(
                p.collides_with(frame, bird) for p in pipes
            ):
                change_state(GAME_OVER)

            # Dibujar tuberías y pájaro
            pipes.draw(frame)
            bird.draw(frame)

            # Mostrar puntuacion (centrada en (WIDTH/2, HEIGHT/10))
            draw_text(
                frame,
                f"{score}",
                (WIDTH // 2, HEIGHT // 10),
                scale=3,
                thickness=3,
                border=10
            )

            # Mostrar repeticiones
            draw_text(
                frame,
                f"Repeticiones: {repetitions}",
                (20, HEIGHT // 2),
                color=(0, 0, 255),
                scale=0.7,
                thickness=2,
                border=2,
                anchor="bottomleft"
            )

            # Mostrar estado
            draw_text(
                frame,
                f"Estado: {state}",
                (20, HEIGHT // 2 - 40),
                color=(0, 255, 0),
                scale=0.7,
                thickness=2,
                border=2,
                anchor="bottomleft"
            )

            if DEBUG:
                # Barra de carga del salto (abajo a la izquierda)
                bar_x, bar_y, bar_w, bar_h = 20, HEIGHT - 60, 300, 30
                fill_w = int(bar_w * charged_jump.charge)

                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                              (0, 215, 255), -1)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                              (255, 255, 255), 2)

                draw_text(frame, "DEBUG: ESPACIO carga / CLICK salta",
                          (bar_x, bar_y - 10), scale=0.7, thickness=2,
                          border=2, anchor="bottomleft")

        elif game_state == GAME_OVER:

            if settings["background"]:
                background.draw(frame)

            countdown_frame = 0
            countdown_finished = False

            # Dibujar tuberías y pájaro
            pipes.draw(frame)
            bird.draw(frame)

            # Panel semitransparente detras de los resultados
            panel_w, panel_h = 520, 330
            px1 = (WIDTH - panel_w) // 2
            py1 = HEIGHT // 2 - panel_h // 2 - 40
            px2, py2 = px1 + panel_w, py1 + panel_h

            roi = frame[py1:py2, px1:px2]
            roi[:] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
            cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 255, 255), 2)

            draw_text(
                frame,
                "GAME OVER",
                (WIDTH // 2, py1 + 65),
                scale=80,
                font=TITLE_FONT,
                color=(0, 215, 255),
                border=6
            )

            stats_lines = [
                f"Puntuacion: {final_stats['score']}",
                f"Flexiones: {final_stats['repetitions']}",
                f"Tiempo: {format_time(final_stats['time'])}",
            ]

            for i, line in enumerate(stats_lines):
                draw_text(
                    frame,
                    line,
                    (WIDTH // 2, py1 + 160 + i * 60),
                    scale=1.2,
                    thickness=2,
                    border=4
                )

        elif game_state == SETTINGS:
            if VIDEO:
                preview_frame, is_new = preview.read()

                if preview_frame is not None:
                    frame = preview_frame

                    if is_new:
                        preview_timestamp += 33

                        preview_result = preview_landmarker.detect_for_video(
                            mp.Image(
                                image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            ),
                            preview_timestamp
                        )

                        if preview_result.pose_landmarks:
                            preview_landmarks = preview_result.pose_landmarks[0]
                            preview_skeleton.update(
                                preview_landmarks,
                                get_all_angles(frame, preview_landmarks)
                            )
                        else:
                            #no dibujar un esqueleto antiguo
                            preview_skeleton.update([])

                    preview_skeleton.draw(frame)
            else:
                if settings["background"]:
                    background.draw(frame)
                    
        elif game_state == ESTATISTICS:

            if settings["background"]:
                background.draw(frame)

            if stats_df.empty:
                draw_text(
                    frame,
                    "Aun no hay partidas guardadas",
                    (WIDTH // 2, HEIGHT // 2),
                    scale=1,
                    thickness=2,
                    border=4
                )
            else:
                metric = stats_toggle.value

                if plot_cache[metric] is None:
                    img = render_stats(args.user, stats_df, metric, (HEIGHT // 2, WIDTH // 2))
                    plot_cache[metric] = img

                draw_stats(plot_cache[metric], frame)
                
        for button in STATE_BUTTONS.get(game_state, []):
            button.update(mouse_pos)
            button.draw(frame)
        
        hovering = any(b.hovered for b in STATE_BUTTONS.get(game_state, []))

        update_cursor(hovering)
        
        show_frame(frame)

        # Esperar hasta completar el tiempo de un frame
        elapsed = time.perf_counter() - loop_start
        remaining = FRAME_TIME - elapsed

        if remaining > 0:
            time.sleep(remaining)

        # Raton, teclado y cierre de la ventana (ESC o la X)
        if not handle_events():
            break

cap.release()
close_preview()
sound.quit()
pygame.quit()