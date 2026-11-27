# PushUp Bird

Juego tipo *flappy bird* controlado con flexiones. La webcam detecta la postura con MediaPipe y cada flexión completada hace saltar al pájaro: cuanto más profunda es la flexión, más alto salta.

Además del juego, cada partida registra métricas de ejecución (rango de movimiento, tempo, fatiga, estabilidad…) pensadas para seguir la evolución en rehabilitación física y estimación de fragilidad. Se pueden consultar en la pantalla de estadísticas.

## Requisitos

- Python 3.11
- Una webcam
- Las dependencias de `requirements.txt` (MediaPipe, OpenCV, pygame, pandas, matplotlib…)

## Instalación

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Python 3.11

Las librerias pueden dar problemas con las versiones más recientes de Python, puedes descargar las versiones compatibles manualmente (si existen). Para usar el requirements.txt
puedes instalar Python 3.11 con `py`:

```bash
py install 3.11

py -3.11 -m venv .venv
```

### Vídeos de ejemplo (opcionales)

La pantalla de ajustes muestra un vídeo de ejemplo de la flexión, para cada lado, con el esqueleto detectado encima. Los vídeos ocupan unos 50 MB cada uno, así que no están incluidos en el repositorio.

Si los quieres, descárgalos de (https://drive.google.com/file/d/1QM1vYZ4xC1b7CGRp8cSCseyz3MZCmEtX/view?usp=sharing) y colócalos así:

```
videos/
├── flexiones_left.mp4
└── flexiones_right.mp4
```

Si no los descargas, ejecuta el juego con `--no-video` (ver abajo). Todo funciona igual, salvo que en ajustes no se muestra la vista previa.

## Ejecución

```bash
python main.py [opciones]
```

| Opción | Descripción |
|---|---|
| `--no-video` | Ejecuta el juego sin los vídeos de ejemplo; desactiva la vista previa de ajustes. |
| `--no-assets` | Ejecuta el juego sin la carpeta `assets/` (ver [Sin assets](#sin-assets)). |
| `--user NOMBRE` | Usuario con el que se guardan y se muestran las métricas. Por defecto, `default`. |
| `--debug` | Permite jugar sin hacer flexiones (ver [Modo debug](#modo-debug)). |

Ejemplos:

```bash
python main.py --user maria
python main.py --no-video --debug
python main.py --no-video --no-assets
```

`ESC` o cerrar la ventana sale del juego.

### Sin assets

Con `--no-assets` el juego no lee nada de `assets/`:

- Los iconos de ajustes y de volver pasan a ser botones de texto (**AJUSTES** y **VOLVER**).
- El pájaro se dibuja como un círculo amarillo y las tuberías como rectángulos verdes.
- No hay fondo con parallax: se ve la cámara, y el botón **Fondo** desaparece de ajustes.

Sigue haciendo falta la fuente de `fonts/`, los sonidos de `sounds/` y `icon.png`.

## Cómo se juega

1. Coloca la cámara **de lado**, a la altura del suelo, de forma que se vea el cuerpo entero.
2. En **Ajustes**, elige el lado del cuerpo que ve la cámara (`left` / `right`).
3. Pulsa **EMPEZAR** y ponte en posición de plancha con los brazos extendidos. Cuando la postura se mantiene estable, empieza la cuenta atrás.
4. Cada flexión completa (bajar y volver a extender los brazos) hace saltar al pájaro. La altura del salto depende de lo profunda que sea la flexión.
5. Pasa entre las tuberías para sumar puntos. La partida acaba al chocar con una tubería o con el suelo.

Si pierdes la plancha (cadera hundida o cuerpo demasiado inclinado), la repetición en curso no cuenta hasta que recuperes la postura.

Al terminar, la pantalla de **GAME OVER** muestra la puntuación, las flexiones y el tiempo de juego.

### Fondo

Detrás del juego y de los menús se dibuja una ciudad con *parallax*: cinco capas (cielo, edificios lejanos, edificios cercanos, arbustos y valla) que se desplazan a distinta velocidad, más rápido cuanto más cerca están. El tema se elige según la hora del ordenador:

| Hora | Tema |
|---|---|
| 08:00 – 18:00 | Día |
| 06:00 – 08:00 y 18:00 – 21:00 | Atardecer |
| 21:00 – 06:00 | Noche |

El tema se comprueba cada vez que se vuelve al menú. El fondo tapa la imagen de la cámara en pantalla, pero la detección de la postura sigue usando la imagen de la cámara. Se puede desactivar en **Ajustes → Fondo**. En ajustes, si están los vídeos de ejemplo, se muestra el vídeo en lugar del fondo.

## Ajustes

Los botones de lado, esqueleto y fondo cambian con un click. Los demás se ajustan con la **rueda del ratón** encima del botón. El fondo cambia al momento; el resto se aplica al empezar la siguiente partida.

| Ajuste | Control | Rango | Descripción |
|---|---|---|---|
| Side | Click | `left` / `right` | Lado del cuerpo que ve la cámara. |
| Skeleton | Click | `ON` / `OFF` | Dibujar el esqueleto durante la partida. |
| Fondo | Click | `ON` / `OFF` | Mostrar el fondo con parallax. No aparece con `--no-assets`. |
| Theta | Rueda (±1) | 10 – 60 | Inclinación máxima del cuerpo, en grados, respecto a la horizontal para considerar que estás en plancha. |
| Gravedad | Rueda (±5) | 50 – 360 | Gravedad del pájaro. Más alta = cae más rápido. |
| Tubos | Rueda (±0,25 s) | 1 – 5 s | Tiempo entre tuberías. Más bajo = más difícil. |

## Estadísticas

Al acabar cada partida se añaden filas a dos ficheros CSV en `data/`:

- **`sessions.csv`**: una fila por partida, con su resumen. Es lo que se representa en la pantalla de estadísticas.
- **`reps.csv`**: una fila por flexión. Se une con `sessions.csv` por `session_id`.

En la pantalla de **ESTADÍSTICAS**, el botón superior cambia la métrica representada y la gráfica muestra su evolución en las sesiones del usuario indicado con `--user`.

### Métricas por sesión

| Columna | Significado |
|---|---|
| `duracion_s`, `score`, `repeticiones` | Datos de la partida. |
| `reps_por_min` | Ritmo de flexiones. |
| `rom_medio` | Rango de movimiento medio del codo (grados entre arriba y abajo). |
| `profundidad_media` | Profundidad media de la flexión (0–1). |
| `alineacion_media` | Ángulo medio hombro–cadera–tobillo durante el movimiento (180 = cuerpo recto). |
| `pct_reps_correctas` | % de flexiones en las que el cuerpo no baja de 165°. |
| `tempo_bajada_medio`, `tempo_subida_medio` | Duración media, en segundos, de cada fase. |
| `velocidad_subida_media` | Velocidad media de extensión del codo (°/s). Es un indicador de potencia. |
| `indice_fatiga` | Cambio relativo de la velocidad de subida entre el primer y el último tercio de la partida. Negativo = más lento al final. Necesita al menos 6 flexiones. |
| `cv_duracion`, `cv_profundidad` | Coeficiente de variación: lo regular que es la ejecución. |
| `perdidas_postura` | Veces que se rompe la plancha. |
| `reps_antes_primera_perdida` | Flexiones hechas antes de perder la postura por primera vez. |
| `pct_tiempo_en_plancha` | % del tiempo de partida en plancha válida. |

> Son indicadores para seguir la evolución de una misma persona, no medidas clínicas validadas. Los ángulos se miden en 2D, así que conviene mantener la cámara en la misma posición entre sesiones.

## Modo debug

Con `--debug`:

- **EMPEZAR** salta directamente a la partida, sin comprobar la postura ni hacer la cuenta atrás.
- **Mantener ESPACIO** carga el salto (barra abajo a la izquierda) y **soltarlo** salta con esa fuerza.
- **Click izquierdo** salta con fuerza media.
- Si haces una flexión real, tiene prioridad.
- Las métricas se guardan en `data/debug_sessions.csv` y `data/debug_reps.csv`, para no mezclarlas con datos reales.

## Estructura del proyecto

```
main.py                    Bucle principal, estados (menú, partida, ajustes, estadísticas…) y eventos
exercise.py                PushUpGestureController: detección de postura y conteo de flexiones
geometry.py                Cálculo de ángulos y dibujo del esqueleto (Skeleton, PushUpSkeleton)
game.py                    Pájaro animado, tuberías, colisiones, fondo con parallax y salto cargado del modo debug
interfaz.py                Texto con borde, botones, imágenes con transparencia, cuadrícula de botones, vídeo en bucle y cuenta atrás
metrics.py                 Registro de métricas, CSV y gráficas de progresión
sound.py                   Música y efectos de sonido
pose_landmarker_lite.task  Modelo de MediaPipe Pose
assets/                    Iconos, sprites del pájaro y la tubería, y capas del fondo (opcional con --no-assets)
fonts/  sounds/            Fuente del título y los botones, música y efectos
videos/                    Vídeos de ejemplo de la pantalla de ajustes (opcionales)
data/                      CSV de métricas (se crea al jugar)
```

## Créditos

- Detección de postura: [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).
- Fuente del título y los botones: *04b_19*(https://www.dafont.com/04b-19.font).
- Fondo de ciudad con parallax: *City Background Parallax - Waters.Create*(https://waterscreate.itch.io/city-background-parallax?download).
- Música de partida: *Krayzius & Brainstorm – Virtual Boy* (8-bit, sin copyright).
