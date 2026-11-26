import random
from pathlib import Path

import pygame

SOUNDS_DIR = Path(__file__).parent / "sounds"
SONGS_DIR = SOUNDS_DIR / "songs"
SFX_DIR = SOUNDS_DIR / "sfx"

MENU_SONG = SONGS_DIR / "menu.wav"


class SoundManager:
    """
    Gestiona la musica de fondo y los efectos de sonido.

    - Musica: pygame.mixer.music (se reproduce en streaming desde disco,
      solo una pista a la vez; adecuado para canciones largas).
    - Efectos: pygame.mixer.Sound (se cargan en memoria y se pueden
      solapar entre si y con la musica).
    """

    def __init__(self, music_volume=0.167, sfx_volume=0.4):

        pygame.mixer.init()

        self.music_volume = music_volume
        self.sfx_volume = sfx_volume

        # Canciones de juego: todas las de la carpeta salvo la del menu
        self.game_songs = [
            song for song in sorted(SONGS_DIR.glob("*.wav"))
            if song != MENU_SONG
        ]

        # Efectos: sfx_point.wav -> "point"
        self.sfx = {}
        for path in SFX_DIR.glob("sfx_*.wav"):
            sound = pygame.mixer.Sound(str(path))
            sound.set_volume(sfx_volume)
            self.sfx[path.stem.removeprefix("sfx_")] = sound

        self.current_song = None
        # Indica si al acabar una cancion hay que poner otra de juego
        self.playlist_active = False

    # --------------------------------
    # Musica
    # --------------------------------

    def _play_song(self, song, loops):

        pygame.mixer.music.load(str(song))
        pygame.mixer.music.set_volume(self.music_volume)
        pygame.mixer.music.play(loops=loops)

        self.current_song = song

    def play_menu_music(self):

        self.playlist_active = False

        # No reiniciar la cancion si ya esta sonando (p. ej. SETTINGS -> MENU)
        if self.current_song == MENU_SONG and pygame.mixer.music.get_busy():
            return

        self._play_song(MENU_SONG, loops=-1)

    def play_game_music(self):

        if not self.game_songs:
            return

        self.playlist_active = True
        self._play_next_game_song()

    def _play_next_game_song(self):

        # Elegir una cancion al azar, evitando repetir la anterior si hay varias
        options = [s for s in self.game_songs if s != self.current_song]
        song = random.choice(options or self.game_songs)

        self._play_song(song, loops=0)

    def stop_music(self, fade_ms=0):

        self.playlist_active = False
        self.current_song = None

        if fade_ms > 0:
            pygame.mixer.music.fadeout(fade_ms)
        else:
            pygame.mixer.music.stop()

    def update(self):
        """Llamar una vez por frame: encadena la siguiente cancion de juego."""

        if self.playlist_active and not pygame.mixer.music.get_busy():
            self._play_next_game_song()

    # --------------------------------
    # Efectos
    # --------------------------------

    def play_sfx(self, name):

        sound = self.sfx.get(name)

        if sound is not None:
            sound.play()

    def quit(self):
        pygame.mixer.quit()
