def calculate_pushup_depth(
    min_angle,
    top_angle=160,
    bottom_angle=80
):
    if min_angle is None:
        return None

    depth = (
        (top_angle - min_angle) /
        (top_angle - bottom_angle)
    )

    return max(0.0, min(1.0, depth))

class PushUpGestureController:

    def __init__(self, side="left", stable_frames=10, start_frames = 10):
        self.repetitions = 0
        # Estado inicial
        self.state = "WAITING"
        # Numero de frames necesarios para iniciar el juego
        self.start_stable_frames = start_frames
        # Numero de frames necesarios para activar el ejercicio
        self.stable_frames = stable_frames
        # Frames consecutivos con postura correcta
        self.valid_frames = 0
        self.side = side
        # Inclinacion maxima del cuerpo respecto a la horizontal (grados)
        # para considerar que esta en plancha. Se ajusta desde SETTINGS.
        self.theta = 35

        # Menor angulo alcanzado durante la flexion
        self.min_angle = None
        # Referencias para detectar las fases
        self.top_threshold = 155
        self.bottom_threshold = 145

    def _is_plank(self, angles):
        
        elbow = angles.get(f"{self.side}_elbow")
        body = angles.get(f"{self.side}_body_alignment")
        theta = angles.get(f"{self.side}_body_inclination")

        angles_valid = (
                            elbow > 150 and
                            body > 160 and
                            theta < self.theta
                        )

        return angles_valid

    def check_posture(self, angles):

        elbow = angles.get(f"{self.side}_elbow")
        body = angles.get(f"{self.side}_body_alignment")

        # Si no tenemos los datos necesarios
        if elbow is None or body is None:

            self.state = "WAITING"
            self.valid_frames = 0

            return False

        # Comprobar postura inicial
        position_valid = self._is_plank(angles)

        if self.state == "WAITING":

            if position_valid:

                self.valid_frames += 1

                if self.valid_frames >= self.start_stable_frames:
                    return True
            else:
                self.valid_frames = 0

        return False

    def update(self, angles):

        elbow = angles.get(f"{self.side}_elbow")
        body = angles.get(f"{self.side}_body_alignment")
        theta = angles.get(f"{self.side}_body_inclination")
        depth = None

        # Si no tenemos los datos necesarios
        if elbow is None or body is None or theta is None:

            self.state = "WAITING"
            self.valid_frames = 0
            self.min_angle = None

            return self.repetitions, self.state, depth

        # Comprobar postura inicial
        position_valid = self._is_plank(angles)

        # --------------------------------
        # Estado WAITING
        # --------------------------------

        if self.state == "WAITING":

            if position_valid:

                self.valid_frames += 1

                if self.valid_frames >= self.stable_frames:

                    self.state = "UP"

            else:
                self.valid_frames = 0

        # --------------------------------
        # Estados UP y DOWN
        # --------------------------------

        else:

            # Si perdemos la alineacion corporal,
            # cancelamos la repeticion en curso.
            if body <= 160 and theta < 50:

                self.state = "WAITING"
                self.valid_frames = 0
                self.min_angle = None

            elif self.state == "UP":

                if elbow < self.bottom_threshold:
                    self.state = "DOWN"
                    self.min_angle = elbow

            elif self.state == "DOWN":

                self.min_angle = min(self.min_angle, elbow)

                if elbow > 160:

                    depth = calculate_pushup_depth(self.min_angle)

                    self.repetitions += 1
                    self.state = "UP"
                    self.min_angle = None

        return self.repetitions, self.state, depth

    def reset(self):
        self.state = "WAITING"
        self.repetitions = 0
        self.valid_frames = 0
        self.min_angle = None
