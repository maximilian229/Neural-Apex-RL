import numpy as np
from core.track_extractor import TrackData


class RaceTrackEnv:
    NUM_RAYS = 11
    MAX_RAY_DIST = 220.0
    RAY_ANGLES = np.linspace(-np.pi / 2, np.pi / 2, NUM_RAYS, dtype=np.float32)

    def __init__(self, track: TrackData, max_steps: int = 1800):
        self.track = track
        self.max_steps = max_steps
        self.num_waypoints = len(track.centerline)

        next_wp = np.roll(track.centerline, -1, axis=0)
        vecs = next_wp - track.centerline
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        self.tangents = (vecs / norms).astype(np.float32)

        self.ray_steps = np.arange(2.0, self.MAX_RAY_DIST, 3.0, dtype=np.float32)
        self.reset()

    def set_track(self, track: TrackData):
        self.track = track
        self.num_waypoints = len(track.centerline)
        next_wp = np.roll(track.centerline, -1, axis=0)
        vecs = next_wp - track.centerline
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        self.tangents = (vecs / norms).astype(np.float32)
        self.reset()

    def reset(self) -> np.ndarray:
        self.x, self.y = self.track.start_pos
        self.heading = self.track.start_angle
        self.vx = 0.0
        self.vy = 0.0
        self.angular_vel = 0.0
        self.prev_steer = 0.0

        self.steps = 0
        self.current_wp = 0
        self.total_progress = 0
        self.l        self.l        self.l        self.l        self          self.l        self.l        selff,        self.l        self.l        self.l        self.l       -1.0        self.l        self.l        self.l        self.1.0)        self.l        self.l        self.l        self.l        self          se drag = 0.022
        lateral_grip = 0.24

        self.vx += pedal * accel - drag * self.vx
        self.vx = float(np.clip(self.vx, 0.0, max_sp        self.vx = float(np.clip(self.vx, 0.0, max_sp 0.0, 1.2)
        target_ang_vel = steer * 0.085 * speed_factor
        self.angular_vel = 0.65 * self.angular_v        self.angular_vel = 0.65 * self.angular_v       .heading + self.angular_vel) % (2 * np.pi)

        centrifugal = self.vx * self.angular_vel * 0.85
        self.vy = (self.vy + centrifugal) * (1.0 - lateral_grip)

                           .heading)
        sin_h = np.sin(self.heading)
        self.x += self.vx * cos_h - self.vy * sin_h
        self.y +=        self.y +=        selfcos_h

        self.steps += 1
        self.lap_steps += 1

        ix, iy = int(round(self.x)), int(round(self.y))
        crashed = (
            ix < 0
            or ix >= self.track.width
            or iy < 0
            or iy >= self.track.height
            or self.track.mask[iy, ix] == 0
        )

        if crashed:
            obs = self._get_obs()
            return obs, -10.0, True, {"crashed": True, "lap_time": self.best_lap_steps, "progress": self.total_progress}

        dists = np.sum((self.track.centerline - np.array([self.x, self.y], dtype=np.float32)) ** 2, axis=1)
        nearest_wp = int(np.argmin(dists))

        delta_wp = (nearest_wp - self.current_wp) % self.num_waypoints
        if delta_wp > self.num_waypoints // 2:
            delta_wp -= self.num_waypoints

        reward = -0.02
        lap_completed = False

        if delta_wp > 0:
                                                                                                  lf                                                  _wp < self.num_waypoints * 0.2:
                lap_completed = True
                if self.best_lap_steps is N                steps < self.best_lap_steps:
                    self.best_lap_steps = self.lap_ste                    self.best_lap_s                        self.best_lap_steps = self.current_               

                                   f.                                   f.                                   f.                                   f.               reward -= 0.01 * abs(steer - self.prev_steer)
        self.prev_steer = steer

        done = self.steps        done = self.steps        done = st_obs()
        info = {
            "crashed": False,
            "lap_completed": lap_completed,
            "lap_time"            "lap_time"            "lap_tiess": self.total_progress,
            "speed": self.vx,
            "speed": seee            "speed": seee            "speed": seee            "speed": seee            "speed": seee            "speed": seee            "speed": seee            "speed": seeeS
        cos_a = np.cos(angles)[:, None]
        sin_a = np.sin(angles)[:, None]

        xs = np.round(self.x + cos_a * self.ray_s        xs = np.round(self.x + cos_a * self.ray_s        xs = np.round(self.x + cos_a * self.ray_s        xs = np.round(self.x + cos_a * self.ray_s        xs = .track.width) | (ys < 0) | (ys >= self.track.height)
        xs_clamped = np.clip(xs, 0, self.track.width - 1)
        ys_clamped = np.clip(ys, 0, self.track.height - 1)

        hits = out_of_bounds | (self.track.mask[ys_clamped, xs_clamped] == 0        hits = out_of_bounds | (self.track.mask[ys_clamped, xs_clamped] ax        hits =         dists = np.where(any_hit        hits = out_of_bounds | (self.trac_RA        hits = out_of_bounds | (self.track.mask[ys_clamped, xs_clamped] == 0        hitsself) -> np.ndarray:
        lidar = self._cast_lidar()
        telemetry = np.array(
            [
                self.vx / 11.5,
                self.vy / 5.0,
                self.angular_vel / 0.1,
                self.prev_steer                self.prev_steer    np.fl                self.prev_steer      ncatenate([lidar, telemetry], axis=0)
