import numpy as np
from core.track_extractor import TrackData

class RaceTrackEnv:
    """
    2D Go-Kart physics environment:
    - Direct 1:1 steering response & high mechanical grip
    - Punchy 2-stroke / Rotax-style corner exit acceleration
    - Tighter 150px LiDAR range suited for narrow technical kart circuits
    """
    NUM_RAYS = 11
    MAX_RAY_DIST = 150.0
    RAY_ANGLES = np.linspace(-np.pi / 2, np.pi / 2, NUM_RAYS, dtype=np.float32)

    def __init__(self, track: TrackData, max_steps: int = 2200):
        self.track = track
        self.max_steps = max_steps
        self.num_waypoints = len(track.centerline)
        next_wp = np.roll(track.centerline, -1, axis=0)
        vecs = next_wp - track.centerline
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        self.tangents = (vecs / norms).astype(np.float32)
        self.ray_steps = np.arange(2.0, self.MAX_RAY_DIST, 2.5, dtype=np.float32)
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
        self.lap_steps = 0
        self.best_lap_steps = None
        return self._get_obs()

    def step(self, action: np.ndarray):
        steer = float(np.clip(action[0], -1.0, 1.0))
        pedal = float(np.clip(action[1], -1.0, 1.0))

        # Go-Kart Physics: high grip, quick throttle snap, sharp turn-in, tight turning radius
        max_speed = 9.2
        accel = 0.55 if pedal >= 0 else 0.78
        drag = 0.028
        lateral_grip = 0.42  # high kart tire grip, breaks loose only on aggressive hairpin entry

        self.vx += pedal * accel - drag * self.vx
        self.vx = float(np.clip(self.vx, 1.8, max_speed))

        # Direct 1:1 kart steering (minimal steering lag, tight hairpin rotation)
        speed_factor = np.clip(self.vx / 2.2, 0.0, 1.15)
        target_ang_vel = steer * 0.125 * speed_factor
        self.angular_vel = 0.35 * self.angular_vel + 0.65 * target_ang_vel
        self.heading = (self.heading + self.angular_vel) % (2 * np.pi)

        # Rigid rear-axle hop / slight kart slide at peak lateral G
        centrifugal = self.vx * self.angular_vel * 0.65
        self.vy = (self.vy + centrifugal) * (1.0 - lateral_grip)

        cos_h = np.cos(self.heading)
        sin_h = np.sin(self.heading)
        self.x += self.vx * cos_h - self.vy * sin_h
        self.y += self.vx * sin_h + self.vy * cos_h

        self.steps += 1
        self.lap_steps += 1

        ix, iy = int(round(self.x)), int(round(self.y))
        crashed = (
            ix < 0 or ix >= self.track.width or iy < 0 or iy >= self.track.height
            or self.track.mask[iy, ix] == 0
        )
        if crashed:
            return self._get_obs(), -10.0, True, {"crashed": True, "lap_time": self.best_lap_steps, "progress": self.total_progress}

        win_idx = (np.arange(-5, 18) + self.current_wp) % self.num_waypoints
        dists = np.sum((self.track.centerline[win_idx] - np.array([self.x, self.y], dtype=np.float32)) ** 2, axis=1)
        nearest_wp = int(win_idx[np.argmin(dists)])
        delta_wp = (nearest_wp - self.current_wp) % self.num_waypoints
        if delta_wp > self.num_waypoints // 2:
            delta_wp -= self.num_waypoints

        reward = -0.02
        lap_completed = False
        if delta_wp > 0:
            self.total_progress += delta_wp
            reward += 0.6 * delta_wp
            if self.current_wp > self.num_waypoints * 0.85 and nearest_wp < self.num_waypoints * 0.15 and self.total_progress >= self.num_waypoints * 0.90:
                lap_completed = True
                if self.best_lap_steps is None or self.lap_steps < self.best_lap_steps:
                    self.best_lap_steps = self.lap_steps
                reward += 20.0
                self.lap_steps = 0
            self.current_wp = nearest_wp

        tangent = self.tangents[self.current_wp]
        alignment = cos_h * tangent[0] + sin_h * tangent[1]
        reward += 0.045 * self.vx * alignment
        reward -= 0.01 * abs(steer - self.prev_steer)
        self.prev_steer = steer

        done = self.steps >= self.max_steps
        return self._get_obs(), float(reward), done, {
            "crashed": False, "lap_completed": lap_completed,
            "lap_time": self.best_lap_steps, "progress": self.total_progress,
            "speed": self.vx, "steer": steer, "pedal": pedal,
        }

    def _cast_lidar(self) -> np.ndarray:
        angles = self.heading + self.RAY_ANGLES
        cos_a = np.cos(angles)[:, None]
        sin_a = np.sin(angles)[:, None]
        xs = np.round(self.x + cos_a * self.ray_steps[None, :]).astype(np.int32)
        ys = np.round(self.y + sin_a * self.ray_steps[None, :]).astype(np.int32)
        out_of_bounds = (xs < 0) | (xs >= self.track.width) | (ys < 0) | (ys >= self.track.height)
        xs_c = np.clip(xs, 0, self.track.width - 1)
        ys_c = np.clip(ys, 0, self.track.height - 1)
        hits = out_of_bounds | (self.track.mask[ys_c, xs_c] == 0)
        any_hit = np.any(hits, axis=1)
        first_hit_idx = np.argmax(hits, axis=1)
        dists = np.where(any_hit, self.ray_steps[first_hit_idx], self.MAX_RAY_DIST)
        return (dists / self.MAX_RAY_DIST).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        lidar = self._cast_lidar()
        telemetry = np.array([self.vx / 9.2, self.vy / 4.0, self.angular_vel / 0.14, self.prev_steer], dtype=np.float32)
        return np.concatenate([lidar, telemetry], axis=0)
