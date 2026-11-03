"""Entorno de simulación 2D (Etapa 3): arena cerrada con alimento y obstáculos.

Observación (10 valores): 8 sensores de distancia en abanico (0 = contacto, 1 = nada a la vista)
y 2 sensores de olor (izquierdo y derecho) que miden un gradiente emitido por el alimento.
Acciones discretas: 0 avanzar, 1 girar a la izquierda, 2 girar a la derecha.
Recompensa: +1 al alcanzar alimento, -0,5 por colisión y -0,001 por paso.
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class FlyArena2D(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, n_food: int = 1, n_obstacles: int = 3, max_steps: int = 400, n_rays: int = 8,
                 fov_deg: float = 140.0, ray_len: float = 0.35, speed: float = 0.015,
                 turn_deg: float = 15.0, render_mode: str | None = None):
        super().__init__()
        self.n_food, self.n_obstacles, self.max_steps = n_food, n_obstacles, max_steps
        self.n_rays, self.fov, self.ray_len = n_rays, math.radians(fov_deg), ray_len
        self.speed, self.turn = speed, math.radians(turn_deg)
        self.radius, self.food_radius = 0.02, 0.035
        self.render_mode = render_mode
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_rays + 2,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

    # ------------------------------------------------------------------ mundo
    def _free(self, p, margin):
        if not (margin <= p[0] <= 1 - margin and margin <= p[1] <= 1 - margin):
            return False
        return not any(x0 - margin <= p[0] <= x1 + margin and y0 - margin <= p[1] <= y1 + margin
                       for x0, y0, x1, y1 in self.obstacles)

    def _sample_free(self, margin):
        for _ in range(1000):
            p = self.np_random.uniform(0.05, 0.95, size=2)
            if self._free(p, margin):
                return p
        raise RuntimeError("No hay posiciones libres en la arena")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.obstacles = []
        for _ in range(self.n_obstacles):
            w, h = self.np_random.uniform(0.10, 0.22), self.np_random.uniform(0.05, 0.10)
            x, y = self.np_random.uniform(0.08, 0.92 - w), self.np_random.uniform(0.08, 0.92 - h)
            self.obstacles.append((x, y, x + w, y + h))
        self.pos = self._sample_free(0.05)
        self.heading = float(self.np_random.uniform(-math.pi, math.pi))
        self.food = [self._sample_free(0.05) for _ in range(self.n_food)]
        self.t, self.eaten, self.collisions = 0, 0, 0
        self.trail = [self.pos.copy()]
        return self._obs(), self._info()

    # ------------------------------------------------------------------ sensores
    def _ray(self, ang):
        d = np.array([math.cos(ang), math.sin(ang)])
        for k in range(1, 36):
            s = self.ray_len * k / 35
            if not self._free(self.pos + d * s, 0.0):
                return s / self.ray_len
        return 1.0

    def _odor(self, p):
        return float(sum(math.exp(-np.sum((p - f) ** 2) / (2 * 0.12 ** 2)) for f in self.food))

    def _obs(self):
        angs = self.heading + np.linspace(-self.fov / 2, self.fov / 2, self.n_rays)
        rays = [self._ray(a) for a in angs]
        off = 0.03
        left = self.pos + off * np.array([math.cos(self.heading + 0.8), math.sin(self.heading + 0.8)])
        right = self.pos + off * np.array([math.cos(self.heading - 0.8), math.sin(self.heading - 0.8)])
        return np.array(rays + [self._odor(left), self._odor(right)], dtype=np.float32).clip(0, 1)

    def _info(self):
        return {"eaten": self.eaten, "collisions": self.collisions, "t": self.t}

    # ------------------------------------------------------------------ dinámica
    def step(self, action):
        reward = -0.001
        if action == 1:
            self.heading += self.turn
        elif action == 2:
            self.heading -= self.turn
        nxt = self.pos + self.speed * np.array([math.cos(self.heading), math.sin(self.heading)])
        if self._free(nxt, self.radius):
            self.pos = nxt
        else:
            reward -= 0.5; self.collisions += 1
        for i, f in enumerate(self.food):
            if np.linalg.norm(self.pos - f) < self.food_radius + self.radius:
                reward += 1.0; self.eaten += 1
                self.food[i] = self._sample_free(0.05)
        self.t += 1
        self.trail.append(self.pos.copy())
        truncated = self.t >= self.max_steps
        return self._obs(), reward, False, truncated, self._info()

    # ------------------------------------------------------------------ visualización
    def render(self, size: int = 360):
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (size, size), (250, 250, 250)); d = ImageDraw.Draw(img)
        S = lambda p: (p[0] * size, (1 - p[1]) * size)
        d.rectangle([2, 2, size - 3, size - 3], outline=(130, 136, 145), width=5)
        for x0, y0, x1, y1 in self.obstacles:
            d.rounded_rectangle([x0 * size, (1 - y1) * size, x1 * size, (1 - y0) * size], 6, fill=(138, 143, 152))
        for f in self.food:
            cx, cy = S(f); r = self.food_radius * size
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(242, 120, 48))
        if len(self.trail) > 1:
            d.line([S(p) for p in self.trail], fill=(170, 195, 235), width=2)
        angs = self.heading + np.linspace(-self.fov / 2, self.fov / 2, self.n_rays)
        for a in angs:
            e = self.pos + self.ray_len * max(self._ray(a) - 1 / 35, 0) * np.array([math.cos(a), math.sin(a)])
            d.line([S(self.pos), S(e)], fill=(40, 120, 220), width=1)
        cx, cy = S(self.pos); r = self.radius * size * 1.4
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(30, 110, 220))
        return np.array(img)
