import numpy as np


class BaseObstacle:
    def apply_to_grid(self, grid, nx, ny):
        raise NotImplementedError


class CircleObstacle(BaseObstacle):
    def __init__(self, x, y, radius):
        self.x = x
        self.y = y
        self.radius = radius

    def apply_to_grid(self, grid, nx, ny):
        y, x = np.ogrid[:ny, :nx]
        dist_from_center = np.sqrt((x - self.x)**2 + (y - self.y)**2)
        grid[dist_from_center <= self.radius] = 1


class RectangleObstacle(BaseObstacle):
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def apply_to_grid(self, grid, nx, ny):
        y_grid, x_grid = np.ogrid[:ny, :nx]
        mask = (x_grid >= self.x) & (x_grid <= self.x + self.width) & \
               (y_grid >= self.y) & (y_grid <= self.y + self.height)
        grid[mask] = 1
