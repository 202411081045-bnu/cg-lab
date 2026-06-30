import numpy as np
import taichi as ti


WIDTH = 700
HEIGHT = 700


def make_canvas(width=512, height=512, color=(248, 250, 252)):
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = np.array(color, dtype=np.uint8)
    return canvas


def draw_point(canvas, point, color=(255, 80, 80), radius=4):
    h, w = canvas.shape[:2]
    x = int(np.clip(point[0], 0, w - 1))
    y = int(np.clip(point[1], 0, h - 1))
    x0, x1 = max(0, x - radius), min(w - 1, x + radius)
    y0, y1 = max(0, y - radius), min(h - 1, y + radius)
    yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
    canvas[y0 : y1 + 1, x0 : x1 + 1][mask] = np.array(color, dtype=np.uint8)


def draw_line(canvas, p0, p1, color=(20, 30, 50), width=1):
    x0, y0 = p0
    x1, y1 = p1
    steps = int(max(abs(x1 - x0), abs(y1 - y0), 1))
    for i in range(steps + 1):
        t = i / steps
        draw_point(canvas, (x0 * (1 - t) + x1 * t, y0 * (1 - t) + y1 * t), color=color, radius=width)


def de_casteljau(points, t):
    levels = [np.asarray(points, dtype=np.float32)]
    while len(levels[-1]) > 1:
        current = levels[-1]
        levels.append((1.0 - t) * current[:-1] + t * current[1:])
    return levels


def sample_bezier(points, count=240):
    if len(points) < 2:
        return []
    return [de_casteljau(points, i / (count - 1))[-1][0] for i in range(count)]


def render(points, t):
    canvas = make_canvas(WIDTH, HEIGHT, color=(244, 247, 251))
    if len(points) >= 2:
        for a, b in zip(points[:-1], points[1:]):
            draw_line(canvas, a, b, color=(148, 163, 184), width=1)
        curve = sample_bezier(points)
        for a, b in zip(curve[:-1], curve[1:]):
            draw_line(canvas, a, b, color=(24, 112, 220), width=2)

        levels = de_casteljau(points, t)
        level_colors = [(249, 115, 22), (16, 185, 129), (139, 92, 246), (239, 68, 68)]
        for depth, level in enumerate(levels[1:]):
            color = level_colors[(depth + 1) % len(level_colors)]
            for a, b in zip(level[:-1], level[1:]):
                draw_line(canvas, a, b, color=color, width=1)
            for p in level:
                draw_point(canvas, p, color=color, radius=4)
        draw_point(canvas, levels[-1][0], color=(220, 38, 38), radius=7)

    for p in points:
        draw_point(canvas, p, color=(15, 23, 42), radius=5)
    return canvas


def main():
    ti.init(arch=ti.cpu)
    gui = ti.GUI("Work3: Bezier Curve", res=(WIDTH, HEIGHT))
    points = []
    time = 0.0
    print("Left click: add control point | C: clear | ESC: exit")

    while gui.running:
        for event in gui.get_events(ti.GUI.PRESS):
            if event.key == ti.GUI.ESCAPE:
                gui.running = False
            elif event.key == "c":
                points.clear()
            elif event.key == ti.GUI.LMB:
                x, y = gui.get_cursor_pos()
                points.append(np.array([x * WIDTH, (1.0 - y) * HEIGHT], dtype=np.float32))

        time = (time + 0.01) % 1.0
        frame = render(points, time)
        gui.set_image(frame.astype(np.float32) / 255.0)
        gui.show()


if __name__ == "__main__":
    main()
