"""
renderer3d.py — OpenGL 3D window (runs in main thread)
"""
import time, math
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, QUIT, KEYDOWN, K_ESCAPE
from OpenGL.GL import *
from OpenGL.GLU import *

from .config  import (WIN_W, WIN_H, TARGET_FPS,
                      state_lock, sensor_state, LABEL_DISPLAY)
from .sensor  import sensor_classify, get_dimensions


# ── Primitive drawers ─────────────────────────────────────────────────────────
def draw_sphere(radius, slices=32, stacks=32):
    q = gluNewQuadric(); gluQuadricNormals(q, GLU_SMOOTH)
    gluSphere(q, radius, slices, stacks); gluDeleteQuadric(q)


def draw_cylinder(radius, height, slices=32):
    q = gluNewQuadric(); gluQuadricNormals(q, GLU_SMOOTH)
    glTranslatef(0, -height/2, 0); glRotatef(-90, 1, 0, 0)
    gluCylinder(q, radius, radius, height, slices, 1)
    gluDisk(q, 0, radius, slices, 1)
    glTranslatef(0, 0, height); gluDisk(q, 0, radius, slices, 1)
    gluDeleteQuadric(q)


def draw_box(w, h, d):
    hw, hh, hd = w/2, h/2, d/2
    glBegin(GL_QUADS)
    glNormal3f( 0, 0, 1); glVertex3f(-hw,-hh, hd); glVertex3f( hw,-hh, hd); glVertex3f( hw, hh, hd); glVertex3f(-hw, hh, hd)
    glNormal3f( 0, 0,-1); glVertex3f( hw,-hh,-hd); glVertex3f(-hw,-hh,-hd); glVertex3f(-hw, hh,-hd); glVertex3f( hw, hh,-hd)
    glNormal3f(-1, 0, 0); glVertex3f(-hw,-hh,-hd); glVertex3f(-hw,-hh, hd); glVertex3f(-hw, hh, hd); glVertex3f(-hw, hh,-hd)
    glNormal3f( 1, 0, 0); glVertex3f( hw,-hh, hd); glVertex3f( hw,-hh,-hd); glVertex3f( hw, hh,-hd); glVertex3f( hw, hh, hd)
    glNormal3f( 0, 1, 0); glVertex3f(-hw, hh, hd); glVertex3f( hw, hh, hd); glVertex3f( hw, hh,-hd); glVertex3f(-hw, hh,-hd)
    glNormal3f( 0,-1, 0); glVertex3f(-hw,-hh,-hd); glVertex3f( hw,-hh,-hd); glVertex3f( hw,-hh, hd); glVertex3f(-hw,-hh, hd)
    glEnd()


class Smoother:
    def __init__(self, alpha=0.12):
        self.alpha = alpha; self.val = None
    def update(self, v):
        self.val = v if self.val is None else self.alpha*v + (1-self.alpha)*self.val
        return self.val


# ── Main 3D window loop ───────────────────────────────────────────────────────
def run_3d_window():
    pygame.init()
    pygame.display.set_caption("Glove — 3D Object View")
    pygame.display.set_mode((WIN_W, WIN_H), DOUBLEBUF | OPENGL)
    clock = pygame.time.Clock()

    glMatrixMode(GL_PROJECTION); glLoadIdentity()
    gluPerspective(45, WIN_W/WIN_H, 0.001, 100.0)
    glMatrixMode(GL_MODELVIEW)
    glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0); glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glLightfv(GL_LIGHT0, GL_POSITION, [2.0,  4.0, 3.0, 1.0])
    glLightfv(GL_LIGHT0, GL_DIFFUSE,  [1.0,  1.0, 1.0, 1.0])
    glLightfv(GL_LIGHT0, GL_AMBIENT,  [0.2,  0.2, 0.2, 1.0])
    glEnable(GL_LIGHT1)
    glLightfv(GL_LIGHT1, GL_POSITION, [-3.0, -2.0, 2.0, 1.0])
    glLightfv(GL_LIGHT1, GL_DIFFUSE,  [ 0.3,  0.4, 0.6, 1.0])

    COLORS = {
        "sphere":          (0.95, 0.38, 0.38),
        "cylinder_narrow": (0.38, 0.75, 0.95),
        "cylinder_wide":   (0.38, 0.55, 0.95),
        "box":             (0.45, 0.90, 0.55),
        "none":            (0.45, 0.45, 0.50),
    }

    font  = pygame.font.SysFont("Consolas", 18)
    rot_y = 0.0; rot_x = 15.0
    s_fi  = Smoother(0.1); s_fm = Smoother(0.1); s_ft = Smoother(0.1)

    def blit(surf, x, y):
        tw, th = surf.get_size()
        raw = pygame.image.tostring(surf, "RGBA", True)
        glRasterPos2i(x, WIN_H - y - th)
        glDrawPixels(tw, th, GL_RGBA, GL_UNSIGNED_BYTE, raw)

    while True:
        for event in pygame.event.get():
            if event.type == QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
                pygame.quit(); return

        with state_lock:
            fi_raw       = sensor_state["flex_index"]
            fm_raw       = sensor_state["flex_middle"]
            ft_raw       = sensor_state["flex_thumb"]
            touch        = list(sensor_state["touch"])
            accel        = dict(sensor_state["accel"])
            last_rx      = sensor_state["last_rx"]
            grip_angle   = sensor_state["grip_angle_deg"]
            locked_shape = sensor_state["locked_shape"]
            locked_label = sensor_state["locked_label"]
            yolo_conf    = sensor_state["yolo_conf"]
            box_cm       = sensor_state["yolo_box_cm"]
            px_per_cm    = sensor_state["px_per_cm"]

        fi = s_fi.update(fi_raw)
        fm = s_fm.update(fm_raw)
        ft = s_ft.update(ft_raw)

        shape = locked_shape if locked_shape != "none" else sensor_classify(fi, fm, ft, touch)
        dims  = get_dimensions(shape, fi, fm, ft, box_cm)
        color = COLORS[shape]

        rot_y += 0.5
        tilt_x = accel.get("y", 0) * 15.0

        glClearColor(0.08, 0.08, 0.12, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(0, 0, -0.45)
        glRotatef(rot_x + tilt_x, 1, 0, 0)
        glRotatef(rot_y, 0, 1, 0)
        clamped_angle = max(-60.0, min(60.0, grip_angle))
        glRotatef(clamped_angle, 0, 0, 1)
        glColor3f(*color)

        if shape == "sphere":
            draw_sphere(dims.get("radius", 0.04))
        elif shape in ("cylinder_narrow", "cylinder_wide"):
            draw_cylinder(dims.get("radius", 0.02), dims.get("height", 0.15))
        elif shape == "box":
            draw_box(dims.get("width", 0.07), dims.get("height", 0.01), dims.get("depth", 0.12))
        else:
            glDisable(GL_LIGHTING); glColor3f(0.25, 0.25, 0.35); glBegin(GL_LINES)
            for i in range(-5, 6):
                glVertex3f(i*0.02, 0, -0.10); glVertex3f(i*0.02, 0,  0.10)
                glVertex3f(-0.10,  0,  i*0.02); glVertex3f( 0.10, 0,  i*0.02)
            glEnd(); glEnable(GL_LIGHTING)

        # HUD overlay
        glDisable(GL_LIGHTING); glDisable(GL_DEPTH_TEST)
        glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity()
        glOrtho(0, WIN_W, WIN_H, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()

        connected = (time.time() - last_rx) < 1.0
        blit(font.render("● LIVE" if connected else "● NO SIGNAL",
                         True, (80,220,120) if connected else (220,80,80)), 12, 12)
        blit(font.render(f"Shape  : {LABEL_DISPLAY[shape]}", True, (220,220,220)), 12, 36)

        if locked_shape != "none":
            blit(font.render(f"YOLO   : {locked_label} ({yolo_conf*100:.0f}%) [locked]",
                             True, (120,255,160)), 12, 56)
        else:
            blit(font.render("YOLO   : no detection — sensor fallback",
                             True, (180,140,80)), 12, 56)

        blit(font.render(f"Scale  : {px_per_cm:.1f} px/cm", True, (140,140,160)), 12, 76)
        blit(font.render(f"Index  : {fi_raw:.2f}", True, (180,180,180)), 12, 100)
        blit(font.render(f"Middle : {fm_raw:.2f}", True, (180,180,180)), 12, 120)
        blit(font.render(f"Thumb  : {ft_raw:.2f}", True, (180,180,180)), 12, 140)
        if dims:
            blit(font.render("  ".join(f"{k}={v*100:.1f}cm" for k,v in dims.items()),
                             True, (140,200,255)), 12, 164)
        for i, t in enumerate(touch):
            blit(font.render(f"T{i+1}", True, (100,240,140) if t else (60,60,80)),
                 12 + i*44, WIN_H - 30)

        glMatrixMode(GL_PROJECTION); glPopMatrix()
        glMatrixMode(GL_MODELVIEW);  glPopMatrix()
        glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING)
        pygame.display.flip()
        clock.tick(TARGET_FPS)