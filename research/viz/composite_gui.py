#!/usr/bin/env python3
"""composite_gui.py -- generic drag-and-drop figure layout tool (Ruey 2026-09-14).

Generalization of fig1_composite_gui.py (which stays as-is for Fig.1): any number of image,
text and arrow items, described by a CONFIG dict:

  CONFIG = dict(title=..., layout=<json path>, out=<png/pdf path without ext>, trigger=<file>,
                images={key: PIL.Image}, default_layout=callable(images) -> layout dict)

Layout dict: dict(W, H, captions, font, items={key: item}), items are
  image : dict(kind='image', x, y, s)                  (centre, scale on the given image)
  text  : dict(kind='text', x, y, text, size, [swatch=[colours]], [caption=True], [rot=90])
  arrow : dict(kind='arrow', x0, y0, x1, y1, w, color)

Style: Times-like serif (STIX, matplotlib's bundled TTF); the same text renderer is used for the
preview and the export. Exports resample the ORIGINAL image pixels at figure resolution.

Mouse   click = select | drag = move (arrow ends move separately) | wheel = scale
Keys    arrows = nudge 2 px (Shift 20) | + / - = scale | c captions | e export | s save layout
"""
import json, math, os, threading, time, tkinter as tk
import matplotlib
from PIL import Image, ImageDraw, ImageFont, ImageTk

_TTF = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
FONTS = {'serif': f'{_TTF}/STIXGeneral.ttf', 'sans': '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'}
TEXT_RGB = (34, 34, 34)


def render_text(it, fontpath):
    """-> RGBA image of a (multi-line) text item, optional colour swatches on its left, optional rotation."""
    size = max(8, int(round(it['size'])))
    font = ImageFont.truetype(fontpath, size)
    spacing = int(size * 0.18)
    tmp = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    x0, y0, x1, y1 = tmp.multiline_textbbox((0, 0), it['text'], font=font, spacing=spacing, align=it.get('align', 'center'))
    tw, th = int(math.ceil(x1 - x0)), int(math.ceil(y1 - y0))
    sw = it.get('swatch') or []
    swl, gap, thick = (int(size * 1.1), int(size * 0.35), max(3, int(size * 0.13))) if sw else (0, 0, 0)
    pad = int(size * 0.15)
    W, H = int(swl + gap + tw + 2 * pad), int(th + 2 * pad)
    im = Image.new('RGBA', (W, H), (255, 255, 255, 0)); d = ImageDraw.Draw(im)
    for i, col in enumerate(sw):
        yy = H / 2 + (i - (len(sw) - 1) / 2) * thick * 2.2
        d.line((pad, yy, pad + swl, yy), fill=col, width=thick)
    d.multiline_text((pad + swl + gap - x0, pad - y0), it['text'], font=font, fill=it.get('color', TEXT_RGB),
                     spacing=spacing, align=it.get('align', 'center'))
    if it.get('rot'):
        im = im.rotate(it['rot'], expand=True)
    return im


class App:
    def __init__(self, root, cfg):
        self.root, self.cfg = root, cfg
        self.src = dict(cfg['images'])
        self.cache = {}
        dl = cfg['default_layout'](self.src)
        self.L = json.load(open(cfg['layout'])) if os.path.exists(cfg['layout']) else dl
        for k, v in dl['items'].items():
            self.L['items'].setdefault(k, v)
        self.sel = None      # item key, or (arrow_key, 'start'|'end')
        self.drag = None
        bar = tk.Frame(root); bar.pack(side=tk.TOP, fill=tk.X)
        for txt, cb in (('Export PNG+PDF', self.export), ('Save layout', self.save_layout),
                        ('Captions on/off', self.toggle_captions), ('Font serif/sans', self.toggle_font),
                        ('Reset layout', self.reset),
                        ('Figure W+', lambda: self.resize_fig(100, 0)), ('W-', lambda: self.resize_fig(-100, 0)),
                        ('H+', lambda: self.resize_fig(0, 100)), ('H-', lambda: self.resize_fig(0, -100)),
                        ('Zoom+', lambda: self.set_zoom(1.15)), ('Zoom-', lambda: self.set_zoom(1 / 1.15))):
            tk.Button(bar, text=txt, command=cb).pack(side=tk.LEFT, padx=2, pady=2)
        self.status = tk.Label(bar, text='', anchor='w'); self.status.pack(side=tk.LEFT, padx=10)
        self.zoom = cfg.get('zoom', 0.35)
        self.cv = tk.Canvas(root, width=int(self.L['W'] * self.zoom), height=int(self.L['H'] * self.zoom),
                            bg='#bbbbbb', highlightthickness=0)
        self.cv.pack(side=tk.TOP, padx=8, pady=8)
        self.cv.bind('<Button-1>', self.on_down); self.cv.bind('<B1-Motion>', self.on_drag)
        self.cv.bind('<ButtonRelease-1>', lambda e: setattr(self, 'drag', None))
        self.cv.bind('<Button-4>', lambda e: self.scale_sel(1.05)); self.cv.bind('<Button-5>', lambda e: self.scale_sel(1 / 1.05))
        self.cv.bind('<MouseWheel>', lambda e: self.scale_sel(1.05 if e.delta > 0 else 1 / 1.05))
        root.bind('<Key>', self.on_key)
        threading.Thread(target=self.watch, daemon=True).start()
        self.redraw()

    # ---------- state ----------
    def save_layout(self):
        json.dump(self.L, open(self.cfg['layout'], 'w'), indent=1); self.msg(f"layout saved -> {self.cfg['layout']}")

    def reset(self):
        self.L = self.cfg['default_layout'](self.src); self.sel = None; self.cache = {}; self.redraw(); self.msg('layout reset')

    def toggle_captions(self):
        self.L['captions'] = not self.L.get('captions', True); self.redraw()

    def toggle_font(self):
        self.L['font'] = 'sans' if self.L.get('font', 'serif') == 'serif' else 'serif'; self.cache = {}; self.redraw()

    def resize_fig(self, dw, dh):
        self.L['W'] = max(400, self.L['W'] + dw); self.L['H'] = max(400, self.L['H'] + dh); self.apply_canvas()

    def set_zoom(self, f):
        self.zoom = max(0.1, min(1.5, self.zoom * f)); self.cache = {k: v for k, v in self.cache.items() if k[0] == 'txt'}; self.apply_canvas()

    def apply_canvas(self):
        self.cv.config(width=int(self.L['W'] * self.zoom), height=int(self.L['H'] * self.zoom)); self.redraw()

    def msg(self, t):
        self.status.config(text=t); print(t, flush=True)

    def visible(self, it):
        return not (it.get('caption') and not self.L.get('captions', True))

    def fontpath(self):
        return FONTS[self.L.get('font', 'serif')]

    def text_img(self, it):
        key = ('txt', it['text'], round(it['size'], 2), tuple(it.get('swatch') or []), self.L.get('font', 'serif'),
               it.get('rot', 0), str(it.get('color', '')), it.get('align', 'center'))
        if key not in self.cache:
            self.cache[key] = render_text(it, self.fontpath())
        return self.cache[key]

    # ---------- geometry ----------
    def box(self, k, it):
        if it['kind'] == 'image':
            w, h = self.src[k].width * it['s'], self.src[k].height * it['s']
        else:
            im = self.text_img(it); w, h = im.width, im.height
        return it['x'] - w / 2, it['y'] - h / 2, it['x'] + w / 2, it['y'] + h / 2

    # ---------- preview ----------
    def redraw(self):
        z = self.zoom
        self.cv.delete('all')
        self.cv.create_rectangle(0, 0, self.L['W'] * z, self.L['H'] * z, fill='white', outline='')
        for k, it in self.L['items'].items():
            if not self.visible(it):
                continue
            if it['kind'] in ('image', 'text'):
                x0, y0, x1, y1 = self.box(k, it)
                im = self.src[k] if it['kind'] == 'image' else self.text_img(it)
                dw, dh = max(1, int((x1 - x0) * z)), max(1, int((y1 - y0) * z))
                key = ('tk', k if it['kind'] == 'image' else id(im), dw, dh)
                if key not in self.cache:
                    self.cache[key] = ImageTk.PhotoImage(im.resize((dw, dh), Image.LANCZOS))
                self.cv.create_image(x0 * z, y0 * z, image=self.cache[key], anchor='nw')
            elif it['kind'] == 'arrow':
                w = it['w']
                self.cv.create_line(it['x0'] * z, it['y0'] * z, it['x1'] * z, it['y1'] * z, width=max(1, w * z),
                                    fill=it['color'], arrow=tk.LAST, arrowshape=(w * 3.6 * z, w * 3.6 * z, w * 1.8 * z))
        if isinstance(self.sel, tuple) or (self.sel in self.L['items'] and self.L['items'][self.sel]['kind'] == 'arrow'):
            ak = self.sel[0] if isinstance(self.sel, tuple) else self.sel
            a = self.L['items'][ak]
            for xx, yy in ((a['x0'], a['y0']), (a['x1'], a['y1'])):
                self.cv.create_oval(xx * z - 6, yy * z - 6, xx * z + 6, yy * z + 6, outline='#1f77b4', width=2)
        elif self.sel in self.L['items']:
            self.cv.create_rectangle(*[v * z for v in self.box(self.sel, self.L['items'][self.sel])],
                                     outline='#1f77b4', width=2, dash=(4, 2))
        info = f'selected: {self.sel}'
        if self.sel in self.L['items'] and self.L['items'][self.sel]['kind'] == 'image':
            it = self.L['items'][self.sel]; info += f" ({self.src[self.sel].width * it['s']:.0f} x {self.src[self.sel].height * it['s']:.0f} px, centre {it['x']:.0f},{it['y']:.0f})"
        self.status.config(text=f"{info} | figure {self.L['W']}x{self.L['H']}")

    # ---------- interaction ----------
    def hit(self, X, Y):
        z = self.zoom; x, y = X / z, Y / z
        items = self.L['items']
        for k, a in items.items():
            if a['kind'] == 'arrow':
                for end, (xx, yy) in (('start', (a['x0'], a['y0'])), ('end', (a['x1'], a['y1']))):
                    if (xx - x) ** 2 + (yy - y) ** 2 < (18 / z) ** 2:
                        return (k, end)
        for k, it in reversed(list(items.items())):
            if it['kind'] == 'text' and self.visible(it):
                x0, y0, x1, y1 = self.box(k, it)
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return k
        for k, a in items.items():
            if a['kind'] == 'arrow':
                ax, ay, bx, by = a['x0'], a['y0'], a['x1'], a['y1']
                L2 = (bx - ax) ** 2 + (by - ay) ** 2 or 1
                t = max(0, min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
                if math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y) < max(20, a['w'] * 2.5):
                    return k
        for k, it in reversed(list(items.items())):
            if it['kind'] == 'image':
                x0, y0, x1, y1 = self.box(k, it)
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return k
        return None

    def on_down(self, e):
        self.sel = self.hit(e.x, e.y); self.drag = (e.x, e.y); self.redraw()

    def move_sel(self, dx, dy):
        items = self.L['items']
        if isinstance(self.sel, tuple):
            a = items[self.sel[0]]
            if self.sel[1] == 'start':
                a['x0'] += dx; a['y0'] += dy
            else:
                a['x1'] += dx; a['y1'] += dy
        elif self.sel in items:
            it = items[self.sel]
            if it['kind'] == 'arrow':
                it['x0'] += dx; it['y0'] += dy; it['x1'] += dx; it['y1'] += dy
            else:
                it['x'] += dx; it['y'] += dy

    def on_drag(self, e):
        if self.sel is None or self.drag is None:
            return
        dx, dy = (e.x - self.drag[0]) / self.zoom, (e.y - self.drag[1]) / self.zoom
        self.drag = (e.x, e.y); self.move_sel(dx, dy); self.redraw()

    def scale_sel(self, f):
        items = self.L['items']
        k = self.sel[0] if isinstance(self.sel, tuple) else self.sel
        if k in items:
            it = items[k]
            if it['kind'] == 'arrow':
                it['w'] = max(2, it['w'] * f)
            elif it['kind'] == 'image':
                it['s'] *= f
            else:
                it['size'] = max(8, it['size'] * f)
        self.redraw()

    def on_key(self, e):
        step = 20 if (e.state & 0x1) else 2
        mv = {'Left': (-step, 0), 'Right': (step, 0), 'Up': (0, -step), 'Down': (0, step)}
        if e.keysym in mv:
            self.move_sel(*mv[e.keysym]); self.redraw()
        elif e.char in ('+', '='):
            self.scale_sel(1.05)
        elif e.char in ('-', '_'):
            self.scale_sel(1 / 1.05)
        elif e.char == 'c':
            self.toggle_captions()
        elif e.char == 'e':
            self.export()
        elif e.char == 's':
            self.save_layout()

    # ---------- export ----------
    def export(self):
        W, H = int(self.L['W']), int(self.L['H'])
        # RGBA canvas: transparent PNG when cfg['transparent'] (Ruey 2026-09-14), PDF always on white
        im = Image.new('RGBA', (W, H), (255, 255, 255, 0 if self.cfg.get('transparent') else 255)); d = ImageDraw.Draw(im)
        for k, it in self.L['items'].items():
            if it['kind'] == 'image' and self.visible(it):
                x0, y0, x1, y1 = self.box(k, it)
                tile = self.src[k].convert('RGBA').resize((max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0)))), Image.LANCZOS)
                im.alpha_composite(tile, (int(round(x0)), int(round(y0))))
        for k, it in self.L['items'].items():
            if not self.visible(it):
                continue
            if it['kind'] == 'arrow':
                ax, ay, bx, by, w = it['x0'], it['y0'], it['x1'], it['y1'], it['w']
                ang = math.atan2(by - ay, bx - ax); hl, hw = w * 3.6, w * 1.8
                bxs, bys = bx - hl * math.cos(ang), by - hl * math.sin(ang)
                d.line((ax, ay, bxs, bys), fill=it['color'], width=int(round(w)))
                d.polygon([(bx, by), (bxs + hw * math.sin(ang), bys - hw * math.cos(ang)),
                           (bxs - hw * math.sin(ang), bys + hw * math.cos(ang))], fill=it['color'])
            elif it['kind'] == 'text':
                t = self.text_img(it); x0, y0, _, _ = self.box(k, it)
                im.paste(t, (int(round(x0)), int(round(y0))), t)
        out = self.cfg['out']
        im.save(out + '.png')
        white = Image.new('RGBA', im.size, (255, 255, 255, 255)); white.alpha_composite(im)
        white.convert('RGB').save(out + '.pdf', resolution=300.0)
        self.save_layout()
        self.msg(f'exported {out}.png / .pdf ({W}x{H}) + layout')

    def watch(self):
        trig = self.cfg.get('trigger')
        while trig:
            time.sleep(0.5)
            if os.path.exists(trig):
                os.remove(trig)
                self.root.after(0, self.export)


def run(cfg):
    root = tk.Tk(); root.title(cfg.get('title', 'composite'))
    App(root, cfg)
    root.mainloop()
