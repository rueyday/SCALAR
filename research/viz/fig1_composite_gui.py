#!/usr/bin/env python3
"""fig1_composite_gui.py -- lay out the 2D intro teaser (Ruey 2026-09-14).

Default layout: monocular camera line map TOP-LEFT (drawn smaller = scale gap), LiDAR line map
BOTTOM-LEFT, a "Sim(3) registration" arrow, and the registered result on the RIGHT.

Style (intro figure): Times-like serif (STIX, matplotlib's bundled TTF) in dark grey, captions
carry a short colour swatch matching the line colours (camera #DD8452 orange, LiDAR #4C72B0 blue),
thin dark-grey arrow. Text is rendered with the SAME font in the preview and the export.

Everything is placed in FIGURE PIXELS (the export resolution); the window shows it zoomed out.
Panel screenshots are auto-trimmed (grey viewer background -> white, border-connected only) and
always resampled from the ORIGINAL pixels, so moving/scaling never degrades the export.

Mouse   click = select (images, texts, arrow, arrow ends) | drag = move | wheel = scale
Keys    arrows = nudge 2 px (Shift 20) | + / - = scale | c captions | e export | s save layout
Remote export (for Claude): touch /tmp/fig1_composite_export
Layout: paper/figs/fig1_teaser_layout.json (restored on launch).
"""
import json, math, os, threading, time, tkinter as tk
import matplotlib
from PIL import Image, ImageDraw, ImageFont, ImageTk

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIGS = f'{R}/paper/figs'
SCENE = os.environ.get('FIG1_SCENE', 'c6e247f6c3')
LAYOUT = f'{FIGS}/fig1_teaser_layout.json'
OUT = f'{FIGS}/fig1_teaser_composite'
TRIG = '/tmp/fig1_composite_export'
_TTF = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
FONTS = {'serif': f'{_TTF}/STIXGeneral.ttf', 'sans': '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'}
TEXT_RGB = (34, 34, 34)
ORANGE, BLUE = '#DD8452', '#4C72B0'
IMAGES = {'query': f'{FIGS}/fig1_query_{SCENE}.png',
          'ref': f'{FIGS}/fig1_ref_{SCENE}.png',
          'reg': f'{FIGS}/fig1_reg_{SCENE}.png'}


def trim(img, tol=10, pad=12):
    """Crop to content; turn the (grey) viewer background WHITE, border-connected regions only
    (the mesh's light-grey floor is close to the viewer grey and must not be punched through)."""
    import numpy as np
    from scipy import ndimage
    a = np.asarray(img.convert('RGB')).astype(np.int16)
    bg = np.median(np.array([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1], a[2, 2], a[-3, -3]]), 0)
    lab, _ = ndimage.label(np.abs(a - bg).max(2) <= tol)
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    isbg = np.isin(lab, edge[edge > 0])
    ys, xs = np.nonzero(~isbg)
    if len(xs) == 0:
        return img
    x0, x1 = max(0, xs.min() - pad), min(a.shape[1], xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(a.shape[0], ys.max() + pad + 1)
    a = a.copy(); a[isbg] = 255
    return Image.fromarray(a[y0:y1, x0:x1].astype('uint8'))


def render_text(it, fontpath):
    """-> RGBA image of a (multi-line) text item, with optional colour swatches on its left."""
    size = max(8, int(round(it['size'])))
    font = ImageFont.truetype(fontpath, size)
    spacing = int(size * 0.18)
    tmp = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    x0, y0, x1, y1 = tmp.multiline_textbbox((0, 0), it['text'], font=font, spacing=spacing, align='center')
    tw, th = int(math.ceil(x1 - x0)), int(math.ceil(y1 - y0))      # PIL 11 returns float bboxes
    sw = it.get('swatch') or []
    swl, gap, thick = (int(size * 1.1), int(size * 0.35), max(3, int(size * 0.13))) if sw else (0, 0, 0)
    pad = int(size * 0.15)
    W, H = int(swl + gap + tw + 2 * pad), int(th + 2 * pad)
    im = Image.new('RGBA', (W, H), (255, 255, 255, 0)); d = ImageDraw.Draw(im)
    for i, col in enumerate(sw):                 # stacked short lines, centred vertically
        yy = H / 2 + (i - (len(sw) - 1) / 2) * thick * 2.2
        d.line((pad, yy, pad + swl, yy), fill=col, width=thick)
    d.multiline_text((pad + swl + gap - x0, pad - y0), it['text'], font=font, fill=TEXT_RGB,
                     spacing=spacing, align='center')
    return im


def default_layout(src):
    W, H = 3000, 1650
    def fit(key, width):
        return width / src[key].width
    return dict(
        W=W, H=H, captions=True, font='serif',
        items={
            'query': dict(kind='image', x=700, y=320, s=fit('query', 800)),
            'ref':   dict(kind='image', x=700, y=1120, s=fit('ref', 1300)),
            'reg':   dict(kind='image', x=2250, y=1100, s=fit('reg', 1300)),
            'arrow': dict(kind='arrow', x0=1385, y0=1100, x1=1565, y1=1100, w=8, color='#333333'),
            'arrow_label': dict(kind='text', x=1475, y=960, text='Sim(3)\nregistration', size=48),
            'cap_query': dict(kind='text', x=700, y=630, text='Monocular camera line map', size=46,
                              swatch=[ORANGE], caption=True),
            'cap_ref': dict(kind='text', x=700, y=1605, text='LiDAR line map', size=46,
                            swatch=[BLUE], caption=True),
            'cap_reg': dict(kind='text', x=2250, y=1605, text='Registered result', size=46,
                            swatch=[ORANGE, BLUE], caption=True),
        })


class App:
    def __init__(self, root):
        self.root = root
        self.src = {}
        self.cache = {}
        self.load_images()
        self.L = json.load(open(LAYOUT)) if os.path.exists(LAYOUT) else default_layout(self.src)
        for k, v in default_layout(self.src)['items'].items():
            self.L['items'].setdefault(k, v)
        self.sel = None
        self.drag = None
        bar = tk.Frame(root); bar.pack(side=tk.TOP, fill=tk.X)
        for txt, cb in (('Export PNG+PDF', self.export), ('Save layout', self.save_layout),
                        ('Reload images', self.reload), ('Captions on/off', self.toggle_captions),
                        ('Font serif/sans', self.toggle_font), ('Reset layout', self.reset),
                        ('Figure W+', lambda: self.resize_fig(100, 0)), ('W-', lambda: self.resize_fig(-100, 0)),
                        ('H+', lambda: self.resize_fig(0, 100)), ('H-', lambda: self.resize_fig(0, -100))):
            tk.Button(bar, text=txt, command=cb).pack(side=tk.LEFT, padx=2, pady=2)
        self.status = tk.Label(bar, text='', anchor='w'); self.status.pack(side=tk.LEFT, padx=10)
        self.zoom = 0.45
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

    # ---------- data ----------
    def load_images(self):
        for k, p in IMAGES.items():
            self.src[k] = trim(Image.open(p).convert('RGB')) if os.path.exists(p) else Image.new('RGB', (800, 600), (230, 230, 230))
        self.cache = {}

    def reload(self):
        self.load_images(); self.redraw(); self.msg('images reloaded from paper/figs')

    def save_layout(self):
        json.dump(self.L, open(LAYOUT, 'w'), indent=1); self.msg(f'layout saved -> {LAYOUT}')

    def reset(self):
        self.L = default_layout(self.src); self.sel = None; self.cache = {}; self.redraw(); self.msg('layout reset')

    def toggle_captions(self):
        self.L['captions'] = not self.L.get('captions', True); self.redraw()

    def toggle_font(self):
        self.L['font'] = 'sans' if self.L.get('font', 'serif') == 'serif' else 'serif'; self.cache = {}; self.redraw()

    def resize_fig(self, dw, dh):
        self.L['W'] = max(800, self.L['W'] + dw); self.L['H'] = max(400, self.L['H'] + dh)
        self.cv.config(width=int(self.L['W'] * self.zoom), height=int(self.L['H'] * self.zoom)); self.redraw()

    def msg(self, t):
        self.status.config(text=t); print(t, flush=True)

    def visible(self, it):
        return not (it.get('caption') and not self.L.get('captions', True))

    def fontpath(self):
        return FONTS[self.L.get('font', 'serif')]

    def text_img(self, it):
        key = ('txt', it['text'], round(it['size'], 2), tuple(it.get('swatch') or []), self.L.get('font', 'serif'))
        if key not in self.cache:
            self.cache[key] = render_text(it, self.fontpath())
        return self.cache[key]

    # ---------- geometry ----------
    def img_box(self, k, it):
        w, h = self.src[k].width * it['s'], self.src[k].height * it['s']
        return it['x'] - w / 2, it['y'] - h / 2, it['x'] + w / 2, it['y'] + h / 2

    def text_box(self, it):
        im = self.text_img(it)
        return it['x'] - im.width / 2, it['y'] - im.height / 2, it['x'] + im.width / 2, it['y'] + im.height / 2

    # ---------- preview ----------
    def redraw(self):
        z = self.zoom
        self.cv.delete('all')
        self.cv.create_rectangle(0, 0, self.L['W'] * z, self.L['H'] * z, fill='white', outline='')
        for k, it in self.L['items'].items():
            if not self.visible(it):
                continue
            if it['kind'] == 'image':
                x0, y0, x1, y1 = self.img_box(k, it)
                dw, dh = max(1, int((x1 - x0) * z)), max(1, int((y1 - y0) * z))
                key = ('img', k, dw, dh)
                if key not in self.cache:
                    self.cache[key] = ImageTk.PhotoImage(self.src[k].resize((dw, dh), Image.LANCZOS))
                self.cv.create_image(x0 * z, y0 * z, image=self.cache[key], anchor='nw')
            elif it['kind'] == 'arrow':
                w = it['w']
                self.cv.create_line(it['x0'] * z, it['y0'] * z, it['x1'] * z, it['y1'] * z, width=max(1, w * z),
                                    fill=it['color'], arrow=tk.LAST,
                                    arrowshape=(w * 3.6 * z, w * 3.6 * z, w * 1.8 * z))
            elif it['kind'] == 'text':
                x0, y0, x1, y1 = self.text_box(it)
                im = self.text_img(it)
                dw, dh = max(1, int(im.width * z)), max(1, int(im.height * z))
                key = ('tk', id(im), dw, dh)
                if key not in self.cache:
                    self.cache[key] = ImageTk.PhotoImage(im.resize((dw, dh), Image.LANCZOS))
                self.cv.create_image(x0 * z, y0 * z, image=self.cache[key], anchor='nw')
        if self.sel in ('arrow', 'arrow_start', 'arrow_end'):
            a = self.L['items']['arrow']
            for xx, yy in ((a['x0'], a['y0']), (a['x1'], a['y1'])):
                self.cv.create_oval(xx * z - 6, yy * z - 6, xx * z + 6, yy * z + 6, outline='#1f77b4', width=2)
        elif self.sel in self.L['items']:
            it = self.L['items'][self.sel]
            bb = self.img_box(self.sel, it) if it['kind'] == 'image' else self.text_box(it)
            self.cv.create_rectangle(*[v * z for v in bb], outline='#1f77b4', width=2, dash=(4, 2))
        q, r = self.L['items']['query'], self.L['items']['ref']
        ratio = (self.src['query'].width * q['s']) / max(1, self.src['ref'].width * r['s'])
        s = self.L['items'].get(self.sel) if self.sel in self.L['items'] else None
        info = f"selected: {self.sel}" + (f" ({self.src[self.sel].width * s['s']:.0f}px wide)" if s and s.get('kind') == 'image' else '')
        self.status.config(text=f"{info} | figure {self.L['W']}x{self.L['H']} | camera/LiDAR width ratio {ratio:.2f}")

    # ---------- interaction ----------
    def hit(self, X, Y):
        z = self.zoom; x, y = X / z, Y / z
        a = self.L['items']['arrow']
        for nm, (xx, yy) in (('arrow_start', (a['x0'], a['y0'])), ('arrow_end', (a['x1'], a['y1']))):
            if (xx - x) ** 2 + (yy - y) ** 2 < (18 / z) ** 2:
                return nm
        for k, it in reversed(list(self.L['items'].items())):
            if it['kind'] == 'text' and self.visible(it):
                x0, y0, x1, y1 = self.text_box(it)
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return k
        ax, ay, bx, by = a['x0'], a['y0'], a['x1'], a['y1']
        L2 = (bx - ax) ** 2 + (by - ay) ** 2 or 1
        t = max(0, min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2))
        if math.hypot(ax + t * (bx - ax) - x, ay + t * (by - ay) - y) < max(20, a['w'] * 2.5):
            return 'arrow'
        for k in ('reg', 'ref', 'query'):
            x0, y0, x1, y1 = self.img_box(k, self.L['items'][k])
            if x0 <= x <= x1 and y0 <= y <= y1:
                return k
        return None

    def on_down(self, e):
        self.sel = self.hit(e.x, e.y); self.drag = (e.x, e.y); self.redraw()

    def move_sel(self, dx, dy):
        it = self.L['items']
        if self.sel in ('arrow', 'arrow_start', 'arrow_end'):
            a = it['arrow']
            if self.sel in ('arrow', 'arrow_start'):
                a['x0'] += dx; a['y0'] += dy
            if self.sel in ('arrow', 'arrow_end'):
                a['x1'] += dx; a['y1'] += dy
        elif self.sel in it:
            it[self.sel]['x'] += dx; it[self.sel]['y'] += dy

    def on_drag(self, e):
        if self.sel is None or self.drag is None:
            return
        dx, dy = (e.x - self.drag[0]) / self.zoom, (e.y - self.drag[1]) / self.zoom
        self.drag = (e.x, e.y); self.move_sel(dx, dy); self.redraw()

    def scale_sel(self, f):
        it = self.L['items']
        if self.sel in ('arrow', 'arrow_start', 'arrow_end'):
            it['arrow']['w'] = max(2, it['arrow']['w'] * f)
        elif self.sel in it:
            if it[self.sel]['kind'] == 'image':
                it[self.sel]['s'] *= f
            else:
                it[self.sel]['size'] = max(8, it[self.sel]['size'] * f)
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

    # ---------- export (full resolution, original pixels, same text renderer) ----------
    def export(self):
        W, H = int(self.L['W']), int(self.L['H'])
        im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
        for k, it in self.L['items'].items():
            if it['kind'] == 'image' and self.visible(it):
                x0, y0, x1, y1 = self.img_box(k, it)
                im.paste(self.src[k].resize((max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0)))), Image.LANCZOS),
                         (int(round(x0)), int(round(y0))))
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
                t = self.text_img(it)
                x0, y0, _, _ = self.text_box(it)
                im.paste(t, (int(round(x0)), int(round(y0))), t)
        im.save(OUT + '.png'); im.save(OUT + '.pdf', resolution=300.0)
        self.save_layout()
        self.msg(f'exported {OUT}.png / .pdf ({W}x{H}) + layout')

    def watch(self):
        while True:
            time.sleep(0.5)
            if os.path.exists(TRIG):
                os.remove(TRIG)
                self.root.after(0, self.export)


if __name__ == '__main__':
    root = tk.Tk(); root.title(f'Fig.1 teaser composite — {SCENE}')
    App(root)
    root.mainloop()
