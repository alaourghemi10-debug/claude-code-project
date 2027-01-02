"""Builds the cast: dresses the mother in a khimar and long dress, and draws 4 mouth shapes per character.
Usage: characters.py SOURCE_COUPLE.jpg PUBLIC_DIR, or characters.py moods PUBLIC_DIR for only the angry and sorry faces   (salim.png and ahmad.png must already be cut out)"""
import sys
from math import cos, sin
from PIL import Image, ImageChops, ImageDraw, ImageFilter
src, pub = sys.argv[1], sys.argv[2] + '/'
Q = 4  # supersampling
INK = (10, 10, 10)

def spline(p, closed=True, n=14):
    out, N = [], len(p)
    for i in range(N if closed else N - 1):
        g = lambda j: p[j % N] if closed else p[min(max(j, 0), N - 1)]
        a, b, c, d = g(i-1), g(i), g(i+1), g(i+2)
        for s in range(n):
            t = s / n
            out.append(tuple(.5*(2*b[k]+(c[k]-a[k])*t+(2*a[k]-5*b[k]+4*c[k]-d[k])*t*t+(3*b[k]-a[k]-3*c[k]+d[k])*t**3) for k in (0, 1)))
    return out if closed else out + [p[-1]]

class Pen:
    """Draws anti-aliased shapes in the picture's own coordinates."""
    def __init__(s, im): s.im = im
    def mask(s, f):
        m = Image.new('L', (s.im.width*Q, s.im.height*Q)); f(ImageDraw.Draw(m)); return m.resize(s.im.size, Image.LANCZOS)
    def paint(s, m, c):
        a = s.im.getchannel('A') if s.im.mode == 'RGBA' else None
        rgb = s.im.convert('RGB'); rgb.paste(c, (0, 0), m)
        if a: rgb.putalpha(a)
        s.im = rgb
    def fill(s, pts, c): s.paint(s.mask(lambda d: d.polygon([(x*Q, y*Q) for x, y in pts], fill=255)), c)
    def line(s, pts, w, c=INK):
        def f(d):
            r = w*Q/2
            d.line([(x*Q, y*Q) for x, y in pts], fill=255, width=round(w*Q), joint='curve')
            for x, y in (pts[0], pts[-1]): d.ellipse((x*Q-r, y*Q-r, x*Q+r, y*Q+r), fill=255)
        s.paint(s.mask(f), c)

def dress(im):
    """Covers hair, ears, neck, arms and legs; coordinates are for the 2000x1500 picture."""
    TEAL, FOLD, MINT, DARK = (38, 112, 116), (27, 86, 90), (156, 204, 172), (88, 70, 55)
    px = im.load()
    for y in range(600, 1420):
        for x in range(1110, 1480):
            r, g, b = px[x, y]
            skin = r > 215 and 150 < g < 228 and b < 200 and r - b > 45
            if y > 1150 and r > 120 and r - b > 30: px[x, y] = (52, 48, 50)
            elif skin and y < 856 + (x-1215)*.12: px[x, y] = MINT
    p = Pen(im)
    p.line([(1213, 858), (1226, 850), (1252, 849)], 7); p.line([(1254, 846), (1290, 853), (1318, 868)], 7)   # cuffs
    skirt = [(1175, 965), (1170, 1150), (1160, 1362), (1230, 1384), (1300, 1390), (1380, 1386), (1462, 1366), (1456, 1150), (1451, 965)]
    p.fill(skirt, DARK); p.line([(1177, 915)] + skirt + [(1450, 915)], 9)
    for a in ([(1250, 1180), (1240, 1350)], [(1372, 1160), (1384, 1352)]): p.line(a, 5, (62, 49, 38))
    skin = im.getpixel((1290, 310))
    p.fill([(1204, 320), (1204, 225), (1395, 225), (1395, 380), (1384, 380), (1384, 294), (1362, 284), (1342, 274), (1320, 268), (1222, 268), (1213, 300)], skin)
    face = [(1297+92*cos(a/30), 355+119*sin(a/30)) for a in range(0, 189)]
    veil = spline([(1300, 138), (1215, 160), (1166, 235), (1160, 340), (1170, 440), (1158, 510), (1122, 610), (1112, 712), (1200, 738), (1300, 744), (1400, 738), (1478, 716), (1470, 610), (1440, 510), (1428, 440), (1440, 340), (1434, 235), (1385, 160)])
    m = p.mask(lambda d: (d.polygon([(x*Q, y*Q) for x, y in veil], fill=255), d.polygon([(x*Q, y*Q) for x, y in face], fill=0)))
    p.paint(p.mask(lambda d: (d.rectangle((1100*Q, 90*Q, 1540*Q, 502*Q), fill=255), d.polygon([(x*Q, y*Q) for x, y in veil], fill=0))), (255, 255, 255))   # hair outside the veil
    p.paint(m, TEAL)
    for a in ([(1216, 462), (1270, 520), (1350, 545), (1432, 530)], [(1206, 480), (1240, 560), (1310, 610), (1400, 625)], [(1176, 590), (1166, 650), (1164, 700)], [(1422, 610), (1432, 660), (1430, 706)], [(1410, 250), (1416, 320), (1406, 400)]):
        p.line(spline(a, False), 6, FOLD)
    p.line(veil + veil[:1], 9); p.line(face + face[:1], 8)
    return p.im

def cut(im, seeds=()):
    W, H = im.size; m = im.copy()
    for s in [(0, 0), (W-1, 0), (0, H-1), (W-1, H-1), *seeds]: ImageDraw.floodfill(m, s, (255, 0, 255), thresh=60)
    a = Image.new('L', im.size, 255); a.putdata([0 if c == (255, 0, 255) else 255 for c in m.getdata()])
    a = a.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(.8)); im.putalpha(a)
    box = a.point(lambda v: 255*(v > 40)).getbbox(); return im.crop(box), box

def mouths(im, name, patch, L, R, sag, drops, skin_at, w, lips=None, tick=None, tooth=False):
    """drops: how far the jaw opens at levels 1-3. Level 0 is a closed smile."""
    skin = im.getpixel(skin_at)[:3]
    for lv in range(4):
        p = Pen(im.copy()); p.fill(patch, skin)
        q = lambda s, n=24: [((1-t)**2*L[0]+2*t*(1-t)*s[0]+t*t*R[0], (1-t)**2*L[1]+2*t*(1-t)*s[1]+t*t*R[1]) for t in (i/n for i in range(n+1))]
        top = q(sag)
        if lips: p.fill(q((sag[0], sag[1]-14)) + q((sag[0], sag[1] + (26 if not lv else 2*drops[lv-1]+22)))[::-1], lips)
        if lv:
            low = q((sag[0], sag[1]+2*drops[lv-1])); hole = top + low[::-1]
            p.fill(hole, (74, 18, 20)); inside = p.mask(lambda d: d.polygon([(x*Q, y*Q) for x, y in hole], fill=255))
            def part(f, c):
                p.paint(ImageChops.multiply(inside, p.mask(f)), c)
            bx, by = (L[0]+R[0]+2*sag[0])/4, (L[1]+R[1]+2*sag[1])/4; W = R[0]-L[0]
            if lv > 1: part(lambda d: d.ellipse([v*Q for v in (bx-W*.3, by+drops[lv-1]*.55, bx+W*.25, by+drops[lv-1]*1.7)], fill=255), (222, 106, 100))
            if tooth: part(lambda d: d.rectangle([v*Q for v in (bx+W*.06, by-9, bx+W*.3, by+min(18, 6+drops[lv-1]*.5))], fill=255), (252, 252, 252))
            else: part(lambda d: d.line([(x*Q, (y+w*.9)*Q) for x, y in top[3:-3]], fill=255, width=round(w*1.1*Q)), (252, 252, 252))
            p.line(low, w*.8)
        p.line(top, w)
        if tick: p.line(spline(tick, False), w*.9)
        p.im.save(f'{pub}{name}_{lv}.png')

if src != 'moods':
    couple = Image.open(src).convert('RGB').resize((2000, 1500), Image.LANCZOS)
    mum, box = cut(dress(couple).crop((1050, 0, 2000, 1500)))
    ox, oy = 1050+box[0], box[1]; s = lambda *pts: [(x-ox, y-oy) for x, y in pts]
    mouths(mum, 'maryam', s((1242, 400), (1300, 396), (1318, 388), (1345, 390), (1342, 412), (1310, 438), (1270, 440)), *s((1250, 410), (1328, 403), (1286, 424)), (7, 15, 24), (1290-ox, 310-oy), 6, lips=(216, 108, 108), tick=s((1321, 395), (1330, 401), (1335, 409)))
    mouths(Image.open(pub+'salim.png'), 'salim', [(217, 262), (221, 250), (238, 243), (262, 256), (312, 255), (312, 266), (296, 290), (276, 308), (244, 308), (226, 282)], (229, 251), (306, 262), (266, 272), (8, 18, 27), (190, 250), 5, tick=[(223, 259), (228, 251), (238, 248)], tooth=True)
    mouths(Image.open(pub+'ahmad.png'), 'ahmad', [(160, 214), (168, 200), (184, 197), (203, 209), (256, 211), (258, 226), (238, 250), (206, 250), (182, 232)], (173, 207), (252, 219), (212, 238), (8, 16, 24), (160, 180), 5, tick=[(166, 216), (172, 208), (182, 202)])

# moods: the smiling picture with new brows and a turned-down mouth
def mood(name, new, brows, strokes, skin_at, **k):
    p = Pen(Image.open(f'{pub}{name}_0.png')); skin = p.im.getpixel(skin_at)[:3]
    for b in brows: p.fill(b, skin)
    for a in strokes: p.line(spline(a, False), 8)
    mouths(p.im, new, skin_at=skin_at, **k)
mood('salim', 'salimx', [[(188, 111), (226, 109), (226, 136), (188, 146)], [(280, 103), (304, 105), (312, 117), (313, 126), (280, 120)]], [[(184, 122), (204, 130), (228, 146)], [(276, 138), (292, 124), (312, 117)]], (250, 130),
     patch=[(217, 262), (219, 244), (238, 241), (262, 250), (312, 252), (314, 268), (296, 290), (276, 308), (244, 308), (226, 282)], L=(229, 268), R=(304, 272), sag=(268, 246), drops=(10, 19, 28), w=5, tooth=True)
mood('maryam', 'maryamx', [[(122, 158), (134, 140), (160, 140), (160, 152), (136, 156)], [(208, 140), (238, 140), (259, 160), (256, 168), (230, 156), (208, 154)]], [[(128, 158), (142, 150), (157, 142)], [(212, 141), (232, 149), (250, 160)]], (185, 150),
     patch=[(134, 272), (200, 268), (218, 258), (245, 262), (242, 284), (210, 310), (170, 312)], L=(155, 284), R=(228, 282), sag=(190, 270), drops=(7, 13, 20), w=6, lips=(216, 108, 108))
