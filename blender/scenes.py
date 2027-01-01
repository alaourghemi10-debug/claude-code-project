"""Cycles scenes for the channel. usage: python scenes.py SCENE OUT_PREFIX WxH SAMPLES [FRAMES]
No prophet is ever modelled: places, animals and objects only."""
import bpy, bmesh, os, sys, math, random
import numpy as np
from mathutils import Vector, noise
name, out, size, spp = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
frames = int(sys.argv[5]) if len(sys.argv) > 5 else 1
W, H = map(int, size.split('x')); random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; C = sc.collection

def mat(n, col, rough=.6, metal=0, emit=0, wood=False, trans=0, bump=0, scale=6):
    """PBR material (Principled BSDF)."""
    m = bpy.data.materials.new(n); m.use_nodes = True; t = m.node_tree; b = t.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal; b.inputs['Transmission Weight'].default_value = trans
    if emit: b.inputs['Emission Color'].default_value = (*col, 1); b.inputs['Emission Strength'].default_value = emit
    if wood or bump:
        tx = t.nodes.new('ShaderNodeTexWave' if wood else 'ShaderNodeTexNoise')
        tx.inputs['Scale'].default_value = scale
        co = t.nodes.new('ShaderNodeTexCoord'); t.links.new(co.outputs['Object'], tx.inputs['Vector'])
        if wood:
            tx.bands_direction = 'Z'; tx.inputs['Distortion'].default_value = 1.5
            r = t.nodes.new('ShaderNodeValToRGB'); r.color_ramp.elements[0].color = (*[c*.45 for c in col], 1); r.color_ramp.elements[1].color = (*col, 1)
            r.color_ramp.elements[0].position = .02; r.color_ramp.elements[1].position = .25
            t.links.new(tx.outputs['Fac'], r.inputs['Fac']); t.links.new(r.outputs['Color'], b.inputs['Base Color'])
        bp = t.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = bump or .35; bp.inputs['Distance'].default_value = .05
        t.links.new(tx.outputs['Fac'], bp.inputs['Height']); t.links.new(bp.outputs['Normal'], b.inputs['Normal'])
    if not (emit or trans or metal):   # ambient occlusion darkens creases and contact points
        ao = t.nodes.new('ShaderNodeAmbientOcclusion'); ao.samples = 4; ao.inputs['Distance'].default_value = .6; inp = b.inputs['Base Color']
        base = inp.links[0].from_socket if inp.links else tuple(inp.default_value)[:3]
        cr = t.nodes.new('ShaderNodeMapRange'); cr.inputs[3].default_value = .45; t.links.new(ao.outputs['AO'], cr.inputs[0]); t.links.new(_mix(t, tuple(c*.3 for c in col), base, cr.outputs[0], 'MIX'), inp)
    return m
def ripples():
    """A tangent-space normal map of wind ripples, built once as an image."""
    n = 512; y, x = np.mgrid[0:n, 0:n]/n*2*np.pi
    h = np.sin(9*y+1.3*np.sin(2*x)+.7*np.sin(3*x+y))+.35*np.sin(21*y+2*np.sin(3*x))+.12*np.sin(40*x+17*y)
    gx, gy = (np.roll(h,-1,1)-np.roll(h,1,1))*3, (np.roll(h,-1,0)-np.roll(h,1,0))*3
    v = np.dstack([-gx, -gy, np.ones_like(h)]); v /= np.linalg.norm(v, axis=2, keepdims=True)
    i = bpy.data.images.new('ripples', n, n, float_buffer=True, is_data=True); i.pixels.foreach_set(np.dstack([v*.5+.5, np.ones_like(h)]).astype('f').ravel()); i.update(); return i
def obj(me, m=None, loc=(0,0,0), rot=(0,0,0), s=(1,1,1), par=None):
    o = bpy.data.objects.new(me.name, me); C.objects.link(o); o.location = loc; o.rotation_euler = rot; o.scale = s; o.parent = par
    if m and not me.materials: me.materials.append(m)
    return o
def prim(kind, smooth=True, **k):
    bm = bmesh.new(); getattr(bmesh.ops, 'create_'+kind)(bm, **k); me = bpy.data.meshes.new(kind); bm.to_mesh(me); bm.free()
    if smooth: me.polygons.foreach_set('use_smooth', [True]*len(me.polygons))
    return me
def sph(m, loc, s, par=None, rot=(0,0,0)): return obj(prim('uvsphere', u_segments=32, v_segments=16, radius=1), m, loc, rot, s if hasattr(s,'__len__') else (s,)*3, par)
def box(m, loc, s, par=None, rot=(0,0,0), bevel=.06):
    o = obj(prim('cube', False, size=1), m, loc, rot, s, par); b = o.modifiers.new('b', 'BEVEL'); b.width = bevel; b.segments = 3; return o
def cyl(m, loc, r, h, par=None, rot=(0,0,0), r2=None): return obj(prim('cone', cap_ends=True, segments=32, radius1=r, radius2=r if r2 is None else r2, depth=h), m, loc, rot, (1,1,1), par)
def limb(m, a, b, r, par=None, r2=None):
    a, b = Vector(a), Vector(b); d = b-a; o = cyl(m, (a+b)/2, r, d.length, par, r2=r2); o.rotation_euler = d.to_track_quat('Z','Y').to_euler(); return o
def subsurf(o, n=2): x = o.modifiers.new('Subdivision', 'SUBSURF'); x.levels = x.render_levels = n; return o
def copies(src, places):
    """Instancing: every copy shares one mesh."""
    for p, r, s in places:
        root = bpy.data.objects.new('i', None); C.objects.link(root); root.location = p; root.rotation_euler = (0,0,r); root.scale = (s,)*3
        for o in src:
            c = o.copy(); C.objects.link(c); c.parent = root
def groom(o, n, length, m, r=.012, children=12, feather=None):
    """Fur / feather groom on a particle hair system."""
    o.data.materials.append(m); md = o.modifiers.new('groom', 'PARTICLE_SYSTEM'); p = o.particle_systems[0].settings
    p.type = 'HAIR'; p.count = n; p.hair_length = length; p.material = len(o.data.materials)
    p.brownian_factor = .03
    if feather: p.render_type = 'OBJECT'; p.instance_object = feather; p.particle_size = length; p.use_advanced_hair = True; p.size_random = .3
    else: p.child_type = 'INTERPOLATED'; p.rendered_child_count = children; p.root_radius = r*100; p.radius_scale = .01; p.clump_factor = .3
def sky(elev, az=0, strength=.25, dust=1.5):
    """Physical sky: Rayleigh scattering gives the blue, and the red at low sun."""
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; t = w.node_tree; s = t.nodes.new('ShaderNodeTexSky')
    s.sky_type = 'MULTIPLE_SCATTERING'; s.sun_elevation = math.radians(elev); s.sun_rotation = math.radians(az); s.aerosol_density = dust; s.sun_size = math.radians(4); s.sun_intensity = .6
    hdri(t, s.outputs[0], strength, 'sunset' if elev < 12 else 'sunrise')
def hdri(t, col, strength, name, cover=.52, cloud=(7,7,7.4), glow=.12):
    """Blender's bundled CC0 HDRI lights and reflects; the camera sees the sky with procedural clouds."""
    n, L = t.nodes, t.links; bg = n['Background']; bg.inputs[1].default_value = strength
    e = n.new('ShaderNodeTexEnvironment'); e.image = bpy.data.images.load(os.path.join(bpy.utils.resource_path('LOCAL'), 'datafiles/studiolights/world', name+'.exr'))
    co = n.new('ShaderNodeTexCoord'); sp = n.new('ShaderNodeSeparateXYZ'); L.new(co.outputs['Generated'], sp.inputs[0])
    up = n.new('ShaderNodeMath'); up.operation = 'MAXIMUM'; up.inputs[1].default_value = .0; L.new(sp.outputs[2], up.inputs[0])
    ad = n.new('ShaderNodeMath'); ad.inputs[1].default_value = .16; L.new(up.outputs[0], ad.inputs[0])
    dv = n.new('ShaderNodeVectorMath'); dv.operation = 'DIVIDE'; L.new(co.outputs['Generated'], dv.inputs[0]); L.new(ad.outputs[0], dv.inputs[1])   # projects clouds on a flat layer
    ns = n.new('ShaderNodeTexNoise'); ns.inputs['Scale'].default_value = .9; ns.inputs['Detail'].default_value = 9; ns.inputs['Distortion'].default_value = .25; L.new(dv.outputs[0], ns.inputs[0])
    rp = n.new('ShaderNodeMapRange'); rp.interpolation_type = 'SMOOTHSTEP'; rp.inputs[1].default_value = cover; rp.inputs[2].default_value = cover+.2; rp.inputs[4].default_value = .85; L.new(ns.outputs[0], rp.inputs[0])
    mix = lambda a, b, f, mode='MIX': _mix(t, a, b, f, mode)
    lp = n.new('ShaderNodeLightPath'); seen = mix(col, cloud, rp.outputs[0]); lit = mix(col, e.outputs[0], glow/strength, 'ADD')
    L.new(mix(lit, seen, lp.outputs['Is Camera Ray']), bg.inputs[0])
def _mix(t, a, b, f, mode):
    m = t.nodes.new('ShaderNodeMix'); m.data_type = 'RGBA'; m.blend_type = mode; m.clamp_factor = False
    for i, v in ((6, a), (7, b), (0, f)):
        if hasattr(v, 'links'): t.links.new(v, m.inputs[i])
        else: m.inputs[i].default_value = (*v, 1) if hasattr(v, '__len__') else v
    return m.outputs[2]
def water(deep, crest, top):
    """Water shader: fresnel at IOR 1.333, crests lit through, foam from the wave simulation, two scales of ripples."""
    m = mat('water_sea', deep, .035); t = m.node_tree; n, L = t.nodes, t.links; p = n['Principled BSDF']; p.inputs['IOR'].default_value = 1.333
    g = n.new('ShaderNodeNewGeometry'); z = n.new('ShaderNodeSeparateXYZ'); L.new(g.outputs['Position'], z.inputs[0]); h = n.new('ShaderNodeMapRange'); h.inputs[1].default_value = -top*.2; h.inputs[2].default_value = top; L.new(z.outputs[2], h.inputs[0])
    a = n.new('ShaderNodeAttribute'); a.attribute_name = 'foam'; x = n.new('ShaderNodeTexNoise'); x.inputs['Scale'].default_value = 3.5; x.inputs['Detail'].default_value = 8; L.new(g.outputs['Position'], x.inputs[0])
    k = n.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; L.new(a.outputs['Fac'], k.inputs[0]); L.new(x.outputs[0], k.inputs[1]); f = n.new('ShaderNodeMapRange'); f.interpolation_type = 'SMOOTHSTEP'; f.inputs[1].default_value = .22; f.inputs[2].default_value = .6; L.new(k.outputs[0], f.inputs[0])
    L.new(_mix(t, _mix(t, deep, crest, h.outputs[0], 'MIX'), (.82,.88,.9), f.outputs[0], 'MIX'), p.inputs['Base Color']); ro = n.new('ShaderNodeMapRange'); ro.inputs[3].default_value = .035; ro.inputs[4].default_value = .6; L.new(f.outputs[0], ro.inputs[0]); L.new(ro.outputs[0], p.inputs['Roughness'])
    prev = None
    for sc_, st in ((1.6,.22),(7,.10)):
        q = n.new('ShaderNodeTexNoise'); q.inputs['Scale'].default_value = sc_; q.inputs['Detail'].default_value = 5; L.new(g.outputs['Position'], q.inputs[0]); b = n.new('ShaderNodeBump'); b.inputs['Strength'].default_value = st; b.inputs['Distance'].default_value = .25; L.new(q.outputs[0], b.inputs['Height'])
        if prev: L.new(prev.outputs[0], b.inputs['Normal'])
        prev = b
    L.new(prev.outputs[0], p.inputs['Normal']); return m
def haze(loc, size, density, col=(1,.9,.75)):
    """Volumetric light: a box of thin air that scatters the sun and the lamps."""
    m = bpy.data.materials.new('haze'); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); v = t.nodes.new('ShaderNodeVolumeScatter'); v.inputs['Color'].default_value = (*col, 1); v.inputs['Density'].default_value = density; v.inputs['Anisotropy'].default_value = .6
    o = t.nodes.new('ShaderNodeOutputMaterial'); t.links.new(v.outputs[0], o.inputs['Volume']); obj(prim('cube', smooth=False, size=1), m, loc, (0,0,0), size)
def flat(col, st=1):
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; b = w.node_tree.nodes['Background']; b.inputs[0].default_value = (*col, 1); b.inputs[1].default_value = st
def area(loc, tgt, e, s=3, col=(1,1,1)):
    l = bpy.data.lights.new('a', 'AREA'); l.energy = e; l.size = s; l.color = col; o = bpy.data.objects.new('a', l); C.objects.link(o); o.location = loc; o.rotation_euler = (Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
def cam(loc, tgt, lens=40, to=None, fstop=None):
    c = bpy.data.cameras.new('c'); c.lens = lens * (1 if W > H else .78); c.sensor_fit = 'VERTICAL'; c.sensor_height = 24 if W > H else 36; o = bpy.data.objects.new('c', c); C.objects.link(o); sc.camera = o
    t = bpy.data.objects.new('t', None); C.objects.link(t); t.location = tgt; k = o.constraints.new('TRACK_TO'); k.target = t; o.location = loc
    if fstop: c.dof.use_dof = True; c.dof.focus_object = t; c.dof.aperture_fstop = fstop
    if to: o.keyframe_insert('location', frame=1); o.location = to; o.keyframe_insert('location', frame=max(frames, 2))
def ground(m, size=200, n=120, amp=.3, freq=.15, z=0, fn=None, tile=0):
    """tile > 0 adds the ripple normal map, repeating every `tile` metres."""
    me = prim('grid', x_segments=n, y_segments=n, size=size/2)
    for v in me.vertices: v.co.z = z + (fn(v.co) if fn else noise.noise(v.co*freq)*amp)
    if tile:
        uv = me.uv_layers.new(name='UVMap')
        for l in me.loops: uv.data[l.index].uv = me.vertices[l.vertex_index].co.xy/tile
        t = m.node_tree; i = t.nodes.new('ShaderNodeTexImage'); i.image = ripples(); nm = t.nodes.new('ShaderNodeNormalMap'); nm.inputs[0].default_value = .7; t.links.new(i.outputs[0], nm.inputs[1])
        for b in t.nodes:
            if b.type == 'BUMP': t.links.new(nm.outputs[0], b.inputs['Normal'])
    return obj(me, m)
def stars(n=500, r=90):
    s = obj(prim('icosphere', subdivisions=1, radius=1), mat('star', (1,.95,.8), emit=6)); s.location = (0,0,-50)
    pts = []
    for _ in range(n):
        a = random.uniform(0, 6.28); e = random.uniform(.08, 1.3); pts.append(((r*math.cos(a)*math.cos(e), r*math.sin(a)*math.cos(e), r*math.sin(e)), 0, random.uniform(.05,.16)))
    s.location = (0,0,0); copies([s], pts); s.hide_render = True
def ark(par=None):
    wood = mat('hull', (.36,.17,.07), .55, wood=True, scale=2.2); dark = mat('trim', (.16,.07,.03), .5)
    bm = bmesh.new(); N, M = 48, 24; g = []
    for i in range(N+1):
        u = i/N*2-1; w = 1.75*max(0, 1-abs(u)**2.6)**.6+.02; top = 1.3+1.1*abs(u)**3; bot = -1.0+1.1*abs(u)**4
        g.append([bm.verts.new((5.2*u*(1+.06*math.sin(a/M*math.pi*0)), -w*math.copysign(abs(math.cos(a/M*math.pi))**.55, math.cos(a/M*math.pi)), top-(top-bot)*abs(math.sin(a/M*math.pi))**.8)) for a in range(M+1)])
    for i in range(N):
        for j in range(M): bm.faces.new((g[i][j], g[i+1][j], g[i+1][j+1], g[i][j+1]))
        bm.faces.new((g[i][0], g[i][M], g[i+1][M], g[i+1][0]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); me = bpy.data.meshes.new('hull'); bm.to_mesh(me); bm.free()
    me.polygons.foreach_set('use_smooth', [True]*len(me.polygons))
    root = bpy.data.objects.new('ark', None); C.objects.link(root); root.parent = par
    obj(me, wood, par=root)
    for z, k in ((.35,1.0),(.95,1.02)):       # rubbing strakes
        for sgn in (-1, 1):
            p = [(5.05*u, sgn*(1.77*max(0,1-abs(u)**2.6)**.6)*k*(.97 if z < .5 else 1), z+1.0*abs(u)**3) for u in [i/15-1 for i in range(31)]]
            for a, b in zip(p[1:-2], p[2:-1]): limb(dark, a, b, .07, root)
    box(wood, (-.2,0,1.85), (5.2,2.1,1.3), root); box(wood, (-.2,0,2.95), (3.6,1.6,1), root)
    for z, l, w in ((2.55,5.8,1.55),(3.55,4.2,1.25)):
        for s in (-1,1): box(dark, (-.2, s*w*.45, z+.12), (l, w*1.02, .1), root, rot=(-s*.38,0,0), bevel=.02)
    gl = mat('win', (1,.62,.22), emit=5)
    for x in range(-2, 3):
        for s in (-1,1): box(gl, (x*.95-.2, s*1.06, 1.85), (.34,.05,.42), root, bevel=.02)
    for x in range(-1, 2):
        for s in (-1,1): box(gl, (x*.95-.2, s*.81, 2.95), (.3,.05,.36), root, bevel=.02)
    return root
def palm():
    tr = mat('trunk', (.28,.17,.09), .9, bump=.8); lf = mat('leaf', (.10,.28,.06), .5); o = []
    for i in range(7): o.append(cyl(tr, (.05*i*i*.3, 0, .35+i*.62), .17-.01*i, .68, r2=.13-.01*i))
    for k in range(11):
        a = k*6.283/11; me = prim('grid', x_segments=10, y_segments=2, size=1)
        for v in me.vertices:
            t = (v.co.x+1)/2; w = .28*math.sin(math.pi*min(1,t*.95+.04)); y = v.co.y*w; x = t*2.3; z = .6*t-1.7*t*t-abs(y)*.6
            v.co = (x*math.cos(a)-y*math.sin(a), x*math.sin(a)+y*math.cos(a), z)
        o.append(obj(me, lf, (.55,0,4.45)))
    return o
def eyes(bk, pts, r, par=None):
    wh = mat('gl', (1,1,1), .2, emit=1)
    for p in pts: sph(bk, p, r, par); sph(wh, (p[0]+r*.45, p[1]+(.5 if p[1] > 0 else -.5)*r, p[2]+r*.5), r*.28, par)
def sheep(loc, rot=0, s=1):
    root = bpy.data.objects.new('s', None); C.objects.link(root); root.location = loc; root.rotation_euler = (0,0,rot); root.scale = (s,)*3
    w = mat('wool', (.86,.82,.74), .95); k = mat('face', (.10,.07,.06), .6)
    b = subsurf(sph(w, (0,0,.85), (.62,.45,.45), root), 1); groom(b, 2200, .13, w, .02, 14)
    sph(k, (.68,0,1.1), (.24,.18,.2), root); t = sph(w, (.56,0,1.25), (.2,.2,.16), root); groom(t, 500, .07, w, .02, 10)
    for y in (-.2,.2): sph(k, (.6,y*1.15,1.15), (.06,.13,.05), root); eyes(mat('e',(.9,.9,.9),.2), [(.86,y*.5,1.17)], .045, root); sph(k,(.9,y*.5,1.17),.022,root)
    for x in (-.33,.33):
        for y in (-.2,.2): limb(k, (x,y,.55), (x,y,0), .065, root)
def elephant(loc, rot=0, s=1):
    root = bpy.data.objects.new('e', None); C.objects.link(root); root.location = loc; root.rotation_euler = (0,0,rot); root.scale = (s,)*3
    g = mat('eleph', (.30,.33,.38), .8, bump=.25, scale=9); bk = mat('bk', (.01,.01,.01), .2); iv = mat('iv', (.9,.85,.72), .35)
    sph(g, (0,0,1.5), (1.05,.78,.8), root); sph(g, (1.1,0,1.95), (.55,.5,.55), root)
    p = [(1.5,0,1.8),(1.78,0,1.45),(1.85,0,1.05),(1.9,0,.7),(2.1,0,.5)]
    for i,(a,b) in enumerate(zip(p,p[1:])): limb(g, a, b, .2-.03*i, root, .17-.03*i); sph(g, b, .17-.03*i, root)
    for y in (-1,1):
        sph(g, (.85,y*.62,2.0), (.12,.5,.55), root, (0,0,y*.5)); eyes(bk, [(1.5,y*.28,2.1)], .065, root); limb(iv, (1.5,y*.2,1.65), (1.9,y*.24,1.5), .06, root, .02)
        for x in (-.55,.55): limb(g, (x,y*.4,1.2), (x,y*.4,0), .26, root)
def giraffe(loc, rot=0, s=1):
    root = bpy.data.objects.new('g', None); C.objects.link(root); root.location = loc; root.rotation_euler = (0,0,rot); root.scale = (s,)*3
    y_ = mat('gir', (.80,.50,.16), .7); br = mat('spot', (.30,.12,.04), .7); bk = mat('bk', (.01,.01,.01), .2)
    sph(y_, (0,0,1.9), (.8,.42,.45), root); limb(y_, (.55,0,2.1), (1.15,0,3.9), .24, root, .14); sph(y_, (1.3,0,4.0), (.32,.16,.17), root); 
    for y in (-1,1):
        eyes(bk, [(1.32,y*.13,4.08)], .045, root); limb(br, (1.1,y*.07,4.1), (1.06,y*.08,4.35), .025, root); sph(br, (1.06,y*.08,4.37), .045, root)
        for x in (-.45,.45): limb(y_, (x,y*.22,1.7), (x,y*.22,0), .1, root, .08)
        for i in range(9): sph(br, (random.uniform(-.6,.6), y*.33, random.uniform(1.72,2.12)), (.11,.1,.09), root)
        for i in range(5): t = .1+i*.18; sph(br, (.55+.6*t, y*(.17-.07*t), 2.1+1.8*t), (.07,.05,.1), root)

def s_ark_build():
    sky(9, 60, .14); ground(mat('sand', (.62,.40,.21), .95, bump=.5, scale=3), amp=1.2, freq=.06, fn=lambda c: noise.noise(c*.06)*1.2*min(1,(c.length/18)**2), tile=5)
    a = ark(); a.location = (0,0,1.35); a.rotation_euler = (0,0,.25); w = mat('pole', (.45,.27,.12), .8, wood=True, scale=3)
    for x in range(-4,5,2):
        for s in (-1,1): limb(w, (x,s*3.1+x*.25,0), (x,s*2.2+x*.25,4.1), .07)
    for z in (1.5,3.0): box(w, (0,-2.75,z), (8.6,.6,.08), rot=(0,0,.25), bevel=.02)
    pl = box(w, (0,0,-5), (2.4,.3,.09), bevel=.02); copies([pl], [((random.uniform(4.2,6.8), -4.6+random.uniform(-.5,.5), 5.06+i*.1), random.uniform(-.2,.2), 1) for i in range(14)])
    limb(w, (-3.5,-5,.1), (-3.5,-5,.5), .32); limb(w, (-3.9,-5.1,.75), (-3,-4.9,.62), .045); box(mat('iron', (.35,.35,.38), .3, .9), (-3.0,-4.9,.64), (.2,.42,.2), rot=(0,0,.2))
    pm = palm(); copies(pm, [((x,y,0),random.uniform(0,6),random.uniform(.9,1.4)) for x,y in ((-10,7),(-13,4),(10,9),(13,5),(-8,14),(7,16),(16,12),(-16,12))]); [setattr(o,'hide_render',True) for o in pm]
    haze((0,5,9),(90,60,19),.004); cam((-7,-14,3.2), (0,0,2.4), 30, (-4,-13,3.4))
def s_ark_board():
    sky(28, 200, .11); ground(mat('grass', (.22,.34,.09), .95, bump=.6, scale=5), fn=lambda c: noise.noise(c*.07)*1.0*min(1,(c.length/16)**2))
    a = ark(); a.location = (1.2,2.6,1.1); w = mat('ramp', (.42,.24,.10), .8, wood=True, scale=3); box(w, (-4.8,.3,.8), (5.2,1.9,.12), rot=(0,-.42,.45), bevel=.03)
    for i,y in enumerate((-.45,.45)):
        sheep((-5.2+i*1.5,-3.6+i*.3,0), .25, .85); elephant((-.9+i*2.3,-2.9+i*.9,0), 2.9, .68); giraffe((4.4+y*2.2,-1.6+y*.8,0), 2.9, .85)
    bl = obj(prim('cone', radius1=.03, radius2=0, depth=.4, segments=4), mat('blade', (.20,.42,.08), .7)); copies([bl], [((random.uniform(-11,11),random.uniform(-9,9),.12),random.uniform(0,6),random.uniform(.5,1.1)) for _ in range(5000)]); bl.hide_render = True
    cam((-4.5,-13,3.0), (0,0,1.9), 30)
def ocean(amp, chop, col, size=90, t=1):
    me = prim('grid', x_segments=1, y_segments=1, size=1); o = obj(me, water(col, tuple(c*2.2+.008 for c in col), max(amp, .3))); m = o.modifiers.new('o', 'OCEAN'); m.geometry_mode = 'GENERATE'; m.size = .55; m.spatial_size = 50; m.repeat_x = m.repeat_y = 4; m.resolution = m.viewport_resolution = 14; m.wave_scale = amp; m.choppiness = chop; m.wind_velocity = 14
    o.location = (-50,-50,0); m.time = t; m.keyframe_insert('time', frame=1); m.time = t+frames/24*1.3; m.keyframe_insert('time', frame=max(2,frames))
    m.use_foam = True; m.foam_layer_name = 'foam'; m.foam_coverage = .25 if amp > 1 else 0
    for p in o.data.polygons: p.use_smooth = True
    return o
def s_storm():
    flat((.05,.075,.11), .8); t = sc.world.node_tree; hdri(t, (.035,.05,.075), .8, 'night', .42, (.11,.14,.18), .25); ocean(2.4, 1.1, (.012,.05,.07)); a = ark()
    for f in range(1, frames+1, 4 if frames > 1 else 1):
        t = f/24; a.location = (0,0,.55+.55*math.sin(t*1.5)); a.rotation_euler = (.13*math.sin(t*1.25+.6), .15*math.sin(t*1.5+1), .5+.03*math.sin(t)); a.keyframe_insert('location', frame=f); a.keyframe_insert('rotation_euler', frame=f)
    area((-14,16,16), (0,0,1), 7000, 8, (.6,.75,1)); area((-10,-14,9), (0,0,2), 1500, 6, (.6,.72,1)); cam((-5,-15,2.9), (0,0,2), 32, (-2.5,-13.4,2.7))
def s_judi():
    sky(5, 300, .16, 2)
    def h(c): d = (c-Vector((3,6,0))).length; return 6.6*math.exp(-(d/11)**2)*(1+.18*noise.noise(c*.45))+noise.noise(c*.2)*.7+18*math.exp(-((c.y-60)/16)**2)*abs(noise.noise(c*.045+Vector((3,1,0))))-1.0
    ground(mat('rock', (.33,.24,.17), .95, bump=.9, scale=1.6), 200, 300, fn=h); a = ark(); a.location = (2.6,4.8,5.75); a.rotation_euler = (.03,-.05,.35); o = ocean(.25, .5, (.02,.12,.16)); o.location.z = .2
    cam((-8,-16,3.6), (1.8,5,5.0), 30, (-10,-17,4.4))
def s_town():
    flat((.012,.02,.055), 1); stars(); ground(mat('sand', (.35,.25,.18), .95, bump=.5, scale=3), amp=.5); wl = mat('mud', (.50,.34,.22), .9, bump=.6, scale=4); gl = mat('win', (1,.55,.18), emit=7); dk = mat('door', (.16,.08,.04), .7, wood=True)
    h = [box(wl,(0,0,1.1),(2.4,2.2,2.2),bevel=.12), box(wl,(.4,.2,2.7),(1.3,1.3,1.1),bevel=.1), box(gl,(-.6,-1.1,1.4),(.35,.06,.45)), box(gl,(.5,-.46,2.8),(.3,.05,.4)), box(dk,(.5,-1.1,.65),(.6,.08,1.3))]
    copies(h, [((x*3.3+random.uniform(-.5,.5), y*3.6+(x%2)*1.0, 0), random.uniform(-.35,.35), random.uniform(.85,1.35)) for x in range(-5,6) for y in range(0,5)]); [setattr(o,'hide_render',True) for o in h]
    pm = palm(); copies(pm, [((x,y,0),random.uniform(0,6),1.15) for x,y in ((-5.5,-3),(6.5,-3.5),(9,-1),(-9,-1.5))]); [setattr(o,'hide_render',True) for o in pm]
    area((-18,-14,20), (0,4,0), 5200, 5, (.55,.68,1)); sph(mat('moon',(1,.93,.75),emit=5), (-22,70,32), 3.2); cam((-3,-13,4.2), (0,4,3.2), 28)
def robot_build():
    """Toy robot whose legs are solved with inverse kinematics."""
    o_ = mat('orange', (.95,.33,.05), .28); wh = mat('white', (.9,.9,.88), .3); dk = mat('dark', (.03,.035,.05), .25); mt = mat('metal', (.6,.62,.66), .25, 1); cy = mat('led', (.1,.9,1), emit=7)
    body = bpy.data.objects.new('robot', None); C.objects.link(body); subsurf(box(o_, (0,0,1.5), (.85,1.0,.95), body, bevel=.2), 1); subsurf(box(wh, (.02,0,2.45), (.85,1.15,.8), body, bevel=.22), 1); subsurf(box(dk, (.38,0,2.47), (.16,.92,.52), body, bevel=.07), 1)
    for y in (-.22,.22): sph(cy, (.46,y,2.5), (.03,.1,.13), body)
    limb(mt, (0,0,2.85), (0,0,3.15), .03, body); sph(o_, (0,0,3.2), .09, body); cyl(cy, (.45,0,1.6), .13, .05, body, (0,1.57,0))
    for y in (-1,1): sph(mt, (0,y*.58,1.8), .13, body); limb(wh, (0,y*.62,1.8), (.25,y*.72,1.25), .1, body); sph(o_, (.27,y*.73,1.2), .15, body)
    legs = []
    for y in (-.27,.27):
        ad = bpy.data.armatures.new('leg'); ar = bpy.data.objects.new('leg', ad); C.objects.link(ar); ar.parent = body; bpy.context.view_layer.objects.active = ar; bpy.ops.object.mode_set(mode='EDIT')
        t = ad.edit_bones.new('thigh'); t.head = (0,y,1.1); t.tail = (.06,y,.65); s = ad.edit_bones.new('shin'); s.head = t.tail; s.tail = (0,y,.2); s.parent = t; bpy.ops.object.mode_set(mode='OBJECT')
        ft = bpy.data.objects.new('foot', None); C.objects.link(ft); ft.location = (0,y,.2); subsurf(box(o_, (.1,0,-.09), (.52,.34,.2), ft, bevel=.07), 1)
        k = ar.pose.bones['shin'].constraints.new('IK'); k.target = ft; k.chain_count = 2
        for bn, r in (('thigh',.1),('shin',.085)):
            L = ad.bones[bn].length; c = cyl(mt, (0,-L/2,0), r, L, None, (1.5708,0,0)); c.parent = ar; c.parent_type = 'BONE'; c.parent_bone = bn; j = sph(wh, (0,-L,0), r*1.35); j.parent = ar; j.parent_type = 'BONE'; j.parent_bone = bn
        legs.append(ft)
    return body, legs
def s_robot():
    flat((.9,.8,.68), .35); wd = mat('floor', (.50,.27,.12), .35, wood=True, scale=.9); ground(wd, 40, 2, amp=0); box(mat('wall', (.28,.48,.52), .9), (0,7,5), (40,.3,10))
    body, legs = robot_build(); body.rotation_euler = (0,0,0); cols = [(.9,.15,.1),(.1,.35,.8),(.98,.75,.1),(.15,.6,.3)]
    b = [box(mat('blk%d'%i, c, .35), (0,0,0), (.7,.7,.7), bevel=.08) for i,c in enumerate(cols)]
    for i,o in enumerate(b):
        o.location = (0,0,-5); copies([o], [((random.uniform(-5,5), random.uniform(2.4,5.5), 5.35), random.uniform(0,1.5), 1) for _ in range(3)])
    lp = mat('lamp', (1,.72,.4), emit=9); ll = sph(lp, (0,0,-9), .16); copies([ll], [((x*1.25-8, 6.6, 15.2-.5*math.sin(x/12*math.pi*3)**2), 0, 1) for x in range(14)])
    T = 1.0                                         # seconds per full stride
    for f in range(1, frames+1, 2 if frames > 1 else 1):
        t = f/24; x = -2.6+t*.9; body.location = (x, 0, .03*abs(math.sin(t/T*2*math.pi))-.03); body.rotation_euler = (.05*math.sin(t/T*2*math.pi),0,0); body.keyframe_insert('location', frame=f); body.keyframe_insert('rotation_euler', frame=f)
        for i, ft in enumerate(legs):
            p = (t/T+i*.5) % 1; st = .9*T; base = -2.6+(t/T+i*.5-p)*st-i*.5*st
            # stance first half, swing second half, so a planted foot never slides
            q = 0 if p < .5 else (p-.5)*2; q = q*q*(3-2*q); ft.location = (base+st*.25+st*q, (-.27,.27)[i], .2+(.24*math.sin(q*math.pi) if p > .5 else 0)); ft.keyframe_insert('location', frame=f)
    area((-5,-6,8), (0,0,1), 900, 4, (1,.9,.75)); area((6,-3,5), (0,0,1), 300, 3, (.7,.85,1)); cam((1.2,-8.2,2.3), (-.3,0,1.55), 42, (2.2,-8,2.2), 2.0)
def s_room():
    flat((.9,.8,.68), .4); ground(mat('floor', (.50,.27,.12), .35, wood=True, scale=.9), 40, 2, amp=0); box(mat('wall', (.28,.48,.52), .9), (0,6,5), (40,.3,10)); box(mat('rug', (.55,.12,.10), 1, bump=1, scale=40), (0,1,.02), (11,6,.06))
    wd = mat('shelf', (.55,.32,.16), .5, wood=True, scale=3); [box(wd, (-6.5,5.5,z), (4,.8,.12)) for z in (2.2,3.6,5)]
    bk = [box(mat('bk%d'%i, c, .6), (0,0,-5), (.18,.55,.95), bevel=.02) for i,c in enumerate([(.7,.12,.1),(.1,.3,.55),(.85,.6,.15),(.12,.42,.25),(.45,.2,.5)])]
    for z in (2.26,3.66,5.06): 
        for i in range(13): copies([bk[random.randrange(5)]], [((-8.2+i*.24, 5.4, z+.48+5), 0, 1)])
    box(mat('sky', (.55,.8,1), emit=1.6), (4,5.82,4.6), (4,.06,3.2)); [box(wd, (4+x,5.75,4.6), (.14,.12,3.4)) for x in (-2,0,2)]; [box(wd, (4,5.75,4.6+z), (4.2,.12,.14)) for z in (-1.65,0,1.65)]
    sf = mat('sofa', (.78,.62,.36), .95, bump=.4, scale=30); subsurf(box(sf,(0,4,.8),(6,1.8,.9),bevel=.25),1); subsurf(box(sf,(0,4.9,1.7),(6,.7,1.9),bevel=.25),1); [subsurf(box(sf,(x,4,1.15),(.7,1.9,1.4),bevel=.25),1) for x in (-3.1,3.1)]
    body, legs = robot_build()                       # the fallen robot
    for o in [body]+legs: o.parent = None
    r = bpy.data.objects.new('r', None); C.objects.link(r); [setattr(o,'parent',r) for o in [body]+legs]; r.rotation_euler = (1.45,0,.6); r.location = (.2,-1.2,.5); r.scale = (.62,)*3
    area((-5,-6,9), (0,2,1), 1100, 4, (1,.9,.75)); area((4,4.5,5), (0,-2,0), 260, 3, (.75,.9,1)); cam((0,-10.5,3.2), (0,2,2.5), 32)
def s_mosque():
    sky(3.0, 215, .2, 2.5); wh = mat('marble', (.82,.76,.66), .4); gd = mat('gold', (1,.62,.18), .22, 1); gl = mat('win', (1,.58,.2), emit=6); ground(mat('court', (.50,.40,.30), .05), 200, 2, amp=0)
    box(wh,(0,6,2),(11,7,4)); subsurf(sph(wh,(0,6,4.6),(2.7,2.7,2.9)),1); cyl(wh,(0,6,4.2),2.75,1); limb(gd,(0,6,7.4),(0,6,8.5),.06); sph(gd,(0,6,7.9),.2); tor = []
    bpy.ops.mesh.primitive_torus_add(location=(0,6,8.85), rotation=(1.57,0,0), major_radius=.34, minor_radius=.07); bpy.context.object.data.materials.append(gd)
    for x in (-3.7,3.7): sph(wh,(x,5,4),(1.2,1.2,1.25))
    mn = [cyl(wh,(0,0,4.5),.55,9), cyl(wh,(0,0,7),.9,.25), cyl(wh,(0,0,9.1),.8,.25), cyl(wh,(0,0,9.9),.4,1.6), cyl(gd,(0,0,11.4),.5,1.5,r2=0)]; copies(mn, [((x,y,0),0,1) for x,y in ((-7,3),(7,3))]); [setattr(o,'hide_render',True) for o in mn]
    for x in range(-2,3): h = 2.3 if x else 2.9; box(gl,(x*2,2.47,h/2),(1,.06,h)); cyl(gl,(x*2,2.47,h),.5,.06,rot=(1.57,0,0))
    pm = palm(); copies(pm, [((x,y,0),random.uniform(0,6),1.1) for x,y in ((-10,0),(10,0),(-12,5),(12,5))]); [setattr(o,'hide_render',True) for o in pm]; area((-6,-12,8),(0,4,3),900,6,(1,.75,.5)); haze((0,4,9),(60,50,19),.005); cam((0,-17,2.2),(0,4,5.2),30)
def s_hoopoe():
    sky(22, 220, .09); ground(mat('field', (.16,.26,.07), .95), 300, 60, amp=3, freq=.05, z=-9); bo = mat('bird', (.58,.20,.06), .7); bk = mat('blk', (.02,.02,.02), .5); wh = mat('wht', (.9,.88,.82), .7); wd = mat('branch', (.25,.15,.08), .9, bump=1, scale=8)
    def feather(m, tip=None):
        me = prim('grid', x_segments=12, y_segments=2, size=1)
        for v in me.vertices: t = (v.co.x+1)/2; v.co = (t, v.co.y*.17*math.sin(math.pi*(t*.92+.05))**.7, .05*math.sin(t*3)-abs(v.co.y)*.03)
        me.materials.append(m)
        if tip: me.materials.append(tip); [setattr(p,'material_index',1) for p in me.polygons if p.center.x > .78]
        o = obj(me); o.location = (0,0,-20); return o
    b = subsurf(sph(bo,(0,0,0),(.95,.55,.6)),1); b.rotation_euler = (0,-.5,0); groom(b, 2600, .24, bo, feather=feather(bo)); h = subsurf(sph(bo,(.95,0,.95),(.38,.32,.34)),1); groom(h, 900, .12, bo, feather=feather(bo)); limb(bo,(.55,0,.35),(.9,0,.85),.36,r2=.28)
    limb(bk,(1.25,0,.97),(2.25,0,.72),.07,r2=.012); eyes(bk, [(1.18,-.24,1.06),(1.18,.24,1.06)], .075)
    cf = feather(bo, bk)
    for i in range(9): a = .45+i*.24; c = cf.copy(); C.objects.link(c); c.location = (.9+.12*math.cos(a),0,1.18+.08*math.sin(a)); c.rotation_euler = (1.5708,-a,0) if False else (0,-a,0); c.scale = (.85,1.4,1)
    for s in (-1,1):
        for i in range(12): m = bk if i%2 else wh; f = feather(m); f.location = (.25-i*.1, s*.56, .22-i*.045); f.rotation_euler = (s*1.25, .42, math.pi+s*.08); f.scale = (1.1,1.5,1)
    for i in range(5): f = feather(bk, wh); f.location = (-.75,0,-.35); f.rotation_euler = (0,.35,math.pi+(i-2)*.13); f.scale = (1.5,1.5,1)
    for y in (-.18,.18): limb(bk,(.1,y,-.5),(.15,y,-1.0),.04)
    limb(wd,(-4,.3,-1.35),(4,-.2,-1.0),.2,r2=.14); lf = obj(prim('uvsphere',u_segments=12,v_segments=6,radius=1), mat('leaf',(.16,.36,.07),.4), s=(.34,.14,.02)); copies([lf],[((random.uniform(-3.5,3.5),random.uniform(-.6,.7),random.uniform(-1.6,-.7)),random.uniform(0,6),random.uniform(.6,1.2)) for _ in range(60)]); lf.hide_render = True
    area((3,-6,4),(0,0,0),350,3,(1,.9,.75)); cam((2.2,-7.2,1.2),(.45,0,.55),62,fstop=1.2)
def s_ants():
    sky(20, 130, .12); ground(mat('sand', (.66,.43,.22), .95, bump=.8, scale=9), 60, 200, fn=lambda c: noise.noise(c*.5)*.28+noise.noise(c*2)*.05+(1.5*math.exp(-((c-Vector((2.6,5,0))).length/1.7)**2)), tile=2.2)
    a = mat('ant', (.22,.045,.02), .22); bk = mat('bk',(.01,.01,.01),.15); o = [sph(a,(-.42,0,.34),(.32,.22,.22)), sph(a,(0,0,.32),(.18,.13,.13)), sph(a,(.34,0,.4),(.2,.18,.17))]
    for y in (-1,1):
        o += [sph(bk,(.43,y*.13,.47),.05), limb(a,(.45,y*.07,.52),(.62,y*.16,.72),.014), limb(a,(.62,y*.16,.72),(.82,y*.2,.66),.014)]
        for x,d in ((-.1,-.22),(0,0),(.1,.24)): o += [limb(a,(x,y*.1,.3),(x+d*.6,y*.32,.46),.022), limb(a,(x+d*.6,y*.32,.46),(x+d,y*.5,.0),.018)]
    pl = [((-4.2+i*.62+random.uniform(-.1,.1), -2.0+i*.38+.25*math.sin(i*.8), .10+noise.noise(Vector((-4.2+i*.62,-2+i*.38,0))*.5)*.28), .52+random.uniform(-.2,.2), random.uniform(.55,.68)) for i in range(1,11)]; copies(o, pl+[((-.2,-2.9,.12),-.9,1.15)]); [setattr(x,'hide_render',True) for x in o]
    sph(mat('hole',(.02,.01,.005),1),(2.35,3.6,1.15),(.42,.16,.32)); gl = mat('leaf',(.2,.42,.08),.4); lf = sph(gl,(-.9,.1,.86),(.5,.28,.02),rot=(.2,.2,.5))
    st = subsurf(obj(prim('icosphere',subdivisions=2,radius=1), mat('stone',(.45,.4,.36),.9,bump=.8,scale=3), (0,0,0)),1); copies([st],[((random.uniform(-9,9),random.uniform(3,14),.1),random.uniform(0,6),random.uniform(.15,.6)) for _ in range(22)]); st.hide_render = True; cam((-2.4,-8.6,1.9),(-.3,0,.75),42,fstop=1.6)
def s_whale():
    flat((.0,.035,.07), .9); g = mat('whale', (.05,.11,.19), .42, bump=.3, scale=6); bl = mat('belly', (.5,.58,.62), .5, bump=.3, scale=5); b = prim('uvsphere', u_segments=64, v_segments=40, radius=1)
    b.materials.append(g); b.materials.append(bl)
    for v in b.vertices:
        x, y, z = v.co.z, v.co.y, v.co.x; t = (x+1)/2; w = 1.25*math.sin(math.pi*min(1,max(0,t))**.62)**.8+.06; r = math.hypot(y,z) or 1; v.co = (5*x, y/r*w*1.05, z/r*w*.95+.9*max(0,-x-.35)**2*2)
    for p in b.polygons: p.material_index = int(p.center.z < -.35 and p.center.x > -2)
    root = bpy.data.objects.new('w', None); C.objects.link(root); subsurf(obj(b, par=root),1); bk = mat('bk',(.01,.01,.01),.1)
    for s in (-1,1): eyes(bk,[(3.4,s*1.0,.05)],.11,root); sph(g,(1.9,s*1.65,-.7),(.5,1.1,.1),root,(s*-.5,0,s*-.5)); sph(g,(-5.5,s*.8,1.25),(.5,.95,.1),root,(0,.2,s*.5))
    root.rotation_euler = (0,-.16,-.35); root.location = (0,0,.2)
    bu = obj(prim('icosphere',subdivisions=3,radius=1), mat('bub',(.5,.8,1),.05,emit=.25)); copies([bu],[((random.uniform(-7,7),random.uniform(-4,4),random.uniform(-4,7)),0,random.uniform(.02,.1)) for _ in range(260)]); bu.hide_render = True
    ground(mat('bed',(.10,.22,.25),.9,bump=.6), 120, 100, amp=2, freq=.15, z=-5.5); ry = mat('ray',(.25,.65,.85),emit=.35); t = ry.node_tree; tr = t.nodes.new('ShaderNodeBsdfTransparent'); mx = t.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = .05; t.links.new(tr.outputs[0],mx.inputs[1]); t.links.new(t.nodes['Principled BSDF'].outputs[0],mx.inputs[2]); t.links.new(mx.outputs[0],t.nodes['Material Output'].inputs[0])
    for i in range(7): limb(ry,(-3+i*1.4,6,13),(-8+i*2.4,5,-6),.25,r2=1.1)
    area((-2,-3,12),(0,0,0),5200,5,(.45,.85,1)); area((8,-9,3),(1,0,0),900,4,(.4,.7,1)); haze((0,4,2),(40,30,20),.008,(.4,.8,1)); cam((4.5,-13,1.4),(.3,0,.4),36)
def s_dog():
    sky(32, 210, .12, 3); ground(mat('sand', (.68,.45,.24), .95, bump=.6, scale=4), amp=.35, freq=.2, tile=3.5); f = mat('fur', (.62,.36,.15), .85); wh = mat('furw', (.86,.74,.55), .85); bk = mat('bk',(.015,.01,.01),.2); st = mat('stone', (.52,.42,.32), .95, bump=.8, scale=4); wd = mat('wood', (.34,.19,.09), .8, wood=True)
    s = box(st,(0,0,-9),(.62,.34,.3),bevel=.07); copies([s],[((2.9+1.25*math.cos(a*.5236+r*.26),1.4+1.25*math.sin(a*.5236+r*.26),9.2+r*.31),a*.5236+r*.26+1.57,1) for a in range(12) for r in range(4)]); cyl(mat('hole',(.01,.01,.01),1),(2.9,1.4,1.12),1.0,.02)
    for x in (1.5,4.3): limb(wd,(x,1.4,0),(x,1.4,3.3),.1)
    limb(wd,(1.3,1.4,3.2),(4.5,1.4,3.2),.08); limb(mat('rope',(.6,.48,.28),1),(2.9,1.4,3.2),(2.9,1.4,1.7),.035)
    def part(l, sz, m, n, ln=.1, rot=(0,0,0)): groom(subsurf(sph(m,l,sz,rot=rot),1), n, ln, m, .012, 14)
    part((-1.5,0,1.0),(.85,.42,.45),f,2600,.14,(0,-.12,0)); part((-.62,0,1.5),(.44,.4,.4),f,1500,.1); part((-.22,0,1.38),(.28,.2,.17),wh,600,.05); sph(bk,(.06,0,1.47),.075); eyes(bk,[(-.3,-.2,1.62),(-.3,.2,1.62)],.07); sph(mat('tongue',(.85,.2,.2),.35),(-.05,0,1.2),(.14,.09,.03),rot=(0,.6,0))
    for y in (-1,1): part((-.72,y*.36,1.6),(.12,.08,.3),f,350,.08,(y*-.35,0,0)); [limb(f,(x,y*.22,.8),(x+.03,y*.22,.06),.1) for x in (-2.0,-1.0)]; [sph(wh,(x+.09,y*.22,.07),(.15,.1,.08)) for x in (-2.0,-1.0)]
    for i in range(6): part((-2.3-.1*i,0,1.2+.14*i),(.13,.11,.12),f,160,.1)
    lt = mat('leather',(.3,.13,.05),.5); subsurf(sph(lt,(.72,0,.22),(.5,.27,.2)),1); cyl(mat('water',(.25,.6,.8),.03),(.62,0,.405),.2,.02); pm = palm(); copies(pm,[((x,y,0),random.uniform(0,6),1.1) for x,y in ((-7,10),(7,12),(-3,16))]); [setattr(o,'hide_render',True) for o in pm]
    area((-4,-6,5),(0,0,1),350,3,(1,.9,.75)); cam((.5,-10.5,2.4),(.25,0,1.3),38,fstop=2.5)
def s_food():
    flat((.95,.82,.65), .45); ground(mat('table', (.42,.22,.10), .3, wood=True, scale=.9), 40, 2, amp=0); box(mat('wall',(.75,.52,.32),.95),(0,9,5),(40,.3,12)); cer = mat('ceramic',(.92,.9,.84),.12); blu = mat('blue',(.06,.22,.5),.15)
    pr = [(0,.05),(1.0,.05),(1.5,.25),(1.9,.42),(1.95,.46),(1.5,.32),(1.0,.13),(0,.12)]; bm = bmesh.new(); rings = [[bm.verts.new((r*math.cos(a*.0982),r*math.sin(a*.0982),z)) for a in range(64)] for r,z in pr[1:-1]]
    [bm.faces.new((p[a],p[(a+1)%64],q[(a+1)%64],q[a])) for p,q in zip(rings,rings[1:]) for a in range(64)]; bm.faces.new(rings[-1]); me = bpy.data.meshes.new('plate'); bm.to_mesh(me); bm.free(); me.polygons.foreach_set('use_smooth',[True]*len(me.polygons)); subsurf(obj(me,cer),1)
    bpy.ops.mesh.primitive_torus_add(location=(0,0,.45), major_radius=1.93, minor_radius=.035); bpy.context.object.data.materials.append(blu)
    d = [sph(mat('date%d'%i,c,.18,bump=.5,scale=14),(0,0,-9),(.34,.17,.16)) for i,c in enumerate([(.16,.05,.02),(.25,.09,.03),(.10,.03,.015)])]
    for k in range(34): q = random.choice(d); r = random.uniform(0,1.05); a = random.uniform(0,6.28); copies([q],[((r*math.cos(a),r*math.sin(a),9.3+.55*(1.15-r)*random.uniform(.3,1)),random.uniform(0,6),1)])
    cr = mat('crust',(.72,.40,.14),.7,bump=.6,scale=7)
    for i in range(3): subsurf(sph(cr,(-2.9,1.6,.16+i*.24),(1.3,1.25,.16),rot=(.04*i,.03,i)),1)
    gls = mat('glass',(.95,1,1),.02,trans=1); cyl(gls,(2.7,1.1,.85),.5,1.7,r2=.6); cyl(mat('milk',(.97,.95,.9),.3),(2.7,1.1,.68),.44,1.2,r2=.51); gr = mat('olive',(.28,.36,.06),.15); bw = sph(cer,(2.3,-1.5,.28),(.62,.62,.3)); ol = sph(gr,(0,0,-9),(.15,.13,.13)); copies([ol],[((2.3+random.uniform(-.38,.38),-1.5+random.uniform(-.38,.38),9.58+random.uniform(0,.12)),random.uniform(0,6),1) for _ in range(26)])
    area((-5,-3,7),(0,0,0),800,3,(1,.85,.65)); area((5,4,5),(0,0,0),260,2,(.8,.9,1)); cam((0,-7.6,4.4),(0,.1,.6),42,fstop=2.4)

globals()['s_'+name]()
r = sc.render; r.engine = 'CYCLES'; c = sc.cycles; c.samples = spp; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.use_adaptive_sampling = True; c.adaptive_threshold = .05; c.max_bounces = 5; c.device = 'CPU'
r.resolution_x, r.resolution_y = W, H; r.fps = 24; r.use_persistent_data = True; r.image_settings.file_format = 'PNG'
vt = [i.identifier for i in sc.view_settings.bl_rna.properties['view_transform'].enum_items_static] or []
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; sc.view_settings.exposure = {'storm':.7,'whale':-.3,'town':.35,'robot':0,'room':0,'food':0}.get(name, -.45)
sc.frame_start, sc.frame_end = 1, frames
r.filepath = out+('_####' if frames > 1 else ''); bpy.ops.render.render(animation=frames > 1, write_still=frames == 1)
