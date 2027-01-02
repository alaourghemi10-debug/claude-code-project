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
    if kind == 'cone': me.set_sharp_from_angle(angle=.8)
    return me
def sph(m, loc, s, par=None, rot=(0,0,0)): return obj(prim('uvsphere', u_segments=32, v_segments=16, radius=1), m, loc, rot, s if hasattr(s,'__len__') else (s,)*3, par)
def box(m, loc, s, par=None, rot=(0,0,0), bevel=.06):
    o = obj(prim('cube', False, size=1), m, loc, rot, s, par); b = o.modifiers.new('b', 'BEVEL'); b.width = bevel; b.segments = 3; return o
def cyl(m, loc, r, h, par=None, rot=(0,0,0), r2=None): return obj(prim('cone', cap_ends=True, segments=32, radius1=r, radius2=r if r2 is None else r2, depth=h), m, loc, rot, (1,1,1), par)
def limb(m, a, b, r, par=None, r2=None):
    a, b = Vector(a), Vector(b); d = b-a; o = cyl(m, (a+b)/2, r, d.length, par, r2=r2); o.rotation_euler = d.to_track_quat('Z','Y').to_euler(); return o
def subsurf(o, n=2): x = o.modifiers.new('Subdivision', 'SUBSURF'); x.levels = x.render_levels = n; return o
def copies(src, places):
    """Instancing: every copy shares one mesh; a source in several parts is first joined into one."""
    if len(src) > 1:
        bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); bm = bmesh.new(); mats = []
        for o in src:
            me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); me.transform(o.matrix_world); m = o.data.materials[0]
            if m not in mats: mats.append(m)
            me.polygons.foreach_set('material_index', [mats.index(m)]*len(me.polygons)); bm.from_mesh(me)
        me = bpy.data.meshes.new('joined'); bm.to_mesh(me); bm.free(); [me.materials.append(m) for m in mats]; src = [obj(me)]; src[0].hide_render = False; hide = src[0]
    else: hide = None
    for p, r, s in places:
        root = bpy.data.objects.new('i', None); C.objects.link(root); root.location = p; root.rotation_euler = (0,0,r); root.scale = (s,)*3
        for o in src:
            c = o.copy(); C.objects.link(c); c.parent = root
    if hide: hide.hide_render = True
def groom(o, n, length, m, r=.012, children=12, feather=None):
    """Fur / feather groom on a particle hair system."""
    o.data.materials.append(m); md = o.modifiers.new('groom', 'PARTICLE_SYSTEM'); p = o.particle_systems[0].settings
    p.type = 'HAIR'; p.count = n; p.hair_length = length; p.material = len(o.data.materials)
    p.brownian_factor = .03
    if feather: p.render_type = 'OBJECT'; p.instance_object = feather; p.particle_size = length; p.use_advanced_hair = True; p.size_random = .3
    else: p.child_type = 'INTERPOLATED'; p.rendered_child_count = children; p.root_radius = r*100; p.radius_scale = .01; p.clump_factor = .3
def sky(elev, az=0, strength=.25, dust=1.5, cloud=(7,7,7.4)):
    """Physical sky: Rayleigh scattering gives the blue, and the red at low sun."""
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; t = w.node_tree; s = t.nodes.new('ShaderNodeTexSky')
    s.sky_type = 'MULTIPLE_SCATTERING'; s.sun_elevation = math.radians(elev); s.sun_rotation = math.radians(az); s.aerosol_density = dust; s.sun_size = math.radians(4); s.sun_intensity = .6
    hdri(t, s.outputs[0], strength, 'sunset' if elev < 12 else 'sunrise', cloud=cloud)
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

# ---- volcano film (s7): one camera per spoken line, run as SCENE = volcano:p1 ... volcano:p11
def ik2(a, c, l1, l2, out):
    """Two-bone inverse kinematics: the knee between hip a and planted foot c, bending towards out."""
    a, c = Vector(a), Vector(c); d = c-a; L = min(d.length, (l1+l2)*.999); u = d.normalized(); x = (l1*l1-l2*l2+L*L)/(2*L)
    o = Vector(out); o = (o-u*o.dot(u)).normalized(); return a+u*x+o*math.sqrt(max(l1*l1-x*x, 0))
def span(o, a, b):
    """Points an existing limb of height 1 from a to b."""
    a, b = Vector(a), Vector(b); d = b-a; o.location = (a+b)/2; o.rotation_euler = d.to_track_quat('Z','Y').to_euler(); o.scale = (1,1,d.length)
def lava(n, scale, cover, stretch=None, rock=(.035,.028,.026)):
    """Black crust with molten cracks; returns the material, its heat dial and its flow dial."""
    m = mat(n, rock, .75); t = m.node_tree; N, L = t.nodes, t.links; p = N['Principled BSDF']; co = N.new('ShaderNodeTexCoord'); mp = N.new('ShaderNodeMapping'); L.new(co.outputs['Object'], mp.inputs[0])
    if stretch: mp.inputs['Scale'].default_value = stretch
    a = N.new('ShaderNodeTexNoise'); a.noise_dimensions = '4D'; a.inputs['Scale'].default_value = scale; a.inputs['Detail'].default_value = 7; a.inputs['Distortion'].default_value = .9; L.new(mp.outputs[0], a.inputs['Vector'])
    r = N.new('ShaderNodeValToRGB'); e = r.color_ramp.elements; e[0].position = cover; e[0].color = (0,0,0,1); e[1].position = cover+.2; e[1].color = (1,.4,.05,1)
    k = e.new(cover+.05); k.color = (.45,.012,.0,1); k = e.new(cover+.12); k.color = (1,.11,.004,1); L.new(a.outputs[0], r.inputs[0]); L.new(r.outputs[0], p.inputs['Emission Color'])
    b = N.new('ShaderNodeBump'); b.inputs['Strength'].default_value = .9; b.inputs['Distance'].default_value = .25; L.new(a.outputs[0], b.inputs['Height']); L.new(b.outputs[0], p.inputs['Normal'])
    return m, p.inputs['Emission Strength'], a.inputs['W']
def toy_car(loc, rot, s):
    """A talking toy car. face(mouth 0-3, fear 0-1, blink) poses it; its front is -Y."""
    R = bpy.data.objects.new('car', None); C.objects.link(R); R.location = loc; R.rotation_euler = (0,0,rot); R.scale = (s,)*3
    red = mat('paint', (.72,.02,.02), .22); q = red.node_tree.nodes['Principled BSDF'].inputs; q['Coat Weight'].default_value = 1; q['Coat Roughness'].default_value = .04
    blk = mat('tyre', (.02,.02,.022), .75); chrome = mat('chrome', (.85,.87,.9), .12, 1); wh = mat('eyew', (.95,.95,.95), .12); iris = mat('iris', (.04,.28,.62), .15); pu = mat('pupil', (.004,.004,.004), .05); cream = mat('cream', (.95,.86,.62), .3); gls = mat('glass', (.05,.10,.16), .04)
    subsurf(box(red, (0,0,.72), (1.5,2.5,.62), R, bevel=.24)); subsurf(box(red, (0,-.72,.93), (1.42,1.0,.34), R, bevel=.16)); subsurf(box(red, (0,.35,1.2), (1.22,1.25,.62), R, bevel=.24)); subsurf(box(gls, (0,-.28,1.24), (1.02,.14,.36), R, rot=(-.35,0,0), bevel=.06)); box(cream, (0,-.05,1.53), (.34,1.0,.03), R, bevel=.01)
    for x in (-.64,.64): box(gls, (x,.36,1.25), (.04,.8,.3), R, bevel=.02)
    wheels = []
    for x, y in ((-.78,-.78),(.78,-.78),(-.78,.8),(.78,.8)):
        w = bpy.data.objects.new('wheel', None); C.objects.link(w); w.parent = R; w.location = (x,y,.4)
        bpy.ops.mesh.primitive_torus_add(major_radius=.27, minor_radius=.14, rotation=(0,1.5708,0)); o = bpy.context.object; o.data.materials.append(blk); o.data.polygons.foreach_set('use_smooth', [True]*len(o.data.polygons)); o.parent = w
        cyl(chrome, (0,0,0), .2, .2, w, (0,1.5708,0)); cyl(red, (0,0,0), .08, .26, w, (0,1.5708,0)); wheels.append(w)
    eye = []
    for x in (-.36,.36):
        e = bpy.data.objects.new('eye', None); C.objects.link(e); e.parent = R; e.location = (x,-1.02,1.18); sph(wh, (0,0,0), .33, e); g = bpy.data.objects.new('gaze', None); C.objects.link(g); g.parent = e
        sph(iris, (0,-.235,0), (.17,.12,.17), g); sph(pu, (0,-.305,0), (.095,.06,.095), g); sph(mat('spark',(1,1,1),.1,emit=2), (.05,-.35,.06), .03, g)
        lid = sph(red, (0,.02,0), .35, e); br = limb(blk, (-.2,-.3,.42), (.2,-.3,.42), .045, e); eye.append((g, lid, br, 1 if x > 0 else -1))
    mouth = sph(mat('mouth', (.10,.008,.01), .5), (0,-1.27,.66), (.42,.1,.05), R); tongue = sph(mat('tongue', (.8,.14,.14), .35), (0,-1.31,.56), (.2,.08,.06), R); teeth = box(wh, (0,-1.34,.78), (.46,.06,.09), R, bevel=.03)
    bm = prim('uvsphere', u_segments=32, v_segments=16, radius=1); lip = obj(bm, chrome, (0,-1.235,.66), s=(.5,.1,.12), par=R)
    shape = {o: [v.co.copy() for v in o.data.vertices] for o in (mouth, lip)}
    def face(m, fear=0, look=(0,0), lids=0):
        h = (.035,.12,.19,.27)[m]; w = .42-.05*fear; bend = .17-.27*fear   # corners up when happy, down when scared
        for o, a, c in ((mouth, w, h), (lip, w+.06, h+.06)):
            o.scale = (1,1,1)
            for v, q in zip(o.data.vertices, shape[o]): v.co = (q.x*a, q.y*.1, q.z*c*(1-.45*q.x*q.x*(1-fear))+bend*(q.x*q.x-.35))
            o.data.update()
        tongue.location.z = .66-h*.55; tongue.scale = (w*.55,.08,h*.4); teeth.location.z = .66+h*.62; teeth.scale = (w*1.05,.06,h*.3)
        for o in (tongue, teeth): o.hide_render = m == 0
        for g, lid, br, sg in eye:
            g.rotation_euler = (look[1],0,look[0]); g.scale = (1-.25*fear,1,1-.25*fear); lid.rotation_euler = (0,0,0); lid.location = (0,.03+.03*(1-lids),.02+.24*(1-lids)); lid.scale = (.345,.345,.30)
            br.rotation_euler = (0,1.5708+sg*(.5*fear-.1),0); br.location = (0,-.2,.38+.03*fear)
    hand = []                                        # gloved arms solved with IK from shoulder to hand
    for sg in (-1,1):
        g = bpy.data.objects.new('hand', None); C.objects.link(g); g.parent = R; sph(wh, (0,0,0), (.15,.1,.16), g); [limb(wh, (d,0,.08), (d*1.9,-.01,.25), .045, g, .04) for d in (-.08,0,.08)]; limb(wh, (-sg*.1,0,0), (-sg*.24,-.02,.08), .045, g, .04)
        sph(wh, (sg*.76,-.45,.88), .1, R); hand.append((sg, limb(wh, (0,0,0), (0,0,1), .055, R), limb(wh, (0,0,0), (0,0,1), .05, R), sph(wh, (0,0,0), .057, R), g))
    def reach(to, tilt=0):
        for sg, up, fo, el, g in hand:
            a = Vector((sg*.76,-.45,.88)); c = Vector(to(sg)); e = ik2(a, c, .58, .58, (sg,.1,-.5)); span(up, a, e); span(fo, e, c); el.location = e; g.location = c; g.rotation_euler = (0, sg*tilt, 0)
    face.reach = reach
    return R, wheels, face
def bird(loc, rot, s, asleep=False):
    """Round talking bird with a feather groom, flapping wings and IK legs. pose(t, mouth, flap) moves it."""
    R = bpy.data.objects.new('bird', None); C.objects.link(R); R.location = loc; R.rotation_euler = (0,0,rot); R.scale = (s,)*3
    blue = mat('bblue', (.02,.30,.62), .6); cy = mat('bcyan', (.05,.55,.75), .6); yel = mat('byel', (1,.66,.12), .6); org = mat('beak', (1,.33,.02), .3); wh = mat('eyew', (.95,.95,.95), .1); pu = mat('pupil', (.004,.004,.004), .05)
    def feather(m):
        me = prim('grid', x_segments=10, y_segments=2, size=1)
        for v in me.vertices: u = (v.co.x+1)/2; v.co = (u, v.co.y*.2*math.sin(math.pi*(u*.92+.05))**.7, .05*math.sin(u*3)-abs(v.co.y)*.03)
        return obj(me, m, (0,0,-30))
    B = bpy.data.objects.new('bb', None); C.objects.link(B); B.parent = R
    b = subsurf(sph(blue, (0,0,1), (.72,.66,.78), B), 1); groom(b, 2200, .22, blue, feather=feather(blue)); be = subsurf(sph(yel, (0,-.2,.85), (.52,.52,.56), B), 1); groom(be, 900, .15, yel, feather=feather(yel))
    for x in (-.27,.27): sph(wh, (x,-.56,1.32), .25, B); sph(pu, (x*.85,-.78,1.32), .11, B, ) if not asleep else None; asleep and sph(cy, (x,-.58,1.33), .262, B); asleep and limb(pu, (x-.18,-.815,1.28), (x+.18,-.815,1.28), .02, B); sph(mat('spark',(1,1,1),.1,emit=2), (x*.85+.04,-.885,1.37), .03, B) if not asleep else None
    up = limb(org, (0,-.68,1.12), (0,-1.12,1.05), .15, B, r2=.02); lo = bpy.data.objects.new('jaw', None); C.objects.link(lo); lo.parent = B; lo.location = (0,-.66,1.07); limb(org, (0,0,0), (0,-.36,-.03), .12, lo, r2=.02)
    wing = []
    for sg in (-1,1):
        w = bpy.data.objects.new('wing', None); C.objects.link(w); w.parent = B; w.location = (sg*.62,.05,1.15)
        for i in range(9): f = feather(cy if i % 2 else blue); f.parent = w; f.location = (0,.08*i-.2,-.03*i); f.rotation_euler = (0,.15*sg*0+.1*i,(0 if sg > 0 else math.pi)+sg*(.1*i-.2)); f.scale = (.95-.05*i,1.5,1)
        wing.append((w, sg))
    for i in range(5): f = feather((cy, yel)[i % 2]); f.parent = B; f.location = (0,.05,1.66); f.rotation_euler = (0,-1.2-.12*(i-2),.5*(i-2)); f.scale = (.45,1.3,1)
    legs = [(sg, limb(org, (0,0,0), (0,0,1), .05, R), limb(org, (0,0,0), (0,0,1), .04, R), [limb(org, (sg*.26,-.02,.03), (sg*.26+d,-.3,.03), .035, R) for d in (-.13,0,.13)]) for sg in (-1,1)]
    def pose(t, m=0, flap=1):
        hop = .09*math.sin(t*(11 if flap else 2.2))*(1 if flap else .35); B.location = (0,0,.42+hop); B.rotation_euler = (0,.07*math.sin(t*9)*flap,0); lo.rotation_euler = (.28*m,0,0)
        for w, sg in wing: w.rotation_euler = (0, -sg*((.25+.95*math.sin(t*26)) if flap else -1.15), 0)
        for sg, th, sh, _ in legs: a = (sg*.24,0,.72+hop); c = (sg*.26,0,.04); k = ik2(a, c, .42, .42, (0,1,0)); span(th, a, k); span(sh, k, c)
    return R, pose
def fury(loc, s):
    """Anger itself as the villain: a lava-rock imp with flame hair and IK arms. pose(t, mouth, size, scared) drives it."""
    R = bpy.data.objects.new('fury', None); C.objects.link(R); R.location = loc
    skin, h, w = lava('furyskin', 1.7, .50, rock=(.07,.018,.012)); h.default_value = 5; blk = mat('furyblk', (.012,.004,.004), .6); eye = mat('furyeye', (1,.72,.05), .25, emit=1.6); pu = mat('pupil', (.004,.004,.004), .05); wh = mat('fang', (.95,.9,.78), .25); fl = mat('flame', (1,.16,.005), .6, emit=2.2); fy = mat('flamey', (1,.42,.03), .6, emit=3)
    b = subsurf(sph(skin, (0,0,1.15), (1.0,.85,1.12), R), 1)
    for v in b.data.vertices: v.co *= 1+.10*noise.noise(v.co*2.3)
    lids = []
    for x in (-.37,.37):
        sph(eye, (x,-.72,1.52), (.29,.2,.27), R); sph(pu, (x*.8,-.905,1.49), (.085,.05,.13), R); lids.append((limb(blk, (x-.3,-.86,1.80), (x+.3,-.86,1.80), .085, R), x))
    mouth = sph(mat('furymouth', (1,.16,.01), .5, emit=3), (0,-.80,.88), (.52,.14,.1), R); rim = sph(blk, (0,-.76,.88), (.6,.14,.16), R)
    fangs = [(limb(wh, (x,-.93,0), (x,-.94,-.12), .065, R, .035), x) for x in (-.33,-.12,.12,.33)]
    hair = []
    for i in range(15): a = i*2.4; rr = .09*i**.5*1.6; o = limb((fl, fy)[i % 2], (0,0,0), (0,0,1), .19, R, .0); hair.append((o, rr*math.cos(a), .1+rr*math.sin(a), random.uniform(.55,1.1), random.uniform(0,6)))
    arms = []
    for sg in (-1,1):
        g = bpy.data.objects.new('claw', None); C.objects.link(g); g.parent = R; subsurf(sph(skin, (0,0,0), .26, g), 1); arms.append((sg, limb(skin, (0,0,0), (0,0,1), .14, R), limb(skin, (0,0,0), (0,0,1), .13, R), g))
    def pose(t, m, size, scared=0):
        R.scale = (max(size,.001)*(1+.03*math.sin(t*11)), max(size,.001), max(size,.001)*(1-.03*math.sin(t*11))); R.rotation_euler = (0, .06*math.sin(t*4), .08*math.sin(t*2.3)); w.default_value = 7+t*.5
        hh = (.05,.15,.24,.34)[m]; mouth.scale = (.52,.14,hh); rim.scale = (.6,.14,hh+.07)
        for o, x in fangs: o.location.z = .88+hh*.72-.08
        for o, x in lids: o.rotation_euler = (0, 1.5708+(1 if x > 0 else -1)*(.5*scared-.42*(1-scared)), 0)
        for o, x, y, l, ph in hair: L = l*(1+.35*math.sin(t*13+ph)); span(o, (x,y,1.95), (x*1.5+.16*math.sin(t*8+ph), y, 2.0+L))
        for sg, up, fo, g in arms: a = Vector((sg*.85,-.1,1.25)); c = Vector((sg*(1.12+.05*math.sin(t*9)), -.45, .70+.06*math.sin(t*9+sg))) if scared < 1 else Vector((sg*.62, -.95, 1.35+.06*math.sin(t*30))); e = ik2(a, c, .72, .72, (sg,0,-.6)); span(up, a, e); span(fo, e, c); g.location = c; g.rotation_euler = (0, sg*.3, 0)
    return R, pose
def s_globe():
    """Map opening: a real Earth (NASA Blue Marble), the flight route drawing itself to Japan, then the dive.
    public/earth.jpg and earth-topo.png are example/img/earth-blue-marble.jpg and earth-topology.png of the npm package three-globe."""
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.002,.004,.012,1); stars(420); [setattr(o, 'location', -o.location) for o in list(C.objects) if o.type == 'EMPTY' and random.random() < .5]
    pub = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/public/'; P = lambda la, lo, d=1: Vector((math.cos(math.radians(la))*math.cos(math.radians(lo)), math.cos(math.radians(la))*math.sin(math.radians(lo)), math.sin(math.radians(la))))*d
    m = mat('earth', (.1,.2,.4), .55, metal=.001); t = m.node_tree; b = t.nodes['Principled BSDF']; tc = t.nodes.new('ShaderNodeTexCoord'); mp = t.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1,-1,1); t.links.new(tc.outputs['Object'], mp.inputs[0])
    im = []
    for f in ('earth.jpg', 'earth-topo.png'): i = t.nodes.new('ShaderNodeTexEnvironment'); i.image = bpy.data.images.load(pub+f); t.links.new(mp.outputs[0], i.inputs[0]); im.append(i)
    im[1].image.colorspace_settings.name = 'Non-Color'; t.links.new(_mix(t, im[0].outputs[0], (1.9,1.75,1.6), 1, 'MULTIPLY'), b.inputs['Base Color']); bp = t.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = .9; bp.inputs['Distance'].default_value = .03; t.links.new(im[1].outputs[0], bp.inputs['Height']); t.links.new(bp.outputs[0], b.inputs['Normal'])
    obj(prim('uvsphere', u_segments=192, v_segments=96, radius=1), m)
    a = bpy.data.materials.new('air'); a.use_nodes = True; T = a.node_tree; N, L = T.nodes, T.links; N.clear(); lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; rg = N.new('ShaderNodeMapRange'); rg.interpolation_type = 'SMOOTHSTEP'; rg.inputs[1].default_value = .55; rg.inputs[2].default_value = .9; rg.inputs[4].default_value = .6; L.new(lw.outputs['Facing'], rg.inputs[0])   # thin blue limb of air
    em = N.new('ShaderNodeEmission'); em.inputs[0].default_value = (.16,.45,1,1); em.inputs[1].default_value = 1.6; tr = N.new('ShaderNodeBsdfTransparent'); mx = N.new('ShaderNodeMixShader'); L.new(rg.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], N.new('ShaderNodeOutputMaterial').inputs['Surface']); obj(prim('uvsphere', u_segments=128, v_segments=64, radius=1.025), a)
    A, J = P(25,42), P(35.36,138.73); om = A.angle(J); way = lambda u: (A*math.sin((1-u)*om)+J*math.sin(u*om))/math.sin(om)*(1.004+.16*math.sin(math.pi*u))
    gold = mat('route', (1,.62,.05), .4, emit=3.5); dots = [(limb(gold, way(i/90), way((i+.62)/90), .0065), i/90) for i in range(90)]
    Pn = bpy.data.objects.new('plane', None); C.objects.link(Pn); wh = mat('hull', (.92,.94,.97), .25); rd = mat('tail', (.9,.06,.08), .3)
    subsurf(sph(wh, (0,0,0), (.16,.62,.16), Pn), 1); box(wh, (0,.02,0), (1.25,.24,.035), Pn, bevel=.01); box(rd, (0,-.52,.17), (.04,.2,.3), Pn, bevel=.01); box(wh, (0,-.52,.04), (.46,.14,.03), Pn, bevel=.01); [cyl(rd, (x,.1,-.07), .055, .22, Pn, rot=(1.5708,0,0)) for x in (-.33,.33)]; sph(mat('glass', (.02,.05,.1), .1), (0,.44,.075), (.09,.1,.06), Pn)
    Q = bpy.data.objects.new('pin', None); C.objects.link(Q); Q.rotation_euler = J.to_track_quat('Z','Y').to_euler(); pr = mat('pin', (1,.03,.05), .25, emit=.5); cyl(pr, (0,0,.5), .02, 1, Q, r2=.27); sph(pr, (0,0,1.12), .33, Q); sph(mat('dot', (1,1,1), .3, emit=1), (0,0,1.12), (.14,.14,.36), Q)
    l = bpy.data.lights.new('sun', 'SUN'); l.energy = 4.2; l.angle = .01; so = bpy.data.objects.new('sun', l); C.objects.link(so); so.rotation_euler = P(34,92).to_track_quat('Z','Y').to_euler()
    cam(P(24,62,5), (0,0,0), 46); co = sc.camera; tg = co.constraints[0].target; ease = lambda q: q*q*(3-2*q)
    def step(f):
        q = f/max(frames-1, 1); u = ease(min(1, max(0, (q-.06)/.66))); z = max(0, (q-.70)/.30)**2.0
        la, lo = 22+(35.36-22)*ease(min(1, q/.8)), 58+(138.73-58)*ease(min(1, q/.8)); d = 4.5-.7*ease(min(1, q/.7)); d = 1+(d-1)*(.17/(d-1))**z; co.location = P(la-9*(1-z)*.6, lo, d); tg.location = P(la, lo)*(.0+.9*min(1, z*3)); co.data.clip_start = .001
        for o, i in dots: o.hide_render = i > u-.015 or z > .9
        p = way(u); n = p.normalized(); fw = (way(min(1, u+.01))-way(max(0, u-.01))).normalized(); rt = fw.cross(n).normalized(); from mathutils import Matrix; Pn.matrix_world = Matrix.Translation(p+n*.025) @ Matrix((rt, fw, rt.cross(fw))).transposed().to_4x4() @ Matrix.Scale(.36*(1-.5*u), 4); Pn.hide_render = u > .985
        for c_ in Pn.children: c_.hide_render = u > .985
        g = min(1, max(0, (u-.9)/.1)); g = g*(1+.5*math.sin(g*math.pi)); Q.location = J*1.0; Q.scale = (max(.0001, .16*g*min(1, (d-1)/2.2)),)*3
    return step
def traffic():
    """Mountain road with cartoon traffic in two lanes (Japan drives on the left). Returns drive(t)."""
    tar = mat('tar', (.05,.05,.058), .8, bump=.4, scale=14); wl = mat('line', (.9,.9,.86), .6); tyre = mat('tyre', (.012,.012,.014), .7); gl = mat('pane', (.05,.10,.16), .08); wh = mat('eyew', (.95,.95,.95), .12); pu = mat('eyep', (.01,.01,.012), .06)
    box(tar, (0,9.8,.28), (160,3.0,.62), bevel=.02); [box(wl, (x*2.4,9.8,.597), (1.2,.09,.01), bevel=.002) for x in range(-16,17)]; [box(wl, (0,y,.597), (160,.07,.01), bevel=.002) for y in (8.45,11.15)]
    fleet = []
    for i, (col, L, h, lane, x0, v) in enumerate((((.02,.33,.85),2.1,.62,0,4,4.6), ((1,.60,.03),3.7,1.35,1,-9,3.6), ((.03,.60,.30),2.0,.60,1,1,3.6), ((.95,.95,.97),2.1,.62,0,13,4.6), ((.62,.10,.72),2.0,.66,0,-6,4.6), ((.95,.22,.05),2.2,.6,1,11,3.6))):
        R = bpy.data.objects.new('v', None); C.objects.link(R); d = 1 if lane else -1; pt = mat('paint%d' % i, col, .22); bus = h > 1
        box(pt, (0,0,.32+h/2), (L,1.05,h), R, bevel=.16)
        if bus: [box(gl, (x,0,1.18), (.62,1.08,.5), R, bevel=.06) for x in (-1.2,-.42,.36)]
        else: box(pt, (-d*.12,0,.32+h+.22), (L*.58,.92,.56), R, bevel=.16); box(gl, (-d*.12,0,.32+h+.20), (L*.48,.96,.34), R, bevel=.08)
        wheels = [cyl(tyre, (x,y,.28), .28, .2, R, rot=(1.5708,0,0)) for x in (-L*.3,L*.3) for y in (-.5,.5)]
        for x in (.60,.95): sph(wh, (d*(L/2-.95+x*.62),-.50,.42+h*.72), (.19,.12,.22), R); sph(pu, (d*(L/2-.95+x*.62)+d*.05,-.605,.42+h*.72), (.085,.04,.11), R)
        fleet.append((R, d, x0, v, lane, i))
    def drive(t):
        for R, d, x0, v, lane, i in fleet: R.location = ((x0+d*v*t+22) % 44-22, 10.5 if lane else 9.1, .59+.03*abs(math.sin(t*9+i))); R.rotation_euler = (0, .012*math.sin(t*9+i), 0)
    return drive
def volcano(sh):
    fam = sh[0] == 'q'; k = 18 if fam else int(sh[1:]); trip = 17 <= k <= 19; roll = fam and int(sh[1:]) in (1,2,3,4,5,22); green = 9 <= k <= 11 or trip; calm = k == 8; import json
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); mth = json.load(open(here+'/src/mouths.json')).get(sh, ''); talk = lambda f: int(mth[f]) if f < len(mth) else 0
    T8 = json.load(open(here+'/src/timings.json')); spell = round((T8.get('p13',2.4)+.15)*24); melt = (spell+round((T8.get('p16',2)+.15)*24))/24
    if calm: mth = '0'*spell+json.load(open(here+'/src/mouths.json')).get('p16', '')   # the dhikr is said first, then the villain melts
    sky(34 if green else 3, 150 if green else 200, .16 if green else .10, 1.2 if green else 5, (7,7,7.4) if green else (5,2.6,2.2) if calm else (1.5,.34,.16)); sun = next(n for n in sc.world.node_tree.nodes if n.type == 'TEX_SKY')
    heats, flows = [], []
    def hot(*a, **q): m, h, w = lava(*a, **q); heats.append(h); flows.append(w); return m
    # the mountain: a ridged cone with a real crater, molten streams follow its slopes
    bm = bmesh.new(); NA, NR = 160, 70; rings = []
    for j in range(NR+1):
        u = j/NR; r = 1.6+u*19
        rings.append([bm.verts.new((r*math.cos(a), r*math.sin(a), 15.5*(1-u)**1.55-(1.6 if j == 0 else 0)+(.9*noise.noise(Vector((math.cos(a)*5, math.sin(a)*5, u*2.5)))+.35*noise.noise(Vector((math.cos(a)*14, math.sin(a)*14, u*9))))*(.35+1.5*u*(1-u)*2))) for a in (i*2*math.pi/NA for i in range(NA))])
    for p, q in zip(rings, rings[1:]):
        for i in range(NA): bm.faces.new((p[i], p[(i+1)%NA], q[(i+1)%NA], q[i]))
    me = bpy.data.meshes.new('mount'); bm.to_mesh(me); bm.free(); me.polygons.foreach_set('use_smooth', [True]*len(me.polygons))
    side = mat('mountgreen', (.13,.24,.07), .9, bump=.8, scale=2) if green else hot('mount', .62, .55, (1,1,.16), (.05,.038,.034)); obj(me, side, (2.0,31,-1.4))
    TOP = Vector((2.0,31,13.9))
    if trip:                                         # snow cap, dark forest slopes
        t_ = side.node_tree; b_ = t_.nodes['Principled BSDF']; ge = t_.nodes.new('ShaderNodeNewGeometry'); sp_ = t_.nodes.new('ShaderNodeSeparateXYZ'); t_.links.new(ge.outputs['Position'], sp_.inputs[0]); nz = t_.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = .9; nz.inputs['Detail'].default_value = 9; t_.links.new(ge.outputs['Position'], nz.inputs['Vector'])
        ma = t_.nodes.new('ShaderNodeMath'); ma.operation = 'MULTIPLY_ADD'; ma.inputs[1].default_value = 7; t_.links.new(nz.outputs[0], ma.inputs[0]); t_.links.new(sp_.outputs['Z'], ma.inputs[2]); mr = t_.nodes.new('ShaderNodeMapRange'); mr.inputs[1].default_value = 10.2; mr.inputs[2].default_value = 11.4; t_.links.new(ma.outputs[0], mr.inputs[0]); t_.links.new(_mix(t_, (.075,.13,.17), (.93,.96,1), mr.outputs[0], 'MIX'), b_.inputs['Base Color'])
    if not green: sph(mat('throat', (1,.28,.03), emit=9), TOP-Vector((0,0,1.2)), (1.7,1.7,.5))
    # foreground ledge and what lies beyond it
    edge = lambda c: (-2.6*max(0, min(1, (c.y-1.7-.5*noise.noise(Vector((c.x*.8,0,0))))/.5)))+.10*noise.noise(c*.9)+.05*noise.noise(c*3)
    if green:
        gr = mat('meadow', (.10,.22,.035), .95, bump=.6, scale=5); ground(gr, 90, 160, fn=lambda c: .35*noise.noise(c*.12)*min(1, abs(c.y)/8)*(not fam)+.03*noise.noise(c*2))
        bl = prim('cone', cap_ends=False, segments=4, radius1=.03, radius2=0, depth=.4); g1 = obj(bl, mat('blade', (.16,.38,.05), .5)); tuft = []
        for i in range(9): o = g1.copy(); C.objects.link(o); o.location = (random.uniform(-.14,.14),random.uniform(-.14,.14),.16); o.rotation_euler = (random.uniform(-.5,.5),random.uniform(-.5,.5),0); tuft.append(o)
        g1.hide_render = True
        spread = lambda n, y0, y1: [((x*(.4+.09*(y+8)),y,0), random.uniform(0,6), random.uniform(.5,1.05)) for x, y in ((random.uniform(-9,9), y0+(y1-y0)*random.random()**1.6) for _ in range(n)) if abs(x*(.4+.09*(y+8))) > 1.9 or not -3.4 < y < 1.5] if not fam else [((x,y,0), random.uniform(0,6), random.uniform(.5,1.05)) for x, y in ((random.uniform(-9,9), random.uniform(-46,16)) if roll else (random.uniform(-8,8), random.uniform(-2.7,18)) for _ in range(n*(2 if roll else 1))) if (abs(x) > 2.45 if roll else y > 3.4 or (y < -1.45 and n > 900))]
        copies(tuft, spread(1100, -4.5, 20)); [setattr(o,'hide_render',True) for o in tuft]
        for col in ((.95,.12,.2),(1,.72,.05),(.95,.95,.98),(.55,.2,.85)):
            pm = mat('petal%.2f%.2f' % col[:2], col, .5); fl = [limb(mat('stem',(.1,.35,.06),.6), (0,0,0), (0,0,.42), .014), sph(mat('heart',(1,.7,.05),.6), (0,-.03,.44), (.055,.04,.055))]+[sph(pm, (.1*math.cos(a),-.01,.44+.1*math.sin(a)), (.07,.02,.045), rot=(0,-a,0)) for a in (i*2*math.pi/6 for i in range(6))]
            copies(fl, [(p, r*.15, s*1.25) for p, r, s in spread(120, -4, 16)]); [setattr(o,'hide_render',True) for o in fl]
        # cherry trees: instanced, blossom on subdivided puffs
        bark = mat('bark', (.10,.05,.035), .9, bump=.8, scale=9); pk = mat('blossom', (.95,.27,.46), .75, bump=1, scale=9); pk2 = mat('blossom2', (1,.50,.66), .75, bump=1, scale=9); tr_ = [limb(bark, (0,0,0), (.1,0,1.3), .17, r2=.11), limb(bark, (.1,0,1.2), (-.7,.1,2.3), .1, r2=.05), limb(bark, (.1,0,1.2), (.85,0,2.2), .1, r2=.05), limb(bark, (.1,0,1.3), (.1,.2,2.5), .09, r2=.05)]
        for i in range(17):
            a = i*2.4; rr = 1.45*((i+.5)/17)**.5; me_ = prim('icosphere', subdivisions=4, radius=1)
            for v in me_.vertices: v.co *= 1+.30*noise.noise(v.co*2.6+Vector((i,0,0)))+.16*noise.noise(v.co*7)
            tr_.append(obj(me_, (pk, pk2)[i % 2], (rr*math.cos(a), rr*math.sin(a)*.8, 2.95-.45*rr+.3*math.sin(i*3.1)), (0,0,i), (.62,.58,.5)))
        copies(tr_, [(Vector(p), r_, s_) for p, r_, s_ in (((-3.5,2.4,0),.3,1.25),((3.9,3.4,0),2.2,1.3),((-5.4,6.5,0),1.1,1.35),((6.4,8,0),4,1.4),((-7.6,11.5,0),5,1.5),((3.9,13,0),3,1.2),((9,14,0),2,1.5),((-4.4,16,0),.5,1.3))] if not fam else [(Vector((sg*random.uniform(3.9,7), y, 0)), y, random.uniform(1.1,1.5)) for y in range(-44,16,5) for sg in (-1,1)] if roll else [(Vector(p), r_, 1.25) for p, r_ in (((-4.6,6.5,0),1.1),((5.2,7.5,0),4),((-7.6,11.5,0),5),((9,14,0),2))]); [setattr(o,'hide_render',True) for o in tr_]
    else:
        ground(hot('basalt', .9, .60), 40, 200, fn=edge); lk = hot('lake', .55, .47); ground(lk, 900, 2, amp=0, z=-1.5)
        st = subsurf(obj(prim('icosphere', subdivisions=2, radius=1), mat('stone', (.07,.06,.06), .85, bump=1, scale=3)), 1)
        for v in st.data.vertices: v.co *= 1+.35*noise.noise(v.co*1.7)
        copies([st], [((random.choice((-1,1))*random.uniform(2.3,7),random.uniform(-2,1.6),.05),random.uniform(0,6),random.uniform(.12,.55)) for _ in range(60)]+[((random.uniform(-14,14),random.uniform(6,18),-1.5),random.uniform(0,6),random.uniform(.3,1.5)) for _ in range(34)]); st.hide_render = True
    # fountain and ash: instanced, ballistic, re-posed every frame
    drop = prim('icosphere', subdivisions=2, radius=1); dm = mat('drop', (1,.24,.02), emit=12); ash = prim('icosphere', subdivisions=4, radius=1)
    for v in ash.vertices: v.co *= 1+.28*noise.noise(v.co*2.1)+.12*noise.noise(v.co*5)
    am = mat('ash', (.045,.03,.028) if not (green or calm) else (.75,.75,.78), 1); power = {1:1.25,2:1,3:.35,4:1.7,5:1.1,6:.3,7:.25,8:.6,15:1.6}.get(k, 0)
    D = [(obj(drop, dm), random.random(), random.uniform(0,6.28), random.uniform(.15,1), random.uniform(.6,1)) for _ in range(int(210*power))] if not green else []
    S = [(obj(ash, am), i/34, random.uniform(0,6.28), random.uniform(.6,1)) for i in range(34 if not green else 0 if fam else 5)]
    fm = mat('fallen', (1,.66,.78), .6); F_ = [(obj(prim('uvsphere', u_segments=8, v_segments=4, radius=1), fm), random.random(), random.uniform(-4,4), random.uniform(.5,8) if fam else random.uniform(-4,6)) for _ in range(70 if green else 0)]
    E = [(obj(drop, dm), random.random(), random.uniform(-4,4), random.uniform(-2,7)) for _ in range(0 if green or calm else 46)]
    car_at = {1:((0,-1.1,.03),.0,1.5),2:((1.35,-.9,.03),-.35,1.05),3:((-1.0,-.6,.03),.35,1.05),6:((1.1,-.8,.03),-.3,1.1),9:((0,.6,0),.15,1.15),10:((0,-1,0),.0,1.5),11:((0,-.4,0),.12,1.35),19:((0,-1,0),.25,1.45)}.get(k)
    R = None
    if car_at:
        R, W, face = toy_car(*car_at)
        if k < 9: lost = W[1]; lost.parent = None; lost.scale = (car_at[2],)*3; lost.rotation_euler = (0,1.45,.3); lost.location = Vector(car_at[0])+Vector((1.35,-1.0,.2) if k == 1 else (-.2,-1.9,.2))
    pose = None; villain = None; drive = traffic() if k in (17,18) and not fam else None
    if k in (4,8,15): VR, villain = fury({4:(1.5,1.2,-.1),8:(1.35,.3,0),15:(0,-.3,-.05)}[k], 1)
    if k in (2,5,6): B, pose = bird({5:(0,-1,0),2:(2.2,-.1,.0),6:(2.35,.2,0)}[k], {5:.12}.get(k,-.3), {5:1.35}.get(k,.55)); 
    if k == 5: sph(mat('perch', (.09,.075,.07), .85, bump=1, scale=3), (0,-.8,-.55), (1.5,1.0,.62))
    if k in (9,10): B, pose = bird((-2.1,1.2,0) if k == 9 else (1.75,.6,0), .3 if k == 9 else -.4, .7)
    if k == 11: B, pose = bird((0,-.1,2.05), 0, .95, True)
    if green: area((-4,-7,7), (0,0,1), 520, 4, (1,.95,.85)); ground(gr, 900, 2, amp=0, z=-1.6)
    else: area((-3.5,-6,4.5), (0,-.8,1), 330, 3, (1,.86,.74)); area((3.5,2.2,.6), (0,-1,1), 420, 2.5, (1,.28,.05)); area((-3.5,2.2,.6), (0,-1,1), 420, 2.5, (1,.28,.05))
    V = {1:((-.3,-8.3,1.3),(.1,0,2.75),31,(-.3,-8.3,1.3)),2:((-.6,-8.0,1.5),(.4,3,3.1),34,(-.3,-7.4,1.5)),3:((1.6,-7.2,2.3),(-.9,3,2.5),34,(1.2,-7.0,2.2)),4:((0,-6.0,.5),(.7,6,4.0),26,(.1,-5.0,.5)),5:((.5,-6.9,1.5),(.1,0,2.1),38,(.25,-6.1,1.5)),6:((-.9,-8,1.9),(.3,3,2.8),36,(-.5,-7.5,1.8)),7:((-3,-7,2.8),(1.2,10,3.4),34,(-2.4,-6.4,2.6)),8:((.4,-6.4,1.2),(.8,8,4.2),28,(.4,-5.6,1.2)),9:((.2,-8.4,1.9),(0,2,2.6),34,(0,-7.6,1.8)),15:((-.3,-7.6,.7),(.1,0,2.35),30,(.1,-6.6,.8)),10:((.4,-8.4,1.1),(0,0,2.5),32,(.1,-7.7,1.1)),17:((-.3,-9.5,1.5),(1.0,12,5.2),32,(-.3,-9.5,1.5)),18:((-2.2,-9,1.3),(1.6,20,8.2),40,(-1.5,-8.6,1.3)),19:((.5,-7.8,1.3),(0,0,2.35),33,(.2,-7.1,1.2)),11:((1.0,-7.6,1.9),(.1,0,2.3),36,(.7,-7.0,1.9))}[k]
    cam(*V[:3], V[3], fstop=5 if k in (5,10,11,15) else None); co = sc.camera
    if k in (1,17):                                  # clouds to zoom: dive through a cloud deck to the screaming car
        co.animation_data_clear(); tg = co.constraints[0].target; cl = bpy.data.materials.new('cloud'); cl.use_nodes = True; T = cl.node_tree; N, L = T.nodes, T.links; N.clear(); far, near = Vector((3,-30,27)), Vector(V[3])
        tc = N.new('ShaderNodeTexCoord'); oi = N.new('ShaderNodeObjectInfo'); ns = N.new('ShaderNodeTexNoise'); ns.noise_dimensions = '4D'; ns.inputs['Scale'].default_value = 1.6; ns.inputs['Detail'].default_value = 8; L.new(tc.outputs['Object'], ns.inputs['Vector']); mw = N.new('ShaderNodeMath'); mw.operation = 'MULTIPLY'; mw.inputs[1].default_value = 50; L.new(oi.outputs['Random'], mw.inputs[0]); L.new(mw.outputs[0], ns.inputs['W'])
        ln = N.new('ShaderNodeVectorMath'); ln.operation = 'LENGTH'; L.new(tc.outputs['Object'], ln.inputs[0]); ad = N.new('ShaderNodeMath'); ad.operation = 'SUBTRACT'; L.new(ns.outputs[0], ad.inputs[0]); ml = N.new('ShaderNodeMath'); ml.operation = 'MULTIPLY'; ml.inputs[1].default_value = .52; L.new(ln.outputs['Value'], ml.inputs[0]); L.new(ml.outputs[0], ad.inputs[1])
        rg = N.new('ShaderNodeMapRange'); rg.interpolation_type = 'SMOOTHSTEP'; rg.inputs[1].default_value = .04; rg.inputs[2].default_value = .36; rg.inputs[4].default_value = .93; L.new(ad.outputs[0], rg.inputs[0]); em = N.new('ShaderNodeEmission'); em.inputs['Strength'].default_value = 1.1; L.new(_mix(T, *(((.50,.16,.12), (1,.74,.58)) if k == 1 else ((.62,.78,.98), (1.5,1.5,1.55))), ns.outputs[0], 'MIX'), em.inputs['Color']); tr = N.new('ShaderNodeBsdfTransparent'); mx = N.new('ShaderNodeMixShader'); L.new(rg.outputs[0], mx.inputs[0]); L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], N.new('ShaderNodeOutputMaterial').inputs['Surface'])
        face_me = (far-near).to_track_quat('Z','Y').to_euler()
        puff = prim('grid', x_segments=1, y_segments=1, size=1)
        for _ in range(46): obj(puff, cl, far.lerp(near, random.uniform(.06,.66))+Vector((random.uniform(-5,5),0,random.uniform(-3.5,3.5))), face_me, (random.uniform(1.8,3.4),random.uniform(1.0,1.8),1))
    def step(f):
        if k in (1,17):
            q = min(1, f/(19 if k == 1 else 34)); q = 1-(1-q)**2.6; co.location = far.lerp(near, q); tg.location = Vector((1.2,12,6)).lerp(Vector(V[1]), q)
        t = f/24
        if k == 19: bad = min(1, max(0, (t-1.1)/1.3)); bad = bad*bad*(3-2*bad); sun.sun_elevation = math.radians(34-31.5*bad); sun.aerosol_density = 1.2+4*bad; sc.view_settings.exposure = -.95+.55*bad; co.data.shift_x = .010*bad*math.sin(t*61); co.data.shift_y = .010*bad*math.sin(t*53)
        cool = min(1, max(0, (t-.7)/(melt-.7))) if calm else 0; cool = cool*cool*(3-2*cool); pulse = 1+.25*math.sin(t*9)
        for h in heats: h.default_value = (4.2 if power > .9 else 3)*pulse*(1-cool)
        for w in flows: w.default_value = 3+t*.22
        if calm: sun.sun_elevation = math.radians(3+24*cool); sun.aerosol_density = 5-3.6*cool; sc.view_settings.exposure = -.1+.1*cool
        for o, u, a, sp, z in D:
            p = ((t+6)/2.3+u) % 1; T = p*2.3; v = 2.9*sp*power**.5; up_ = (9+6*z)*power**.5; o.location = TOP+Vector((v*math.cos(a)*T, v*math.sin(a)*T, up_*T-5.2*T*T)); o.scale = ((.6 if k == 4 else .42)*(1-p*.6)*z*(1-cool),)*3
        for o, u, a, z in S:
            p = (u+(t+6)*(.10 if not green else .05)) % 1; r = (.8+5.2*p)*(1 if not green else .28); o.location = TOP+Vector((math.cos(a)*(.5+2.6*p)*z+(5*p*p if not green else 2*p), math.sin(a)*(.5+2*p)*z, .6+(13 if not green else 5)*p)); o.scale = (r*.62*z,)*3; o.rotation_euler = (a, a*2+t*.15, 0)
        for o, u, x, y in E: p = (u+t*.33) % 1; o.location = (x+.4*math.sin(t*3+u*9), y, -.6+6*p); o.scale = (.028*(1-p)+.008,)*3
        for o, u, x, y in F_: p = (u+t*.16) % 1; o.location = (x+1.6*p+.3*math.sin(t*2+u*9), y, 5.2*(1-p)); o.scale = (.055,.038,.008); o.rotation_euler = (t*3+u*9, t*2+u*5, u*6)
        m = talk(f)
        if drive: drive(t)
        if R:
            x, y, z = car_at[0]
            if k < 9: j = .035*(1 if k == 1 else .5); R.location = (x+j*math.sin(t*47), y, z+abs(j*math.sin(t*31))); R.rotation_euler = (.0, .10+.015*math.sin(t*29), car_at[1]+.05*math.sin(t*6)); face(m if k == 1 else (1 if k != 6 else 0), 1 if k != 6 else .3, (.35*math.sin(t*5), -.05) if k == 1 else (.45 if x > 0 else -.45, .1), .0 if k == 1 else .1)
            else:
                b = abs(math.sin(t*6.5)) if k == 10 else 0; R.location = (x, y, z+.28*b); R.rotation_euler = (-.05*b, .04*math.sin(t*6.5), car_at[1]+(.12*math.sin(t*3.2) if k == 10 else 0)); face(m if k == 10 else 1, 0, (.2*math.sin(t*2),0), 1 if 20 < f < 24 else .0)
                for w in W: w.rotation_euler.x = -t*(9 if k == 10 else 0)
                if k == 19:                          # snap: the wheel jumps off and rolls away
                    q = max(0, t-.30); hit = math.exp(-5*q)*(q > 0); R.rotation_euler = (.0, .16*min(1, q*6)+.10*math.sin(q*26)*hit, car_at[1]); R.location.z = z+.22*hit*abs(math.sin(q*14)); face(1 if q == 0 else 3 if q < 1.1 else 2, 1 if q else 0, (.5 if q > .25 else 0, -.1 if q else 0), 0)
                    if q: W[1].location = (.78+min(1.25, 1.7*q), -.78-min(.7, .8*q), .4+.95*abs(math.cos(q*5.2))*math.exp(-2.2*q)*min(1, q*8)); W[1].rotation_euler.x = -9*min(q, 1.1)
                if k == 9: q = min(1, t/1.15); q = q*q*(3-2*q); W[1].location = (.78+1.5*(1-q), -.78-.6*(1-q), .4+1.1*math.sin(q*math.pi)); W[1].rotation_euler.x = 9*(1-q)
        if villain: villain(t, m, {4:.35+1.0*min(1,t/1.5),15:1.15+.35*min(1,t/3),8:1.25*(1-cool)**.8 if cool < .985 else 0}[k], 1 if k == 8 and f > spell*.5 else 0)
        if R:
            if k == 1: face.reach(lambda sg: (sg*(.80+.03*math.sin(t*40)), -1.36, .82+.05*math.sin(t*23+sg)), -.25)
            elif k == 10: face.reach(lambda sg: (sg*(1.25+.18*math.sin(t*12)), -.75, 1.62+.1*math.sin(t*12+1)), .35*math.sin(t*12))
            elif k == 6: face.reach(lambda sg: (sg*.2, -1.5, .42), -.5)
            else: face.reach(lambda sg: (sg*1.02, -1.05, .55+.05*math.sin(t*7+sg)))
        if pose: pose(t+.3, m if k in (5,11) else 0, 0 if k in (11,6,9) else 1)
        if k in (1,4) or (k == 2 and t < .8): co.rotation_mode = 'XYZ'; co.data.shift_x = .006*math.sin(t*61)*power; co.data.shift_y = .006*math.sin(t*53+1)*power
    return step

# ---- the family in 3D, and the open jeep they drive
def empty(par=None, loc=(0,0,0)): o = bpy.data.objects.new('e', None); C.objects.link(o); o.parent = par; o.location = loc; return o
def lathe(m, prof, sx=1, sy=1, par=None, loc=(0,0,0), fold=0, n=48):
    """Solid of revolution from (radius, height) pairs; fold adds cloth pleats that deepen towards the hem."""
    bm = bmesh.new(); rings = [[bm.verts.new((r*sx*(1+fold*j/len(prof)*math.sin(9*a+j*.5))*math.cos(a), r*sy*(1+fold*j/len(prof)*math.sin(9*a+j*.5))*math.sin(a), z)) for a in (i*2*math.pi/n for i in range(n))] for j, (r, z) in enumerate(prof)]
    for p, q in zip(rings, rings[1:]):
        for i in range(n): bm.faces.new((p[i], p[(i+1) % n], q[(i+1) % n], q[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); me = bpy.data.meshes.new('lathe'); bm.to_mesh(me); bm.free(); me.polygons.foreach_set('use_smooth', [True]*len(me.polygons)); return subsurf(obj(me, m, loc, par=par), 1)
def tube(m, r, par, closed=False, n=2):
    c = bpy.data.curves.new('tube', 'CURVE'); c.dimensions = '3D'; c.bevel_depth = r; c.bevel_resolution = 3; c.use_fill_caps = True; s = c.splines.new('POLY'); s.points.add(n-1); s.use_cyclic_u = closed; c.materials.append(m); o = bpy.data.objects.new('tube', c); C.objects.link(o); o.parent = par
    def draw(pts): s.points.foreach_set('co', [v for p in pts for v in (*p, 1)]); c.update_tag()
    return o, draw
FACE = (.35,.33,.39)
def front(x, z, off=0):
    a = FACE[0]*(1-.20*max(0, -z/FACE[2])**1.5); return -FACE[1]*math.sqrt(max(.02, 1-(x/a)**2-(z/FACE[2])**2))-off
def person(who):
    """One of the family. pose(t, mouth 0-3, ...) drives face, IK arms and legs. Front is -Y, feet at z = 0."""
    boy, mum, dad = who == 'salim', who == 'maryam', who == 'ahmad'
    hip, sh, hc, bw = (.50,.90,1.30,.17) if boy else (.84,1.36,1.80,.20 if mum else .235)
    R = empty(); H = empty(R, (0,0,hc-.33)); F = empty(H, (0,0,.33))      # root, neck pivot, face centre
    skin = mat('skin'+who, (.86,.50,.33), .48); q = skin.node_tree.nodes['Principled BSDF'].inputs; q['Subsurface Weight'].default_value = .12; q['Subsurface Radius'].default_value = (.08,.03,.02)
    blk = mat('frame', (.012,.012,.014), .25); wh = mat('eyew', (.95,.95,.95), .12); pu = mat('pupil', (.006,.005,.005), .05); ir = mat('irisb', (.16,.07,.025), .15); hair = mat('hair'+who, (.045,.018,.010) if not dad else (.16,.08,.045), .75); red = mat('lipin', (.20,.012,.014), .5); tg = mat('tongue', (.75,.16,.16), .4); lip = mat('lip'+who, (.62,.14,.13) if mum else (.42,.15,.09), .5)
    top = mat('top'+who, {'salim':(.98,.66,.08),'ahmad':(.20,.48,.80),'maryam':(.30,.66,.44)}[who], .85, bump=.15, scale=40); low = mat('low'+who, {'salim':(.20,.17,.035),'ahmad':(.16,.115,.055),'maryam':(.085,.045,.03)}[who], .9, bump=.15, scale=40); shoe = mat('shoe', (.015,.015,.017), .35)
    # head
    h = obj(prim('uvsphere', u_segments=48, v_segments=32, radius=1), skin, par=F)
    for v in h.data.vertices: c = v.co; k_ = 1-.20*max(0, -c.z)**1.5; v.co = (c.x*FACE[0]*k_, c.y*FACE[1], c.z*FACE[2])
    limb(skin, (0,.02,-.30), (0,.03,-.50), .105, F)
    if not mum: [sph(skin, (x,.03,-.02), (.055,.07,.095), F) for x in (-.355,.355)]
    sph(skin, (0,front(0,-.045)-.03,-.045), (.050,.055,.045) if not dad else (.062,.075,.055), F)
    eyes_ = []
    for x in (-.128,.128):
        y = front(x, .055)+.030; e = empty(F, (x,y,.055)); sph(wh, (0,0,0), (.098,.062,.108), e); g = empty(e); sph(ir, (0,-.050,0), (.052,.022,.055), g); sph(pu, (0,-.062,0), (.034,.016,.037), g); sph(mat('spark', (1,1,1), .1, emit=2), (.016,-.078,.020), .010, g)
        lid = sph(skin, (0,-.006,0), (.106,.068,.116), e); br = limb(hair, (-.078,0,0), (.078,0,0), .021 if not mum else .013, F); eyes_.append((g, lid, br, 1 if x > 0 else -1, x))
        if mum: tube(blk, .008, e, n=7)[1]([(.100*math.sin(a), -.052*math.cos(a)-.012, .060+.050*math.cos(a)) for a in (i*.32-.96 for i in range(7))])
        else:                                             # rounded square glasses
            tube(blk, .0125, e, True, 24)[1]([(.122*(abs(math.cos(a))**.5)*math.copysign(1, math.cos(a)), -.088, .112*(abs(math.sin(a))**.5)*math.copysign(1, math.sin(a))) for a in (i*math.pi/12 for i in range(24))]); tube(blk, .011, e, n=2)[1]([((.118 if x > 0 else -.118), -.088, .03), (.24 if x > 0 else -.24, .30, .03)])
    if not mum: yb = front(.128, .055)-.058; limb(blk, (-.012,yb,.075), (.012,yb,.075), .011, F)
    N = 15; fill, teeth, tong = ([obj(bpy.data.meshes.new('m'), m_, par=F) for m_ in (red, wh, tg)])
    for o in (fill, teeth, tong): o.data.from_pydata([(0,0,0)]*(2*N), [], [(i, i+1, N+i+1, N+i) for i in range(N-1)]); o.data.materials.clear(); o.data.materials.append({fill:red, teeth:wh, tong:tg}[o])
    edge_, rim = tube(lip, .0105, F, True, 2*N-2)
    def mouth(m, smile, shout):
        o = (0,.055,.105,.160)[m]*(1+.45*shout); w = .125-.012*m+.03*shout; zc = -.185+.25*o; xs = [(-1+2*i/(N-1)) for i in range(N)]; bow = lambda u: max(0, 1-u*u)**.55
        up = min(.6, max(0, -smile*1.7)); c_ = [zc-o*.5*up+smile*.07*(u*u-.5) for u in xs]; t_ = [z+o*up*bow(u) for z, u in zip(c_, xs)]; b_ = [z-o*(1-up)*bow(u) for z, u in zip(c_, xs)]
        for ob, hi, lo, off in ((fill, t_, b_, .006), (teeth, t_, [z-min(.034, o*.36)*bow(u) for z, u in zip(t_, xs)], .010), (tong, [z+o*.34*bow(u*1.25) for z, u in zip(b_, xs)], b_, .009)):
            ob.hide_render = m == 0; ob.data.vertices.foreach_set('co', [v for zz in (hi, lo) for u, z in zip(xs, zz) for v in (u*w, front(u*w, z, off), z)]); ob.data.update()
        rim([(u*w, front(u*w, z, .006), z) for u, z in zip(xs, t_)]+[(u*w, front(u*w, z, .006), z) for u, z in list(zip(xs, b_))[-2:0:-1]])
    if boy:
        puff = prim('icosphere', subdivisions=3, radius=1)
        for v in puff.vertices: v.co *= 1+.16*noise.noise(v.co*2.2)
        for i in range(150):
            z = 1-2*(i+.5)/150; a = i*2.39996; d = Vector((math.sqrt(1-z*z)*math.cos(a), math.sqrt(1-z*z)*math.sin(a), z))
            if z > (.50 if d.y < -.25 else -.05 if d.y < .35 else -.45): obj(puff, hair, (d.x*.37, d.y*.35+.02, d.z*.41), (i,i*2,0), (.088+.018*math.sin(i*5),)*3, F)
    if dad:
        for x in (-1,1): subsurf(sph(hair, (x*.325,.09,.05), (.05,.17,.15), F), 1)
        subsurf(sph(hair, (0,.27,0), (.27,.08,.20), F), 1); [tube(hair, .006, F, n=6)[1]([(x0+.05*u*s_, -.05+.10*u, .385+.09*math.sin(u*2.2)) for u in (j/5 for j in range(6))]) for x0, s_ in ((-.05,-1),(0,1),(.05,2))]
    if mum:
        cl = mat('hijab', (.012,.175,.19), .85, bump=.12, scale=45); bm = bmesh.new(); rings = []; A = (.425,.425,.475)
        for j in range(21):
            th = math.radians(47+133*max(0, j-2)/18); s_, y_ = math.sin(th), -A[1]*math.cos(th); sq = 1 if j > 2 else (.80,.90,.97)[j]; rings.append([bm.verts.new((A[0]*s_*math.cos(p)*sq*(.84+.16*min(1, j/9)), y_+(.10,.03,0)[j] if j < 3 else y_, A[2]*s_*math.sin(p)*sq)) for p in (i*math.pi/24 for i in range(48))])
        for p, q_ in zip(rings, rings[1:]):
            for i in range(48): bm.faces.new((p[i], p[(i+1) % 48], q_[(i+1) % 48], q_[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces); me = bpy.data.meshes.new('hijab'); bm.to_mesh(me); bm.free(); me.polygons.foreach_set('use_smooth', [True]*len(me.polygons)); subsurf(obj(me, cl, (0,.055,.0), par=F), 1)
        lathe(cl, ((.20,hc-.22),(.27,hc-.33),(.31,hc-.42),(.39,sh-.06),(.47,sh-.20),(.51,sh-.34),(.52,sh-.42),(.50,sh-.425)), 1, .74, R, fold=.10)
    # body
    lathe(top, ((.001,hip-.05),(bw*.94,hip-.05),(bw*1.05,hip+.08),(bw*1.08,hip+(sh-hip)*.45),(bw*1.02,sh-.10),(bw*.72,sh-.01),(.10,sh+.045),(.09,sh+.05)), 1, .76, R)
    if not mum: o = lathe(top, ((.095,sh+.02),(.135,sh+.035),(.15,sh+.0),(.125,sh-.015)), 1, .95, R)
    if dad: lathe(mat('belt', (.03,.015,.01), .4), ((bw*1.0,hip-.02),(bw*1.08,hip-.01),(bw*1.08,hip+.04),(bw*1.0,hip+.05)), 1, .78, R); box(mat('buckle', (.7,.7,.72), .2, 1), (0,-bw*.85,hip+.015), (.07,.02,.06), R, bevel=.01); [sph(wh, (0,-bw*.80,hip+.14+.11*i), (.012,.008,.012), R) for i in range(4)]
    legs = []
    if mum: skirt = lathe(low, ((bw*1.0,hip+.06),(bw*1.45,hip-.10),(bw*1.85,hip*.5),(bw*2.15,.10),(bw*2.17,.04)), 1, .85, R, fold=.08)
    for x in (-1,1): g = empty(R); sph(shoe, (0,-.06,.055), (.075,.15,.065), g); legs.append((x, limb(low, (0,0,0), (0,0,1), bw*.50, R, r2=bw*.44), limb(low, (0,0,0), (0,0,1), bw*.44, R, r2=bw*.46), sph(low, (0,0,0), bw*.45, R), g))
    sl = (sh-hip)*.56 if boy else .29; rw = .052 if boy else .060; arms = []
    for x in (-1,1):
        g = empty(R); sph(skin, (0,0,.045), (.052,.032,.060), g); [limb(skin, (d,0,.085), (d*1.25,-.012,.145), .0155, g) for d in (-.036,-.012,.012,.036)]; [sph(skin, (d*1.25,-.012,.147), .0155, g) for d in (-.036,-.012,.012,.036)]; limb(skin, (-x*.035,0,.03), (-x*.088,-.02,.085), .017, g); sph(skin, (-x*.088,-.02,.085), .017, g)
        arms.append((x, limb(top, (0,0,0), (0,0,1), rw*1.35, R, r2=rw*1.30), limb(top if mum else skin, (0,0,0), (0,0,1), rw*(1.2 if mum else .86), R, r2=rw*(1.05 if mum else .72)), sph(top, (0,0,0), rw*1.33, R), sph(top if mum else skin, (0,0,0), rw*(1.2 if mum else .9), R), g))
    belt = tube(mat('strap', (.02,.02,.025), .7), .020, R, n=9); belt[0].hide_render = True; yb_ = .44 if mum else bw*.80+.03
    belt[1]([(bw*(.9-1.7*u), -yb_*(.72+.36*math.sin(math.pi*min(1, u+.12))), sh-.02-(sh-hip-.08)*u) for u in (i/8 for i in range(9))])
    def pose(t, m=0, mood=0, smile=.5, look=(0,0), yaw=0, nod=0, tilt=0, shout=0, hands=None, feet=None, seat=False, lean=0, seed=0):
        """mood: 1 angry, -1 sad or scared. hands / feet: targets in body space, (left, right) as x = -1, 1."""
        talk_ = m > 0; H.rotation_euler = (nod+.035*math.sin(t*5.2+seed)*(1.6 if talk_ else .4), tilt+.02*math.sin(t*2.1+seed), yaw+.03*math.sin(t*1.7+seed)); R.scale = (1,1,1+.006*math.sin(t*3+seed)); mouth(m, smile, shout)
        blink = (t+seed*.7) % 2.9 < .12
        for g, lid, br, sg, x in eyes_:
            g.location = (look[0]*.034, 0, look[1]*.036); lid.hide_render = not blink; zb = .195+.02*(mood < 0)-.022*max(0, mood)+.006*m; br.location = (x, front(x, zb)-.012-(0 if mum else .012), zb); br.rotation_euler = (0, 1.5708+-sg*(.42*max(0, mood)+.34*min(0, mood)), 0)
        hs = hands or ((-(bw+.10),-.06,hip+.02), (bw+.10,-.06,hip+.02))
        for (x, up, fo, s1, el, g), c in zip(arms, hs):
            a = Vector((x*(bw*.98),0,sh-.085)); c = Vector(c); v = c-a; c = a+v.normalized()*min(v.length, sl*1.98); e = ik2(a, c, sl, sl, (x*.55,.45,-.6)); span(up, a, e); span(fo, e, c); s1.location = a; el.location = e; g.location = c; g.rotation_mode = 'QUATERNION'; g.rotation_quaternion = (c-e).to_track_quat('Z','Y')
        for (x, th, sh_, kn, ft), c in zip(legs, feet or ((-bw*.62,0,0),(bw*.62,0,0))):
            for o in (th, sh_, kn, *ft.children): o.hide_render = seat or (mum and o in (th, sh_, kn))
            a = Vector((x*bw*.5,0,hip-.04)); c = Vector(c); an = c+Vector((0,0,.08)); L_ = (hip-.04-.08)*.505; e = ik2(a, an, L_, L_, (0,-1,0)); span(th, a, e); span(sh_, e, an); kn.location = e; ft.location = c
        belt[0].hide_render = not seat
        if mum: skirt.hide_render = seat
    return R, pose
def jeep():
    """Open-top family jeep; front is -Y, driver on the right as in Japan. Seats: dad, mum, boy."""
    R = empty(); red = mat('jeep', (.80,.035,.03), .24); q = red.node_tree.nodes['Principled BSDF'].inputs; q['Coat Weight'].default_value = 1
    blk = mat('tyre', (.02,.02,.022), .8, bump=.5, scale=25); dk = mat('trim', (.03,.03,.034), .5); chrome = mat('chrome', (.85,.87,.9), .12, 1); cream = mat('seat', (.62,.36,.18), .6, bump=.1, scale=30); lamp = mat('lamp', (1,.93,.72), .2, emit=1.2)
    subsurf(box(red, (0,-1.18,.90), (1.66,1.30,.56), R, bevel=.16)); subsurf(box(red, (0,.55,.72), (1.98,2.35,.40), R, bevel=.12)); [subsurf(box(red, (x,.55,1.02), (.12,2.25,.36), R, bevel=.05)) for x in (-.95,.95)]; subsurf(box(red, (0,1.70,1.02), (1.98,.12,.40), R, bevel=.05)); subsurf(box(red, (0,-.52,1.08), (1.92,.20,.30), R, bevel=.07))
    box(dk, (0,-1.84,.80), (1.20,.06,.34), R, bevel=.03); [box(chrome, (x*.17,-1.88,.80), (.05,.03,.28), R, bevel=.01) for x in (-3,-2,-1,0,1,2,3)]; box(chrome, (0,-1.94,.50), (1.95,.14,.16), R, bevel=.05); [(cyl(chrome, (x,-1.83,.98), .17, .10, R, rot=(1.5708,0,0)), sph(lamp, (x,-1.87,.98), (.135,.05,.135), R)) for x in (-.66,.66)]
    [subsurf(box(red, (x,y,.86), (.42,1.00,.14), R, bevel=.06)) for x in (-.96,.96) for y in (-1.15,1.15)]; tube(chrome, .022, R, n=4)[1]([(-.86,-.50,1.20),(-.84,-.56,1.44),(.84,-.56,1.44),(.86,-.50,1.20)])
    [subsurf(box(cream, (x,y,z), (w,.16,.62), R, rot=(-.12,0,0), bevel=.06)) for x, y, z, w in ((-.50,.42,1.18,.66),(.50,.42,1.18,.66),(0,1.42,1.42,1.4))]
    bpy.ops.mesh.primitive_torus_add(major_radius=.20, minor_radius=.022, rotation=(1.15,0,0)); o = bpy.context.object; o.data.materials.append(dk); o.parent = R; o.location = (-.50,-.30,1.33); limb(dk, (-.50,-.30,1.33), (-.50,-.50,1.12), .03, R)
    wheels = []; lamp_ = mat('hub', (.62,.63,.66), .45)
    for x, y in ((-.96,-1.15),(.96,-1.15),(-.96,1.15),(.96,1.15)):
        w = empty(R, (x,y,.42)); s_ = empty(w); bpy.ops.mesh.primitive_torus_add(major_radius=.29, minor_radius=.14, major_segments=48, minor_segments=20, rotation=(0,1.5708,0)); o = bpy.context.object; o.data.materials.append(blk); o.data.polygons.foreach_set('use_smooth', [True]*len(o.data.polygons)); o.parent = s_; cyl(lamp_, (0,0,0), .21, .18, s_, (0,1.5708,0)); [cyl(dk, (sg*.095,.11*math.cos(a),.11*math.sin(a)), .03, .02, s_, (0,1.5708,0)) for a in (i*2*math.pi/5 for i in range(5)) for sg in (-1,1)]; wheels.append((w, s_))
    return R, wheels, {'ahmad':(-.50,.16,.06), 'maryam':(.50,.16,.06), 'salim':(0,1.10,1.12)}
def s_family():
    """Turntable check of the cast."""
    flat((.55,.72,.9), .9); ground(mat('floor', (.55,.5,.42), .9), 60, 2, amp=0); area((-3,-5,5), (0,0,1), 420, 4); ps = []
    for who, x, kw in (('ahmad',-.95,dict(m=1)),('salim',0,dict(m=3,mood=1,shout=1,smile=-.3)),('maryam',.95,dict(mood=-1,smile=-.3))): R, p = person(who); R.location = (x,0,0); p(1, **kw); ps.append(p)
    J, W, S = jeep(); J.location = (.6,4.6,0); J.rotation_euler = (0,0,.35)
    for who, kw in (('ahmad',dict(hands=((-.12,-.44,1.36),(.16,-.44,1.36)))),('maryam',dict(hands=((-.1,-.5,1.0),(.45,-.55,1.5)))),('salim',dict(m=2))): R, p = person(who); R.parent = J; R.location = S[who]; p(1, seat=True, **kw)
    cam((0,-4.6,1.9), (0,0,1.35), 30)

def ball_():
    me = prim('icosphere', subdivisions=3, radius=1)
    for v in me.vertices: v.co *= 1+.3*noise.noise(v.co*2.3)
    return me
def road(sh):
    """The family trip: 'q1'..'q22' share one meadow, one road and one mountain. Driving shots keep the jeep still and move the world."""
    import json; here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); load = lambda p: json.load(open(f'{here}/src/{p}.json')); k = int(sh[1:])
    beat = next(b for b in load('episodes')['s7_burkan']['beats'] if b['bg'] == sh+'.mp4'); mth = load('mouths').get(beat.get('vo'), ''); who = beat.get('who'); T = (frames-10)/24
    talk = lambda f, c: int(mth[f]) if c == who and f < len(mth) else 0
    drive = k <= 5 or k == 22; stony = 5 <= k <= 21; hot_ = k >= 11
    old = set(bpy.data.objects); base = volcano(sh); co = sc.camera; co.animation_data_clear(); tg = co.constraints[0].target
    world = empty(); [setattr(o, 'parent', world) for o in set(bpy.data.objects)-old if o.type == 'EMPTY' and o != tg and o != world]
    # the road: asphalt with a broken white line, or the stony side track
    dirt = mat('dirt', (.30,.19,.10), .95, bump=1, scale=5); asph = mat('asphalt', (.05,.05,.056), .85, bump=.3, scale=30); paint = mat('paint', (.85,.85,.82), .6)
    strip = obj(prim('grid', x_segments=2, y_segments=60, size=1), dirt if stony else asph, (0,0,.05), (0,0,0), (2.3,60,1) if drive else (30,4.6,1)); strip.location.y += 0 if drive else 1.0
    if not stony: [box(paint, (x,0,.055), (.10,120,.02), bevel=.005) for x in (-2.1,2.1)]; [box(paint, (1.55,y,.058), (.12,1.6,.02), world, bevel=.005) for y in range(-60,20,4)]
    rock = subsurf(obj(prim('icosphere', subdivisions=2, radius=1), mat('pebble', (.26,.23,.20), .9, bump=1, scale=6)), 1)
    for v in rock.data.vertices: v.co *= 1+.35*noise.noise(v.co*1.7)
    if stony:
        n0 = set(bpy.data.objects); copies([rock], [((random.uniform(-2.1,2.1),random.uniform(-16,14),.06) if drive else (random.uniform(-6,6),random.uniform(-1.1,3.2),.06), random.uniform(0,6), random.uniform(.03,.11)) for _ in range(260)]); [setattr(o, 'parent', world) for o in set(bpy.data.objects)-n0 if o.type == 'EMPTY']
    rock.hide_render = True
    sm0 = prim('icosphere', False, subdivisions=2, radius=1)
    for v in sm0.vertices: c_ = v.co*(1+.45*noise.noise(v.co*1.9+Vector((3,1,0)))); v.co = (c_.x*.17*(1.25-.75*c_.z), c_.y*.15*(1.25-.75*c_.z), c_.z*.27)
    shard = obj(sm0, mat('shard', (.50,.47,.44), .6, bump=.4, scale=9)); shard.hide_render = not 5 <= k <= 20
    if k == 4:                                       # the fork: a dirt track leaves the road by a signpost
        box(dirt, (6.3,-15.2,.06), (8.4,3.4,.03), world, bevel=.005); wd = mat('wood4', (.45,.25,.10), .8, wood=True); limb(wd, (2.75,-12.6,0), (2.75,-12.6,1.9), .07, world); box(wd, (3.05,-12.7,1.65), (1.0,.06,.34), world, bevel=.02); limb(wd, (3.55,-12.7,1.65), (3.90,-12.7,1.65), .24, world, .01)
    dust = [(obj(ball_(), mat('dust', (.42,.29,.17), 1)), random.uniform(0,6.28), random.random()) for _ in range(16 if k == 5 else 0)]
    # the mountain wakes only from q11 on: a small far fountain and darker ash
    TOP = Vector((2,31,13.9)); em = mat('spark11', (1,.22,.02), emit=14); dk = mat('ash11', (.10,.085,.085) if hot_ else (.80,.80,.82), 1); ball = prim('icosphere', subdivisions=3, radius=1); puff = prim('icosphere', subdivisions=4, radius=1)
    for v in puff.vertices: v.co *= 1+.30*noise.noise(v.co*2.1)
    sparks = [(obj(ball, em), random.random(), random.uniform(0,6.28), random.random()) for _ in range(90 if hot_ else 0)]; smoke = [(obj(puff, dk), i/22, random.uniform(0,6.28)) for i in range(22)]; wis = 1 if hot_ else .42
    glow = sph(em, TOP-Vector((0,0,.5)), (1.5,1.5,.5)); glow.hide_render = not hot_
    J, WH, seat = jeep(); cast = {c: person(c) for c in ('ahmad','maryam','salim')}; A, apose = fury((0,0,0), 1) if 9 <= k <= 17 else (None, None)
    beads = [sph(mat('bead', (1,.30,.03), emit=7), (0,0,0), .03) for _ in range(7 if A else 0)]     # embers run from his chest to Anger
    spare = WH[1][0]
    if drive:
        for c, (R, _) in cast.items(): R.parent = J; R.location = seat[c]
    else: J.location = (-.55,2.25,0); J.rotation_euler = (0,0,-math.pi/2)
    if k == 3:
        tab = empty(cast['salim'][0]); box(mat('tablet', (.02,.02,.025), .3), (0,0,0), (.62,.035,.80), tab, bevel=.02); me = bpy.data.meshes.new('scr'); me.from_pydata([(-.28,-.021,-.36),(.28,-.021,-.36),(.28,-.021,.36),(-.28,-.021,.36)], [], [(0,1,2,3)]); uv = me.uv_layers.new(name='u')
        for i, c in enumerate(((.02,.20),(.98,.20),(.98,.88),(.02,.88))): uv.data[i].uv = c
        sm = mat('screen', (0,0,0), .3); n_ = sm.node_tree.nodes; tx = n_.new('ShaderNodeTexImage'); sm.node_tree.links.new(tx.outputs[0], n_['Principled BSDF'].inputs['Emission Color']); n_['Principled BSDF'].inputs['Emission Strength'].default_value = 2.0; obj(me, sm, par=tab); seq = sorted(f for f in os.listdir(os.environ['GLOBE']) if f.startswith('r20_'))
    # camera: (from, to, target, lens, until what share of the shot)
    V = {1:[((.60,-5.3,1.05),(.30,-4.7,1.2),(0,0,1.62),27,1)], 2:[((-.9,-3.7,2.15),(-.5,-3.4,2.1),(-.12,0,1.75),33,.5),((1.5,-5.4,1.7),(1.1,-5.0,1.7),(.25,0,2.15),29,1)], 3:[((.5,-3.5,2.5),(.25,-2.9,2.45),(.05,.6,2.05),36,1)], 4:[((1.5,-4.1,2.1),(1.2,-3.8,2.05),(.2,0,1.75),33,1)], 5:[((2.3,-5.3,.95),(2.1,-4.4,.75),(.75,-1.5,.55),33,1)],
         6:[((-.5,-4.1,1.25),(-.75,-3.5,1.15),(-.88,0,1.02),33,1)], 7:[((.15,-5.0,1.45),(.25,-4.5,1.45),(.42,0,1.28),35,1)], 8:[((.55,-4.0,1.55),(.75,-3.6,1.6),(.95,0,1.50),38,1)], 9:[((.35,-4.9,1.15),(.40,-4.5,1.2),(.45,0,1.20),33,1)], 10:[((.15,-3.1,1.15),(.20,-2.4,1.2),(.25,0,1.28),30,1)], 11:[((.1,-6.4,1.4),(.25,-5.6,1.5),(.75,6,3.6),29,1)], 12:[((-.5,-4.6,1.35),(-.45,-4.1,1.35),(-.2,0,1.62),32,1)],
         13:[((-.7,-4.3,1.4),(-.65,-4.0,1.4),(-.42,0,1.42),35,.55),((1.0,-5.0,1.5),(.9,-4.7,1.5),(.35,0,1.35),33,1)], 14:[((-.6,-4.0,1.5),(-.7,-3.5,1.5),(-.55,0,1.48),36,.6),((-.1,-4.9,1.3),(0,-4.5,1.3),(.12,0,1.30),33,1)], 15:[((.3,-4.6,1.4),(.4,-4.1,1.3),(.48,0,1.12),35,.52),((.35,-3.6,1.25),(.45,-3.1,1.2),(.48,0,1.05),34,1)], 16:[((.1,-3.4,1.2),(.2,-3.1,1.2),(.28,0,1.24),32,1)], 17:[((.55,-4.2,.9),(.6,-3.6,.75),(.62,0,.85),32,1)],
         18:[((.35,-4.1,1.3),(.45,-3.6,1.25),(.58,0,1.05),35,1)], 19:[((.4,-3.9,1.3),(.45,-3.5,1.25),(.45,0,1.12),36,1)], 20:[((.05,-5.6,1.3),(.05,-5.3,1.3),(.05,0,2.75),29,1)], 21:[((-.7,-5.2,1.2),(-.75,-4.8,1.25),(-.72,0,1.28),31,1)], 22:[((.5,-3.9,2.35),(.5,-3.2,2.25),(.05,.6,1.95),34,.72),((.70,-6.4,1.05),(.60,-5.3,1.05),(0,0,1.62),27,1)]}[k]
    area((-2.5,-5,3.5), (0,0,1.2), 170, 3, (1,.93,.84))
    FL = dict(left=(-1.25,.0), mid=(-.08,-.15), right=(1.28,.0)) if k != 19 else dict(left=(-1.25,.0), mid=(.10,-.18), right=(.74,.0))
    sm_ = lambda a, b, x: (lambda q: q*q*(3-2*q))(min(1, max(0, (x-a)/(b-a))))
    def step(f):
        t = f/24; u = min(1, t/T); base(f); i = next(j for j, v in enumerate(V) if u < v[4] or j == len(V)-1); a, b, aim, lens, end = V[i]; st = V[i-1][4] if i else 0; q = sm_(0, 1, (u-st)/(end-st)); co.location = Vector(a).lerp(Vector(b), q); tg.location = aim; co.data.lens = lens*.78
        for o, p0, an, z in sparks:
            g = t+(6 if k > 11 else -.25); p = (g/2.3+p0) % 1; s_ = p*2.3; o.hide_render = g/2.3+p0 < 1; o.location = TOP+Vector((1.8*z*math.cos(an)*s_, 1.8*z*math.sin(an)*s_, (7+5*z)*s_-5*s_*s_)); o.scale = (.26*(1-p*.6),)*3
        for o, p0, an in smoke:
            g = t*.16+(2 if k != 11 else 0); p = (g+p0) % 1; o.hide_render = False; wis = 1 if k > 11 else .42 if k < 11 else .42+.58*sm_(.2, .9, t); o.location = TOP+Vector((math.cos(an)*(.4+1.8*p)+4*p*p, math.sin(an)*(.4+1.5*p), .2+8.5*p*wis)); o.scale = ((.6+2.0*p)*wis,)*3; o.rotation_euler = (an, an*2+t*.2, 0)
        glow.hide_render = not hot_ or (k == 11 and t < .25)
        P = {c: cast[c][1] for c in cast}; M = {c: talk(f, c) for c in cast}; say = math.sin(t*6.5)
        if drive:
            v = {5:5.5}.get(k, 7); d = v*t; burst = .62
            if k == 5: d = v*min(t, burst)+(v*(1-math.exp(-2.2*(t-burst)))/2.2 if t > burst else 0)
            world.location.y = d; bump = .012*math.sin(t*23)+.010*math.sin(t*37); J.location = (0,0,bump); J.rotation_euler = (.006*math.sin(t*19), .008*math.sin(t*17), 0)
            if k == 1 or (k == 22 and i == 1):      # first and last picture: a low hop towards the lens
                h = t+.16 if k == 1 else t-st*T; L_ = .52; J.location.z += max(0, .30*(1-((h/L_)*2-1)**2)) if h < L_ else -.05*math.exp(-6*(h-L_))*math.cos(18*(h-L_)); J.rotation_euler.x += -.07*math.cos(math.pi*min(1, h/L_))*(h < L_); J.location.y = .5-.9*sm_(0, .6, h)
            for w, s_ in WH: s_.rotation_euler.x = d/.42
            if k == 5:
                flat_ = sm_(burst, burst+.35, t); wob = math.exp(-5*max(0, t-burst))*(t > burst); J.rotation_euler = (.045*flat_+.05*wob*math.sin(t*34), .055*flat_+.05*wob*math.sin(t*41), 0); J.location.z += .16*wob*abs(math.sin((t-burst)*13))-.04*flat_; spare.scale = (1+.22*flat_, 1, 1-.30*flat_); spare.location.z = .42-.10*flat_
                for o, an, z in dust: g = max(0, t-burst); o.hide_render = not 0 < g < .8; e_ = 1-math.exp(-4*g); o.location = (1.0+math.cos(an)*(.3+.7*z)*e_, -1.3+math.sin(an)*.8*e_+.8*e_, .12+.75*z*e_); o.scale = (.20*math.sin(math.pi*min(1, (g+.06)/.86)),)*3
                shard.location = (1.0, -1.15-.36-v*burst+d, .24)
            if k == 4: J.rotation_euler.z = .30*sm_(.55, 1, u); world.location.x = -.9*sm_(.6, 1, u)
            steer = .05*math.sin(t*2.3)+(.35*sm_(.5, 1, u) if k == 4 else 0); ride = dict(seat=True, lean=0); jl = 1 if k != 5 else 0
            P['ahmad'](t, M['ahmad'], smile=.8, look=(0,0), yaw=(.35*sm_(.1, .3, u) if k == 4 else -.05), hands=((-.17,-.43+.02*steer,1.34-.5*steer),(.17,-.43,1.34+.5*steer)), seed=1, mood=-1 if k == 5 and t > burst else 0, **ride)
            P['maryam'](t, M['maryam'], smile=.7, yaw=(-.45 if k == 4 and u < .45 else .25 if k == 4 else .0 if k == 2 else -.2), look=(-.5,0) if k == 4 and u < .45 else (0,0), hands=((-.14,-.48,.98), (.62,-.62,1.62+.03*say) if k == 4 else (.14,-.48,.98)), seed=2, mood=-1 if k == 5 and t > burst else 0, **ride)
            if k == 3: im = seq[min(len(seq)-1, int(u*1.25*(len(seq)-1)))]; tx.image = bpy.data.images.load(os.path.join(os.environ['GLOBE'], im), check_existing=True); up_ = sm_(0, .16, u); tab.location = (.60, -.34, .75+.72*up_); tab.rotation_euler = (-.18, .10+.03*say, -.10)
            P['salim'](t, M['salim'], smile=1, hands=((-.34,-.42,1.20+.05*say), (.36,-.36,.62+.66*up_)) if k == 3 else ((-.42,-.30,1.28+.06*math.sin(t*7)), (.42,-.30,1.28+.06*math.cos(t*7))) if k in (1,2) else ((-.25,-.42,.66),(.30,-.48,1.16+.04*say) if k == 22 and i == 0 else (.25,-.42,.66)), yaw=.15 if k == 3 else 0, seed=3, mood=-1 if k == 5 and t > burst else 0, **ride)
            return
        flatn = k <= 20; spare.scale = (1.22,1,.70) if flatn else (1,1,1); spare.location.z = .32 if flatn else .42; J.rotation_euler = (.0,.0,-math.pi/2); J.location.z = -.02 if flatn else 0
        shard.location = (-1.28,.72,.22)
        # who stands where: father left, Salim in the middle, mother right; the camera never crosses that line
        pos = {c: list(FL[s_]) for c, s_ in (('ahmad','left'),('salim','mid'),('maryam','right'))}; turn = dict(ahmad=.55, salim=.55, maryam=-.5)
        kw = dict(ahmad=dict(smile=.3), salim=dict(smile=.3), maryam=dict(smile=.2)); hs = {}
        rest = lambda c: None
        if k == 6: pos['ahmad'] = [-.78,.35]; turn['ahmad'] = -.15; hs['ahmad'] = ((-.72,-.20,.72+.05*say),(.34,-.16,.86)); kw['ahmad'].update(nod=.10, look=(-.5,-.5), mood=-1, smile=-.2); kw['salim'].update(mood=1, smile=-.4); turn['salim'] = -.5; kw['maryam'].update(mood=-1)
        if 7 <= k <= 10: kw['salim'].update(mood=1, smile=-.5, shout=1 if k in (7,10) else 0); kw['maryam'].update(mood=-1, smile=-.5); kw['ahmad'].update(mood=-1, smile=-.1)
        if k == 7: turn['salim'] = .75; hs['salim'] = ((-.34,-.05,.42),(.30,-.52,.98+.06*say)); hs['maryam'] = ((-.12,-.34,1.02),(.12,-.34,1.02))
        if k == 8: turn['salim'] = .8; turn['maryam'] = -.32; hs['maryam'] = ((-.10,-.36,1.06+.02*say),(.12,-.34,1.0)); kw['maryam'].update(look=(-.3,-.25), nod=.12, tilt=.10)
        if k == 9: turn['salim'] = .35; hs['salim'] = ((-.30,-.16,.44),(.30,-.16,.44)); kw['salim'].update(look=(.6,.0))
        if k == 10: turn['salim'] = .08; sh_ = .03*math.sin(t*31); hs['salim'] = ((-.34+sh_,-.20,.66),(.34+sh_,-.20,.66)); kw['salim'].update(nod=.05, mood=1.7, smile=-.8); pos['maryam'] = [1.95,.6]
        if k == 11: turn.update(ahmad=2.7, salim=2.95, maryam=3.3); hs['salim'] = ((-.34,-.2,.95*sm_(.3,.7,t)+.45*(1-sm_(.3,.7,t))),)*1+((.34,-.2,.95*sm_(.3,.7,t)+.45*(1-sm_(.3,.7,t))),)
        if k in (12,13,14): pos['salim'] = [-.52+(.5*(1-sm_(0,.35,t)) if k == 12 else 0),-.22]; turn['ahmad'] = .42; kw['ahmad'].update(nod=.10, look=(.4,-.45), smile=.35); hs['ahmad'] = ((-.34,-.16,.84),(.44,-.24,.98)); turn['maryam'] = -.6; kw['maryam'].update(smile=.1)
        if k == 12: kw['ahmad']['smile'] = .05; turn['salim'] = -.25; kw['salim'].update(mood=-1, smile=-.6, look=(-.3,.4)); hs['salim'] = ((-.30,-.34,.80+.02*math.sin(t*33)),(.24,-.38,.84+.02*math.sin(t*31)))
        if k in (13,14): turn['salim'] = -.55; kw['salim'].update(mood=-1, smile=-.3 if k == 13 else 0, look=(-.4,.55), nod=-.10); 
        if k == 13 and u > .55: hs['ahmad'] = ((-.34,-.16,.84),(.55,-.52,1.06+.03*say)); turn['salim'] = .55; kw['salim'].update(look=(.5,.45)); kw['maryam'].update(mood=-1, smile=-.4); kw['ahmad'].update(mood=-.7, smile=-.15)
        if k == 14: hs['ahmad'] = ((-.20,-.50,1.22+.05*say),(.44,-.24,.98)); kw['ahmad']['nod'] = .05
        if 15 <= k <= 20 and k != 19: turn['salim'] = .55; kw['salim'].update(mood=-1 if k in (15,18) else 0, look=(.4,.1), nod=0); kw['maryam'].update(smile=.6, nod=.02, look=(-.35,0))
        if k == 15: pos['maryam'] = [.95,-.10]; hs['maryam'] = ((-.30,-.52,1.05+.05*say),(.16,-.32,1.0))
        if k == 16: turn['salim'] = .05; kw['salim'].update(mood=0, smile=.6, look=(0,.2), nod=0); hs['salim'] = ((-.10,-.34,.78),(.10,-.34,.78))
        if k == 17: kw['salim'].update(smile=.9, mood=0, look=(.6,-.2), nod=0)
        if k == 18: kw['salim'].update(smile=-.8, mood=-1.3, nod=.10, look=(.35,-.1)); hs['salim'] = ((-.30,-.06,.50),(.02,-.27,.72+.02*say)); kw['maryam'].update(smile=.3)
        if k == 19: turn.update(salim=1.0, maryam=-.80); hs['salim'] = ((-.24,-.44,.86),(.24,-.44,.86)); hs['maryam'] = ((-.22,-.62,1.02),(.16,-.64,.96)); kw['salim'].update(smile=1, nod=0, tilt=-.10, look=(.3,0)); kw['maryam'].update(smile=1, nod=.03, tilt=.12, look=(-.3,0)); kw['ahmad'].update(smile=.9)
        if k == 20: pos['ahmad'] = [-.95,.1]; pos['maryam'] = [.95,.1]; turn.update(ahmad=.35, salim=.05, maryam=-.35); hs['ahmad'] = ((-.34,-.16,.84),(.52,-.34,1.0)); hs['maryam'] = ((-.50,-.34,1.0),(.30,-.10,.84)); kw['ahmad'].update(look=(.4,-.4)); kw['salim'].update(smile=1, look=(-.3,.4), mood=0)
        if k == 21: pos['salim'] = [-.45,-.3]; pos['maryam'] = [.45,.25]; pos['ahmad'] = [-.95,.15]; turn.update(ahmad=.3, salim=.1, maryam=-.3); J_ = abs(math.sin(t*7))*.10; hs['salim'] = ((-.30,-.22,1.16+.05*say),(.30,-.22,1.16-.05*say)); hs['ahmad'] = ((-.34,-.16,.84),(.16,-.50,1.30)); [kw[c].update(smile=1) for c in kw]
        kneel = .44*(sm_(.0,.16,u) if k == 15 else 1 if 16 <= k <= 18 else .30 if k == 19 else 0)     # the long skirt sinks into the ground: she kneels to his height
        for c, (R, p) in cast.items():
            R.location = (*pos[c], J_ if k == 21 and c == 'salim' else -kneel if c == 'maryam' else 0); R.rotation_euler = (0, 0, turn[c]); p(t, M[c], hands=hs.get(c), seed={'ahmad':1,'maryam':2,'salim':3}[c], **kw[c])
        if A:
            size = {9:.12+.28*sm_(.0, .8, t), 10:.40+.34*sm_(.2, 1.0, t), 16:.74-.32*sm_(.3, 1, u), 17:max(0, .42*(1-sm_(.25, .97, u)))}.get(k, .74); scared = 1 if k >= 16 else .9 if k == 14 and u > .55 else 0;   # below 1 only the brows worry: raised arms would cut through Salim
            A.location = Vector((*pos['salim'],0))+Vector((.50+.32*size, .95 if k in (15,16) else .55, 0)) if k not in (9,17) else Vector((.62,-.05,0)); A.location.z = .06
            sc_ = k == 17; apose(t, talk(f, 'fury'), max(size, .001), scared); A.hide_render = size < .01; A.scale.z *= 1-.45*sm_(.3, 1, u) if sc_ else 1
            c0 = Vector((*pos['salim'],.78))+Vector((.10,-.16,0)); c1 = A.location+Vector((-.1,-.3*size,1.15*size)); 
            for n_, o in enumerate(beads): q_ = (n_/7+t*.35) % 1; o.location = c0.lerp(c1, q_)+Vector((.03*math.sin(q_*9+t*5), -.22*math.sin(math.pi*q_), .10*math.sin(math.pi*q_))); o.scale = (.020+.022*min(1, size)*q_,)*3; o.hide_render = size < .05
    return step

step = volcano(name.split(':')[1]) if name.startswith('volcano') else road(name.split(':')[1]) if name.startswith('road') else globals()['s_'+name]()
r = sc.render; r.engine = 'CYCLES'; c = sc.cycles; c.samples = spp; c.seed = 3; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.use_adaptive_sampling = True; c.adaptive_threshold = .05; c.max_bounces = 3 if name[:4] == 'road' else 5; c.transparent_max_bounces = 48; c.device = 'CPU'
r.resolution_x, r.resolution_y = W, H; r.fps = 24; r.use_persistent_data = True; r.image_settings.file_format = 'PNG'
vt = [i.identifier for i in sc.view_settings.bl_rna.properties['view_transform'].enum_items_static] or []
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; sc.view_settings.exposure = {'storm':.7,'whale':-.3,'town':.35,'robot':0,'room':0,'food':0}.get(name, -.45)
sc.frame_start, sc.frame_end = 1, frames
if name == 'globe' or name.startswith(('volcano', 'road')):   # drawn on twos; ONLY=5,9 renders just those frames for a check
    sc.view_settings.exposure = .1 if name == 'globe' else -.95 if name[0] == 'r' or int(name[9:]) in (9,10,11,17,18,19) else -.1
    for f in [int(x) for x in os.environ['ONLY'].split(',')] if 'ONLY' in os.environ else range(0, frames, 2):
        if os.path.exists(f'{out}_{f//2:04d}.png') and 'ONLY' not in os.environ: continue
        sc.frame_set(f+1); step(f); r.filepath = f'{out}_{f//2:04d}'; bpy.ops.render.render(write_still=True)
    sys.exit()
r.filepath = out+('_####' if frames > 1 else ''); bpy.ops.render.render(animation=frames > 1, write_still=frames == 1)
