#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
chaveiro3d.py  -  gera um chaveiro multicor (.3mf) otimizado para Bambu Lab P1S a partir de uma logo.

Ideia do metodo (a mesma usada nos chaveiros anteriores):
  * base de UMA cor (borda/fundo) + relevo de 0,8 mm em poucas cores  ->  poucas trocas de filamento
  * alturas alinhadas com camadas de 0,16 mm (1a camada 0,2 mm)  ->  cores nitidas, sem "degraus" errados
  * ironing desligado, 2 paredes, sem brim, purga ajustada por par de cores
  * furo da argola com parede grossa, posicionado automaticamente

Uso rapido:
  python3 chaveiro3d.py logo.png -o chaveiro.3mf --width 80 --colors "#FFFFFF,#161616,#F47B20"
  python3 chaveiro3d.py logo.pdf --colors "#FFFFFF,#161616,#E8231C" --plate 1 --base 2     (modo placa)
Veja:  python3 chaveiro3d.py --help
"""
import argparse, base64, io, json, math, os, subprocess, sys, tempfile, uuid, zlib, zipfile

try:
    import numpy as np, cv2
    from PIL import Image
    from skimage import measure
    from shapely.geometry import Polygon, MultiPolygon, Point, box, LineString
    from shapely.ops import unary_union
    from shapely import affinity
    import trimesh
except ImportError as e:
    sys.exit("Falta uma biblioteca (%s).\nInstale com:\n  pip3 install numpy opencv-python scikit-image shapely trimesh mapbox-earcut pillow matplotlib scipy" % e)

LAYER, FIRST = 0.16, 0.20          # altura de camada e da primeira camada (perfil 0.16mm Optimal da P1S)

# ----------------------------------------------------------------------------- imagem
def load_image(path, dpi):
    if path.lower().endswith('.pdf'):
        tmp = tempfile.mkdtemp(); out = os.path.join(tmp, 'p')
        try:
            subprocess.run(['pdftoppm', '-r', str(dpi), '-png', '-singlefile', path, out], check=True)
        except FileNotFoundError:
            sys.exit("Para ler PDF instale o poppler (Mac: brew install poppler) ou exporte a logo como PNG.")
        return Image.open(out + '.png').convert('RGBA')
    return Image.open(path).convert('RGBA')

def background_mask(rgba, mode):
    a = np.array(rgba); rgb = a[..., :3]; alpha = a[..., 3]
    if mode == 'auto':
        if (alpha < 40).mean() > 0.02: mode = 'alpha'
        else:
            c = rgb[[0, 0, -1, -1], [0, -1, 0, -1]].astype(int).sum(1).mean() / 3
            mode = 'white' if c > 128 else 'black'
    if mode == 'alpha': return alpha < 40
    near = (rgb.min(2) > 232) if mode == 'white' else (rgb.max(2) < 28)
    n, lab = cv2.connectedComponents(near.astype(np.uint8), connectivity=4)
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1]); border.discard(0)
    return np.isin(lab, list(border))

def hex2rgb(h):
    h = h.strip().lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def rgb2lab(rgb):
    arr = np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(arr, cv2.COLOR_RGB2Lab).reshape(-1, 3)

def classify(rgb, bg, palette, black_level):
    lab = rgb2lab(rgb.reshape(-1, 3)).reshape(rgb.shape)
    pal = rgb2lab([hex2rgb(c) for c in palette])
    dark = [i for i in range(len(palette)) if pal[i, 0] < 28]
    light = [i for i in range(len(palette)) if i not in dark]
    cls = np.full(rgb.shape[:2], -1, np.int16)
    if light:
        d = []
        for i in light:
            d.append((0.35 * (lab[..., 0] - pal[i, 0])) ** 2 + (lab[..., 1] - pal[i, 1]) ** 2 + (lab[..., 2] - pal[i, 2]) ** 2)
        cls = np.array(light)[np.argmin(np.stack(d), 0)].astype(np.int16)
    if dark:
        cls[lab[..., 0] < black_level] = dark[0]
        if not light: cls[:] = dark[0]
    cls[bg] = -1
    lab1 = cv2.medianBlur((cls + 1).astype(np.uint8), 5).astype(np.int16) - 1
    lab1[bg] = -1
    return lab1, pal

# ----------------------------------------------------------------------------- geometria
def disk(r): r = max(1, int(round(r))); return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
u8 = lambda m: (m.astype(np.uint8) * 255)

def clean_mask(mask, sc, min_feature, min_area_mm2):
    r = max(1, int(round(min_feature / 2 / sc)))
    op = cv2.morphologyEx(u8(mask), cv2.MORPH_OPEN, disk(r))
    rec = (cv2.dilate(op, disk(r)) & u8(mask)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(u8(rec), connectivity=8)
    dt = cv2.distanceTransform(u8(rec), cv2.DIST_L2, 5)
    out = np.zeros_like(rec)
    for i in range(1, n):
        comp = lab == i
        if st[i, 4] * sc * sc < min_area_mm2: continue
        thick = 2 * dt[comp].max() * sc; ext = math.hypot(st[i, 2], st[i, 3]) * sc
        if thick < 1.3 and ext > 18: continue          # filete/contorno longo e fino do adesivo: nao imprime bem
        out |= comp
    return out

def to_geom(mask, sc, sigma_mm=0.12, simp=0.02, min_area=0.05):
    sigma = min(3.0, max(1.0, sigma_mm / sc))
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    pad = np.pad(m, 2)
    res = Polygon()
    polys = []
    for c in measure.find_contours(pad, 0.5):
        if len(c) < 8: continue
        p = Polygon([((x - 2) * sc, -(y - 2) * sc) for y, x in c])
        if not p.is_valid: p = p.buffer(0)
        if p.area >= min_area: polys.append(p)
    polys.sort(key=lambda p: -p.area)
    for p in polys: res = res.symmetric_difference(p)         # regra par-impar: buracos e ilhas corretos
    return res.simplify(simp) if not res.is_empty else res

def polys_of(g):
    if g.is_empty: return []
    return [g] if g.geom_type == 'Polygon' else [p for p in g.geoms if p.geom_type == 'Polygon']

def snap(t):                       # espessura -> multiplo exato de camadas (0.2 + n*0.16)
    return round(FIRST + LAYER * max(0, round((t - FIRST) / LAYER)), 4)

def extrude(g, z0, z1):
    ms = []
    for p in polys_of(g):
        p = p.simplify(0.004)
        if p.area < 0.02: continue
        m = trimesh.creation.extrude_polygon(p, z1 - z0); m.apply_translation([0, 0, z0]); ms.append(m)
    if not ms: return None
    m = trimesh.util.concatenate(ms); m.merge_vertices(); m.remove_unreferenced_vertices(); return m

def place_hole(base, content, plate, direction, hole_d):
    hr = hole_d / 2; tab_r = hr + 2.8
    vec = {'top-left': (-1, 1), 'top-right': (1, 1), 'left': (-1, 0), 'right': (1, 0), 'top': (0, 1), 'bottom': (0, -1)}[direction]
    v = np.array(vec, float); v /= np.linalg.norm(v)
    pts = np.array(base.exterior.coords)
    P = pts[int(np.argmax(pts @ v))]
    ctr = P
    for k in range(0, 80):
        ctr = P + v * (0.5 * k - 1.0)
        hole = Point(*ctr).buffer(hr, resolution=48)
        ok = hole.distance(content) >= 2.2 and (plate is None or hole.distance(plate) >= 1.0)
        if ok: break
    hole = Point(*ctr).buffer(hr, resolution=48)
    tab = Point(*ctr).buffer(tab_r, resolution=48)
    new = unary_union([base, tab]).buffer(1.5, resolution=48).buffer(-1.5, resolution=48)
    new = new.difference(hole).buffer(-0.8, resolution=48).buffer(0.8, resolution=48)
    return new, hole

def find_font(user):
    from PIL import ImageFont
    for p in ([user] if user else []) + ['/System/Library/Fonts/Supplemental/Arial Bold.ttf', '/Library/Fonts/Arial Bold.ttf', 'C:/Windows/Fonts/arialbd.ttf',
              '/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf']:
        if p and os.path.exists(p): return p
    sys.exit("Nao achei uma fonte em negrito. Use --font /caminho/fonte-bold.ttf")

def text_geom(txt, cap_mm, font_path):
    from PIL import ImageFont, ImageDraw
    f = ImageFont.truetype(find_font(font_path), 600)
    l, t, r, b = f.getbbox(txt); W, H = r - l + 40, b - t + 40
    im = Image.new('L', (W, H), 0); ImageDraw.Draw(im).text((20 - l, 20 - t), txt, font=f, fill=255)
    cl, ct, cr, cb = f.getbbox('0123456789'); cap_px = cb - ct
    sc = cap_mm / cap_px
    return to_geom(np.array(im) > 127, sc, 0.03, 0.012, 0.01)

def whatsapp_icon(R):
    disc = Point(0, 0).buffer(R, resolution=64)
    tri = Polygon([(R * math.cos(math.radians(205)), R * math.sin(math.radians(205))), (-R * 1.02, -R * 1.04), (R * math.cos(math.radians(250)), R * math.sin(math.radians(250)))])
    bub = unary_union([disc, tri]).buffer(-0.25, resolution=32).buffer(0.25, resolution=32)
    E1 = (-0.42 * R, 0.34 * R); E2 = (0.34 * R, -0.42 * R); Cc = (-0.33 * R, -0.33 * R)
    pts = [((1 - t) ** 2 * E1[0] + 2 * (1 - t) * t * Cc[0] + t * t * E2[0], (1 - t) ** 2 * E1[1] + 2 * (1 - t) * t * Cc[1] + t * t * E2[1]) for t in np.linspace(0, 1, 40)]
    hand = unary_union([LineString(pts).buffer(0.19 * R, resolution=24), Point(*E1).buffer(0.25 * R, resolution=24), Point(*E2).buffer(0.25 * R, resolution=24)])
    return bub.difference(hand)

def instagram_icon(R):
    sq = box(-R, -R, R, R).buffer(-R * 0.35, resolution=16).buffer(R * 0.35, resolution=16)
    inner = box(-R + 0.55, -R + 0.55, R - 0.55, R - 0.55).buffer(-R * 0.28, resolution=16).buffer(R * 0.28, resolution=16)
    lens = Point(0, 0).buffer(R * 0.48, resolution=32).difference(Point(0, 0).buffer(R * 0.48 - 0.5, resolution=32))
    return unary_union([sq.difference(inner), lens, Point(R * 0.58, R * 0.58).buffer(0.32, resolution=16)])

# ----------------------------------------------------------------------------- 3MF
def lab_chroma(l): return math.hypot(l[1], l[2])
def flush_matrix(pal_lab, n_used):
    M = [[0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            if i == j: continue
            if i < n_used and j < n_used:
                dl = pal_lab[j][0] - pal_lab[i][0]; dc = lab_chroma(pal_lab[i]) - lab_chroma(pal_lab[j])
                v = 90 + 2.4 * max(0, dl) + 0.8 * max(0, dc) * (1 if pal_lab[j][0] > 55 else 0.4)
                M[i][j] = int(min(340, max(80, round(v / 10) * 10)))
            else: M[i][j] = 150
    return [str(x) for r in M for x in r]

def template_files(template_path):
    blob = json.loads(zlib.decompress(base64.b64decode(TEMPLATE_B64)).decode())
    if template_path:                                   # usa as configuracoes do SEU projeto (impressora/filamentos)
        z = zipfile.ZipFile(template_path)
        blob['project_settings.config'] = z.read('Metadata/project_settings.config').decode()
    return blob

def write_3mf(out, parts, colors, pal_lab, bbox, area, name, template, preview_png):
    T = template_files(template); NAME = name
    ASM = len(parts) + 1; cx, cy = 128, 128
    head = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p">\n'
            ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n <resources>\n')
    objs = []
    for i, (nm, m, ext) in enumerate(parts, 1):
        v = ''.join('     <vertex x="%.6f" y="%.6f" z="%.6f"/>\n' % tuple(p) for p in m.vertices)
        t = ''.join('     <triangle v1="%d" v2="%d" v3="%d"/>\n' % tuple(f) for f in m.faces)
        objs.append('  <object id="%d" p:UUID="0001%04x-81cb-4c03-9d28-80fed5dfa1dc" type="model">\n   <mesh>\n    <vertices>\n%s    </vertices>\n    <triangles>\n%s    </triangles>\n   </mesh>\n  </object>\n' % (i, i - 1, v, t))
    object_xml = head + ''.join(objs) + ' </resources>\n <build/>\n</model>\n'
    comps = ''.join('    <component p:path="/3D/Objects/object_1.model" objectid="%d" p:UUID="0001%04x-b206-40ff-9872-83e8017abed1" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n' % (i, i - 1) for i in range(1, len(parts) + 1))
    model_xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p">\n'
        ' <metadata name="Application">BambuStudio-02.09.02.62</metadata>\n <metadata name="BambuStudio:3mfVersion">1</metadata>\n'
        ' <metadata name="Title">%s</metadata>\n <resources>\n  <object id="%d" p:UUID="00000001-61cb-4c03-9d28-80fed5dfa1dc" type="model">\n   <components>\n%s   </components>\n  </object>\n </resources>\n'
        ' <build p:UUID="2c7c17d8-22b5-4d84-8835-1976022ea369">\n  <item objectid="%d" p:UUID="00000035-b1ec-4553-aec9-835e5b724bb4" transform="1 0 0 0 1 0 0 0 1 %d %d 0" printable="1"/>\n </build>\n</model>\n' % (NAME, ASM, comps, ASM, cx, cy))
    ident = "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"; ptxt = ''
    for i, (nm, m, ext) in enumerate(parts, 1):
        ptxt += ('    <part id="%d" subtype="normal_part" uuid="%s">\n      <metadata key="name" value="%s"/>\n      <metadata key="matrix" value="%s"/>\n'
                 '      <metadata key="source_file" value="%s.3mf"/>\n      <metadata key="source_object_id" value="0"/>\n      <metadata key="source_volume_id" value="%d"/>\n'
                 '      <metadata key="source_offset_x" value="0"/>\n      <metadata key="source_offset_y" value="0"/>\n      <metadata key="source_offset_z" value="0"/>\n'
                 '      <metadata key="extruder" value="%d"/>\n      <mesh_stat edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>\n    </part>\n'
                 % (i, uuid.uuid4(), nm, ident, NAME, i - 1, ext))
    faces = sum(len(m.faces) for _, m, _ in parts)
    asm = ''.join('   <assemble_item object_id="%d" volume_id="%d" transform="1 0 0 0 1 0 0 0 1 0 0 0" />\n' % (ASM, i) for i in range(len(parts)))
    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n  <object id="%d">\n    <metadata key="name" value="%s"/>\n    <metadata key="extruder" value="1"/>\n'
        '    <metadata face_count="%d"/>\n%s  </object>\n  <plate>\n    <metadata key="plater_id" value="1"/>\n    <metadata key="plater_name" value="plate-1"/>\n    <metadata key="locked" value="false"/>\n'
        '    <metadata key="filament_map_mode" value="Auto For Flush"/>\n    <metadata key="filament_maps" value="1 1 1 1"/>\n    <metadata key="filament_volume_maps" value="0 0 0 0"/>\n'
        '    <metadata key="thumbnail_file" value="Metadata/plate_1.png"/>\n    <metadata key="thumbnail_no_light_file" value="Metadata/plate_no_light_1.png"/>\n    <metadata key="top_file" value="Metadata/top_1.png"/>\n    <metadata key="pick_file" value="Metadata/pick_1.png"/>\n'
        '    <model_instance>\n      <metadata key="object_id" value="%d"/>\n      <metadata key="instance_id" value="0"/>\n      <metadata key="identify_id" value="1768"/>\n    </model_instance>\n  </plate>\n'
        '  <assemble>\n   <assemble_item object_id="%d" instance_id="0" transform="1 0 0 0 1 0 0 0 1 0 0 0" offset="0 0 0" />\n%s  </assemble>\n</config>\n' % (ASM, NAME, faces, ptxt, ASM, ASM, asm))
    ps = json.loads(T['project_settings.config'])
    cols = list(colors) + ['#FFF144'] * (4 - len(colors))
    ps['filament_colour'] = cols[:4]; ps['filament_multi_colour'] = cols[:4]
    ps['layer_height'] = '0.16'; ps['initial_layer_print_height'] = '0.2'
    ps['ironing_type'] = 'no ironing'; ps['wall_loops'] = '2'; ps['brim_type'] = 'no_brim'
    ps['flush_volumes_matrix'] = flush_matrix(pal_lab, len(colors))
    plate = json.loads(T['plate_1.json']); w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    plate['bbox_all'] = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    plate['bbox_objects'] = [{'area': float(area), 'bbox': plate['bbox_all'], 'id': ASM, 'layer_height': LAYER, 'name': NAME}]
    files = {'[Content_Types].xml': T['[Content_Types].xml'], '_rels/.rels': T['_rels/.rels'], '3D/_rels/3dmodel.model.rels': T['3D/_rels/3dmodel.model.rels'],
             '3D/3dmodel.model': model_xml, '3D/Objects/object_1.model': object_xml, 'Metadata/model_settings.config': settings,
             'Metadata/project_settings.config': json.dumps(ps, separators=(',', ':'), ensure_ascii=False), 'Metadata/plate_1.json': json.dumps(plate),
             'Metadata/cut_information.xml': T['Metadata/cut_information.xml'], 'Metadata/slice_info.config': T['Metadata/slice_info.config'],
             'Metadata/filament_sequence.json': T['Metadata/filament_sequence.json']}
    for n in ('Metadata/plate_1.png', 'Metadata/plate_no_light_1.png', 'Metadata/top_1.png', 'Metadata/pick_1.png', 'Metadata/plate_1_small.png', 'Auxiliaries/.thumbnails/thumbnail_3mf.png'):
        files[n] = preview_png
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zo:
        for n, d in files.items(): zo.writestr(n, d if isinstance(d, bytes) else d.encode())

def render_preview(layers, bounds, path=None, size=(1400, 700)):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    for g, color in layers:
        for p in polys_of(g):
            verts = list(p.exterior.coords); codes = [Path.MOVETO] + [Path.LINETO] * (len(verts) - 2) + [Path.CLOSEPOLY]
            for r in p.interiors:
                vv = list(r.coords); verts += vv; codes += [Path.MOVETO] + [Path.LINETO] * (len(vv) - 2) + [Path.CLOSEPOLY]
            ax.add_patch(PathPatch(Path(verts, codes), fc=color, ec='none'))
    x0, y0, x1, y1 = bounds; ax.set_xlim(x0 - 2, x1 + 2); ax.set_ylim(y0 - 2, y1 + 2); ax.set_aspect('equal')
    fig.patch.set_facecolor('#d0d0d0')
    b = io.BytesIO(); fig.savefig(b, format='png'); plt.close(fig); return b.getvalue()

# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description="Gera chaveiro multicor otimizado (.3mf) para Bambu Lab P1S a partir de uma logo (PNG/JPG/PDF).")
    ap.add_argument('logo'); ap.add_argument('-o', '--output')
    ap.add_argument('--width', type=float, default=80.0, help="largura do conteudo da logo em mm (padrao 80)")
    ap.add_argument('--colors', required=True, help='cores dos filamentos na ordem do AMS (ate 4), ex: "#FFFFFF,#161616,#F47B20"')
    ap.add_argument('--base', type=int, help="numero (1-4) do filamento da base/borda. Padrao: o mais escuro")
    ap.add_argument('--plate', type=int, help="modo PLACA: numero do filamento de uma placa intermediaria (ex.: branca) entre a borda e o relevo")
    ap.add_argument('--bg', default='auto', choices=['auto', 'alpha', 'white', 'black'], help="fundo da imagem a ser ignorado")
    ap.add_argument('--relief', type=float, default=0.8, help="altura do relevo em mm (padrao 0,8)")
    ap.add_argument('--base-thickness', type=float, default=1.32, help="espessura da base em mm (padrao 1,32)")
    ap.add_argument('--hole', default='top-left', choices=['top-left', 'top-right', 'left', 'right', 'top', 'bottom', 'none'])
    ap.add_argument('--hole-d', type=float, default=4.2, help="diametro do furo em mm")
    ap.add_argument('--margin', type=float, default=1.6, help="margem da base ao redor do conteudo (mm)")
    ap.add_argument('--rim', type=float, default=2.0, help="largura da borda preta no modo placa (mm)")
    ap.add_argument('--smooth', type=float, default=3.0, help="raio de suavizacao do contorno (mm)")
    ap.add_argument('--min-area', type=float, default=0.6, help="menor area (mm2) de uma peca do relevo; use ~0.25 para manter pontinhos como cedilha e acentos")
    ap.add_argument('--round', type=float, default=2.0, help="raio (mm) de arredondamento dos cantos/ondulacoes do contorno")
    ap.add_argument('--min-feature', type=float, default=0.4, help="menor detalhe impressivel (mm); filetes mais finos sao removidos")
    ap.add_argument('--black-level', type=float, default=22, help="luminosidade (0-100) abaixo da qual o pixel e considerado preto")
    ap.add_argument('--trim-edge', type=float, default=0.0, help="ignora o relevo a menos de X mm da borda externa da logo (use ~1.0 em adesivos com contorno colorido)")
    ap.add_argument('--erase', action='append', default=[], help='apaga uma regiao da logo: "x0,y0,x1,y1[,N]" em fracao 0-1 (origem no canto superior esquerdo); N = preencher com o filamento N. Pode repetir')
    ap.add_argument('--icon', action='append', default=[], help='desenha um icone limpo: "whatsapp|instagram:X,Y,DIAM_MM[,N_FILAMENTO]" (X,Y em fracao 0-1). Pode repetir')
    ap.add_argument('--text', action='append', default=[], help='escreve um texto limpo (bom para telefones): "TEXTO|X,Y,ALTURA_MM[,N_FILAMENTO]" (X,Y = centro, fracao 0-1). Pode repetir')
    ap.add_argument('--font', help="arquivo .ttf em negrito para --text (padrao: procura Arial Bold / DejaVu Bold)")
    ap.add_argument('--dpi', type=int, default=300, help="resolucao ao ler PDF")
    ap.add_argument('--template', help="(opcional) um .3mf seu da P1S para copiar as configuracoes de impressora/filamento")
    a = ap.parse_args()

    colors = [c.strip().upper() for c in a.colors.split(',') if c.strip()][:4]
    n = len(colors)
    out = a.output or os.path.splitext(a.logo)[0] + '_chaveiro.3mf'
    name = os.path.splitext(os.path.basename(out))[0].replace('_', ' ')

    rgba = load_image(a.logo, a.dpi); bg = background_mask(rgba, a.bg)
    ys, xs = np.where(~bg)
    if len(xs) == 0: sys.exit("Nao achei conteudo na imagem (fundo ocupa tudo). Tente --bg alpha|white|black.")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgb = np.array(rgba)[y0:y1, x0:x1, :3]; bg = bg[y0:y1, x0:x1]
    if rgb.shape[1] > 2400:
        f = 2400 / rgb.shape[1]; rgb = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); bg = cv2.resize(u8(bg), None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST) > 0
    sc = a.width / rgb.shape[1]
    H0, W0 = bg.shape
    cls, pal = classify(rgb, bg, colors, a.black_level)
    for e in a.erase:                                   # so apaga o relevo (a silhueta do adesivo continua igual)
        v = [float(t) for t in e.split(',')]
        fill = int(v[4]) - 1 if len(v) > 4 else -1          # 5o valor (opcional): preenche a regiao com esse filamento
        cls[int(v[1] * H0):int(v[3] * H0), int(v[0] * W0):int(v[2] * W0)] = fill
    dark_idx = int(np.argmin(pal[:, 0])) if a.base is None else a.base - 1
    plate_idx = (a.plate - 1) if a.plate else None
    print("Imagem: %dx%d px | escala %.4f mm/px | cores: %s" % (rgb.shape[1], rgb.shape[0], sc, colors))

    # ---- areas de cada cor (relevo)
    relief = {}
    for i in range(n):
        if plate_idx is None and i == dark_idx: continue        # modo simples: a cor da base aparece "furada" no relevo
        if plate_idx is not None and i == plate_idx: continue    # modo placa: a cor da placa e a propria placa
        mm = (cls == i)
        if a.trim_edge > 0:
            inner = cv2.erode(u8(~bg), disk(a.trim_edge / sc)) > 0
            mm = mm & inner
        m = clean_mask(mm, sc, a.min_feature, a.min_area)
        if m.sum() == 0: continue
        g = to_geom(m, sc)
        if not g.is_empty: relief[i] = g
    # icones limpos (o icone original da logo costuma ser multicor e nao imprime bem)
    for spec in a.icon:
        kind, rest = spec.split(':'); v = rest.split(',')
        fx, fy, dmm = float(v[0]), float(v[1]), float(v[2]); ci = int(v[3]) - 1 if len(v) > 3 else int(np.argmax(pal[:, 0]))
        shp = whatsapp_icon(dmm / 2) if kind == 'whatsapp' else instagram_icon(dmm / 2)
        shp = affinity.translate(shp, fx * rgb.shape[1] * sc, -fy * rgb.shape[0] * sc)
        relief[ci] = unary_union([relief.get(ci, Polygon()), shp])
    for spec in a.text:
        txt, rest = spec.rsplit('|', 1); v = rest.split(',')
        fx, fy, cap = float(v[0]), float(v[1]), float(v[2]); ci = int(v[3]) - 1 if len(v) > 3 else int(np.argmax(pal[:, 0]))
        shp = text_geom(txt, cap, a.font)
        b = shp.bounds; shp = affinity.translate(shp, fx * rgb.shape[1] * sc - (b[0] + b[2]) / 2, -fy * rgb.shape[0] * sc - (b[1] + b[3]) / 2)
        relief[ci] = unary_union([relief.get(ci, Polygon()), shp])
    if not relief: sys.exit("Nenhuma area de relevo encontrada. Confira --colors e --bg.")
    # silhueta do conteudo (tudo que nao e fundo)
    s_mask = (~bg).astype(np.uint8) * 255
    s_mask = cv2.morphologyEx(s_mask, cv2.MORPH_CLOSE, disk(0.8 / sc))
    cnts, _ = cv2.findContours(s_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(s_mask); cv2.drawContours(filled, cnts, -1, 255, -1)
    sil = to_geom(filled > 0, sc, 0.2, 0.05, 1.0)
    content = unary_union(list(relief.values()))
    plate_mode = plate_idx is not None
    margin = 1.8 if plate_mode else a.margin
    shape = unary_union([sil.buffer(0.3, resolution=24), content.buffer(margin, resolution=24)])
    shape = shape.buffer(a.smooth, resolution=32).buffer(-a.smooth, resolution=32).buffer(-a.round, resolution=32).buffer(a.round, resolution=32)
    shape = unary_union([shape, content.buffer(margin * 0.8, resolution=24)])          # garante margem mesmo apos suavizar
    if shape.geom_type == 'MultiPolygon': shape = max(shape.geoms, key=lambda p: p.area)
    shape = Polygon(shape.exterior)
    plate_poly = shape if plate_mode else None
    base = shape.buffer(a.rim, resolution=32) if plate_mode else shape
    hole = None
    if a.hole != 'none':
        base, hole = place_hole(base, content, plate_poly, a.hole, a.hole_d)
    if base.geom_type == 'MultiPolygon': base = max(base.geoms, key=lambda p: p.area)

    # ---- alturas (multiplos exatos de camada)
    z_base = snap(a.base_thickness)
    z_plate = round(z_base + LAYER * round(0.8 / LAYER), 4) if plate_mode else z_base
    z_top = round(z_plate + LAYER * round(a.relief / LAYER), 4)
    # ---- recorta e evita sobreposicao entre cores do relevo
    region = (plate_poly if plate_mode else base).buffer(-0.2)
    order = sorted(relief, key=lambda i: -relief[i].area)
    for k, i in enumerate(order):
        g = relief[i].intersection(region)
        for j in order[k + 1:]: g = g.difference(relief[j].buffer(0.03))
        relief[i] = g
    # ---- centraliza na mesa
    bx0, by0, bx1, by1 = base.bounds; cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    sh = lambda g: affinity.translate(g, -cx, -cy)
    parts = []
    mb = extrude(sh(base), 0, z_base); parts.append(("Base", mb, dark_idx + 1))
    if plate_mode: parts.append(("Placa", extrude(sh(plate_poly), z_base, z_plate), plate_idx + 1))
    for i in order:
        m = extrude(sh(relief[i]), z_plate, z_top)
        if m is not None: parts.append(("Relevo %s" % colors[i], m, i + 1))
    for nm, m, e in parts:
        if not m.is_watertight: print("  aviso: malha '%s' nao esta 100%% fechada (o Bambu Studio costuma reparar sozinho)" % nm)
    # ---- previa
    hexc = lambda i: colors[i]
    layers = [(sh(base), colors[dark_idx])]
    if plate_mode: layers.append((sh(plate_poly), colors[plate_idx]))
    for i in order: layers.append((sh(relief[i]), colors[i]))
    bounds = (bx0 - cx, by0 - cy, bx1 - cx, by1 - cy)
    prev_path = os.path.splitext(out)[0] + '_previa.png'
    png = render_preview(layers, bounds)
    open(prev_path, 'wb').write(png)
    thumb = render_preview(layers, bounds, size=(512, 512))
    write_3mf(out, parts, colors, pal, (bx0, by0, bx1, by1), base.area, name, a.template, thumb)
    # ---- resumo
    vols = {}
    for nm, m, e in parts: vols[e] = vols.get(e, 0) + m.volume
    n_rel_layers = int(round((z_top - z_plate) / LAYER)); n_rel = len(order)
    swaps = (n_rel - 1) * n_rel_layers + (1 if plate_mode else 0) + 2 if n_rel > 1 else 2
    print("\nPronto: %s" % out); print("Previa : %s" % prev_path)
    print("Tamanho: %.1f x %.1f x %.2f mm | camadas 0,16 mm (1a 0,2) | alturas: base %.2f, %s topo %.2f" % (bx1 - bx0, by1 - by0, z_top, z_base, ('placa %.2f,' % z_plate) if plate_mode else '', z_top))
    print("Filamento (cm3): " + ', '.join("filamento %d = %.2f" % (k, v / 1000) for k, v in sorted(vols.items())) + " | total %.1f g aprox." % (sum(vols.values()) / 1000 * 1.24))
    print("Trocas de cor estimadas: ~%d" % swaps)
    print("Abra no Bambu Studio: impressora P1S, perfil 0.16mm, filamentos na ordem: " + ', '.join("%d=%s" % (i + 1, c) for i, c in enumerate(colors)))

TEMPLATE_B64 = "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"
if __name__ == '__main__':
    main()
