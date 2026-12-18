"""Build the draw.io network architecture diagram (Figure 2): fig_network_architecture.drawio.
Sized for a full-width journal figure (about 17 cm): 1200 px canvas, text 14-15 px (about 6 pt or more)."""
import base64
from xml.sax.saxutils import escape

cells, n = [], [1]
def nid():
    n[0] += 1
    return f"c{n[0]}"

FS, FSS = 15, 14
LBL = f"fontFamily=Helvetica;fontSize={FS};fontColor=#1A1A1A;"
def svguri(svg):
    return "data:image/svg+xml," + base64.b64encode(svg.encode()).decode()

def img(path, x, y, w, h, label='', pos='bottom', extra=''):
    i = nid()
    lp = {'bottom': 'verticalLabelPosition=bottom;verticalAlign=top;labelPosition=center;align=center;',
          'right': 'verticalLabelPosition=middle;verticalAlign=middle;labelPosition=right;align=left;spacingLeft=6;',
          'left': 'verticalLabelPosition=middle;verticalAlign=middle;labelPosition=left;align=right;spacingRight=6;',
          'top': 'verticalLabelPosition=top;verticalAlign=bottom;labelPosition=center;align=center;'}[pos]
    cells.append(('v', i, label, f"image;html=1;aspect=fixed;image={path};{lp}{LBL}{extra}", x, y, w, h))
    return i

def shape(style, x, y, w, h, label=''):
    i = nid()
    cells.append(('v', i, label, style if 'fontSize' in style else style + ';' + LBL, x, y, w, h))
    return i

def text(x, y, w, h, label, extra=''):
    return shape(f"text;html=1;strokeColor=none;fillColor=none;whiteSpace=wrap;{LBL}{extra}", x, y, w, h, label)

def anchor(x, y):
    return shape("text;html=1;strokeColor=none;fillColor=none;", x, y, 1, 1)

def edge(src, dst, style, label='', pts=None, sp=None, tp=None):
    i = nid()
    cells.append(('e', i, label, style, src, dst, pts or [], sp, tp))
    return i

C_UP, C_CTL, C_UPL, C_PWR, C_LOST, C_FAIL, C_EQ = '#1F5FA8', '#6A3D9A', '#2E7D32', '#D95F02', '#9E9E9E', '#C62828', '#8D5524'
def xmark(x, y, w, h):
    shape(f"shape=mxgraph.sysml.x;html=1;strokeColor={C_FAIL};strokeWidth=4;fillColor=none;", x, y, w, h)

# ---------------- icons drawn for this figure ----------------
SENSOR = svguri("""<svg xmlns='http://www.w3.org/2000/svg' width='48' height='48' viewBox='0 0 48 48'>
<g stroke='#8a8f98' stroke-width='2'>""" + ''.join(f"<line x1='{x}' y1='4' x2='{x}' y2='10'/><line x1='{x}' y1='38' x2='{x}' y2='44'/>" for x in (14, 20, 26, 32)) + """</g>
<rect x='7' y='9' width='34' height='30' rx='4' fill='#2B3A4F' stroke='#16202D' stroke-width='1.5'/>
<rect x='10' y='12' width='28' height='24' rx='2' fill='#34495E'/>
<polyline points='11,25 15,25 17,18 20,31 23,16 26,30 29,21 32,25 37,25' fill='none' stroke='#5CE1E6' stroke-width='2' stroke-linejoin='round'/>
<circle cx='12.5' cy='14.5' r='1.5' fill='#FFC107'/></svg>""")
SUBST = svguri("""<svg xmlns='http://www.w3.org/2000/svg' width='80' height='70' viewBox='0 0 80 70'>
<rect x='2' y='54' width='76' height='8' rx='2' fill='#9E9E9E'/>
<rect x='8' y='22' width='30' height='32' rx='3' fill='#7A8794' stroke='#4E5A66' stroke-width='1.5'/>
<g stroke='#4E5A66' stroke-width='1.5'><line x1='12' y1='28' x2='34' y2='28'/><line x1='12' y1='34' x2='34' y2='34'/><line x1='12' y1='40' x2='34' y2='40'/><line x1='12' y1='46' x2='34' y2='46'/></g>
<g fill='#C9D1D9' stroke='#4E5A66'><rect x='13' y='12' width='5' height='10'/><rect x='21' y='12' width='5' height='10'/><rect x='29' y='12' width='5' height='10'/></g>
<g stroke='#5F6B75' stroke-width='2' fill='none'><path d='M50 54 L56 8 L62 54'/><path d='M52 38 L60 38 M53 26 L59 26 M54.5 16 L57.5 16'/><path d='M46 14 L66 14'/></g>
<g stroke='#D95F02' stroke-width='1.5'><line x1='15' y1='12' x2='46' y2='14'/><line x1='31' y1='12' x2='66' y2='14'/></g>
<path d='M70 30 L64 44 L69 44 L65 56 L75 39 L70 39 L74 30 Z' fill='#FFC107' stroke='#B7791F' stroke-width='1'/></svg>""")
QUAKE = svguri("""<svg xmlns='http://www.w3.org/2000/svg' width='120' height='60' viewBox='0 0 120 60'>
<g fill='none' stroke='#C62828' stroke-width='2'>
<path d='M14 44 A16 16 0 0 1 46 44'/><path d='M6 44 A24 24 0 0 1 54 44' opacity='0.6'/><path d='M-2 44 A32 32 0 0 1 62 44' opacity='0.35'/></g>
<path d='M30 34 L33 41 L40 41 L34.5 45.5 L36.5 53 L30 48.5 L23.5 53 L25.5 45.5 L20 41 L27 41 Z' fill='#C62828'/>
<polyline points='62,38 70,38 73,30 76,47 79,18 83,55 86,24 89,46 92,33 95,41 98,37 104,38 118,38' fill='none' stroke='#5D4037' stroke-width='2' stroke-linejoin='round'/>
<line x1='2' y1='57' x2='118' y2='57' stroke='#8D6E63' stroke-width='2'/></svg>""")

# ---------------- styles ----------------
RADIO = f"shape=mxgraph.lean_mapping.electronic_info_flow_edge;html=1;strokeColor={C_UP};fillColor=#FFE066;strokeWidth=1.5;"
CTRL = f"endArrow=block;endFill=1;html=1;dashed=1;dashPattern=6 4;strokeWidth=2;strokeColor={C_CTL};fontColor={C_CTL};fontSize={FSS};"
USER = f"endArrow=block;endFill=1;html=1;strokeWidth=2.4;strokeColor={C_UPL};fontColor={C_UPL};fontSize={FSS};"
PWR = f"endArrow=none;html=1;dashed=1;dashPattern=8 4;strokeWidth=2.2;strokeColor={C_PWR};"
LOST = f"endArrow=none;html=1;dashed=1;dashPattern=1 4;strokeWidth=2.4;strokeColor={C_LOST};"
WIRE = "endArrow=none;html=1;strokeWidth=1.8;strokeColor=#333333;"
SHAKE = f"shape=flexArrow;endArrow=classic;html=1;width=6;endSize=4;endWidth=12;fillColor={C_EQ};strokeColor={C_EQ};fontColor={C_EQ};fontSize={FSS};"
APP = f"endArrow=block;endFill=1;html=1;strokeWidth=2.2;strokeColor=#424242;fontSize={FSS};"
ORTH = "edgeStyle=orthogonalEdgeStyle;rounded=0;"

W = 1200
# ---------------- layer bands ----------------
bands = [("Application", 10, 175), ("Core network", 175, 395), ("Access (NB-IoT)", 395, 615),
         ("Edge and sensing", 615, 860), ("Hazard", 860, 945)]
for k, (name, y0, y1) in enumerate(bands):
    shape(f"rounded=0;html=1;fillColor={'#F5F7FA' if k % 2 == 0 else '#EBEFF5'};strokeColor=none;", 10, y0, W - 10, y1 - y0)
    text(14, y0, 34, y1 - y0, f"<b>{name}</b>", "horizontal=0;align=center;verticalAlign=middle;fontSize=15;")

# ---------------- application layer ----------------
dt = img("img/lib/clip_art/computers/Server_Rack_128x128.png", 390, 22, 72, 72,
         "<b>Digital-twin server</b><br>Bayesian damage model<br>VoI scheduler, every 60 s")
eoc = img("img/lib/clip_art/computers/Workstation_128x128.png", 1040, 22, 72, 72,
          "<b>Emergency operations centre</b><br>safety tags with probabilities")
edge(dt, eoc, APP, "green / yellow / red tags", sp=(1, 0.3), tp=(0, 0.3))

# ---------------- core network ----------------
shape(f"ellipse;shape=cloud;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#5B6B82;strokeWidth=2;"
      f"verticalAlign=top;align=center;spacingTop=40;{LBL}",
      160, 180, 760, 210, "<b>Mobile core network (EPC)</b><br>"
      "<i style='font-size:14px;color:#5B6B82'>assumed intact, not capacity-limited</i>")
R = "img/lib/clip_art/networking/Router_Icon_128x128.png"
scef = img("img/lib/clip_art/computers/Server_Tower_128x128.png", 265, 292, 48, 48,
           "<b>SCEF</b>", pos='top')
mme = img(R, 440, 300, 56, 56, "<b>MME</b>", pos='top')
sgw = img(R, 610, 300, 56, 56, "<b>S-GW</b>", pos='top')
pgw = img(R, 780, 300, 56, 56, "<b>P-GW</b>", pos='top')
edge(scef, mme, CTRL, sp=(1, 0.55), tp=(0, 0.55))
edge(mme, sgw, CTRL.replace('endArrow=block', 'endArrow=none'), sp=(1, 0.55), tp=(0, 0.55))
edge(sgw, pgw, USER, sp=(1, 0.55), tp=(0, 0.55))
edge(pgw, dt, ORTH + USER, "SHM reports", pts=[(870, 331), (870, 80)], sp=(1, 0.55), tp=(1, 0.8))
edge(dt, scef, ORTH + CTRL, "priority list", pts=[(235, 44), (235, 316)], sp=(0, 0.3), tp=(0, 0.5))

# ---------------- access network ----------------
s1 = img("img/lib/clip_art/telecommunication/Signal_tower_on_128x128.png", 420, 410, 84, 84,
         "<b>NB-IoT site 1</b> (on air)<br><span style='font-size:14px;color:#1F5FA8'>0.9 GHz, MCL 164 dB<br>"
         "access grants under EAB</span>", pos='right')
s2 = img("img/lib/clip_art/telecommunication/Signal_tower_off_128x128.png", 820, 410, 84, 84,
         f"<b>NB-IoT site 2</b> <font color='{C_FAIL}'>(off air)</font><br>"
         f"<span style='font-size:14px;color:{C_FAIL}'>host red-tagged, or<br>mains lost, no battery</span>", pos='right')
xmark(834, 420, 56, 66)
img("img/lib/clip_art/general/Battery_75_128x128.png", 372, 440, 36, 36, "battery", pos='left')
img("img/lib/clip_art/general/Battery_0_128x128.png", 772, 440, 36, 36, "no<br>battery", pos='left')
sub = img(SUBST, 1090, 420, 72, 63, "<b>Substation</b><br><span style='font-size:14px'>PGA fragility</span>")
jn = shape("ellipse;html=1;fillColor=#D95F02;strokeColor=none;", 859, 587, 6, 6)
edge(sub, jn, ORTH + PWR, pts=[(1075, 470), (1075, 590)], sp=(0, 0.8), tp=(1, 0.5))
edge(jn, s1, ORTH + PWR, pts=[(462, 590)], sp=(0, 0.5), tp=(0.5, 1))
edge(s2, jn, PWR, sp=(0.5, 1), tp=(0.5, 0))
edge(s1, sgw, ORTH + USER, "backhaul", sp=(0.75, 0), tp=(0.5, 1), pts=[(483, 378), (638, 378)])
edge(mme, s1, ORTH + CTRL, "paging, grants", sp=(0.3, 1), tp=(0.3, 0), pts=[(457, 395)])
edge(s2, pgw, ORTH + LOST, sp=(0.5, 0), tp=(0.75, 1), pts=[(862, 380), (822, 380)])

# ---------------- edge and sensing layer ----------------
B = "img/lib/allied_telesis/buildings/"
blds = [("Long_Building.svg", 230, 96, 70, "A1 · 2-storey, pre-code", "GREEN"),
        ("Medium_Business_Building.svg", 430, 76, 100, "A2 · 4-storey, pre-code", "YELLOW"),
        ("Medium_Business_Building.svg", 630, 76, 100, "A2 · 4-storey, pre-code", "RED"),
        ("Apartments.svg", 830, 60, 142, "A4 · 8-storey, code", "GREEN")]
TAG = {"GREEN": ("#C8E6C9", "#2E7D32"), "YELLOW": ("#FFF0B3", "#9A6700"), "RED": ("#FFCDD2", C_FAIL)}
BOT = 818
nodes = []
for k, (f, cx, w, h, name, tag) in enumerate(blds):
    x, y = cx - w / 2, BOT - h
    img(B + f, x, y, w, h)
    fill, stroke = TAG[tag]
    shape(f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontColor={stroke};fontStyle=1;fontSize=13;arcSize=40;",
          cx - 86, 824, 172, 24, name)
    sx = x - 40
    sens = img(SENSOR, sx, BOT - 34, 32, 32, "3 accel." if k == 0 else "", pos='left')
    ex, ey = cx - 20, y - 46
    en = img("img/lib/clip_art/networking/Wireless_Router_N_128x128.png", ex, ey, 40, 40,
             "edge node" if k == 0 else "", pos='right')
    edge(sens, en, ORTH + WIRE, sp=(0.5, 0), tp=(0, 0.6), pts=[(sx + 16, ey + 24)])
    nodes.append((en, ex, ey))
_, ex, ey = nodes[2]
xmark(ex + 2, ey, 38, 40)
text(ex + 40, ey + 6, 90, 22, "<i>node lost</i>", f"fontColor={C_FAIL};align=left;")
for k in (0, 1, 3):
    edge(nodes[k][0], s1, RADIO, sp=(0.5, 0), tp=(0.5, 1))
edge(nodes[3][0], s2, LOST, sp=(0.8, 0), tp=(0.5, 1))
text(880, 640, 300, 44, "re-attach to nearest alive site:<br>coupling loss 126 → 141–146 dB",
     "align=left;fontColor=#616161;")
text(915, 705, 275, 100, "<b>Edge report</b>, 60 s after shaking:<br>peak drift + frequency shift<br>= 2 kbit "
     "<span style='color:#616161'>(raw ≈ 1 Mbit)</span><br>battery-backed node", "align=left;verticalAlign=top;")

# ---------------- hazard ----------------
img(QUAKE, 70, 872, 112, 56)
text(190, 866, 560, 70, "<b>Earthquake scenario</b>, Dead Sea Transform, M<sub>w</sub> 6.0–7.0: one spatially "
     "correlated ground-motion field per realisation drives building damage, site-host damage and substation failure",
     "align=left;verticalAlign=middle;")
text(770, 878, 330, 50, "the same shaking reaches every<br>instrumented building and site host",
     f"align=left;fontColor={C_EQ};")
edge(anchor(1186, 935), sub, ORTH + SHAKE, pts=[(1186, 452)], tp=(1, 0.5))

# ---------------- legend ----------------
lx, ly = 30, 968
items = [(RADIO, "NB-IoT radio link (report)"), (USER, "User plane (data)"), (CTRL, "Control plane"),
         (WIRE, "Wired sensor bus"), (PWR, "Mains power"), (LOST, "Link lost, site off air"),
         (SHAKE, "Ground shaking"), (None, "Failed element")]
for k, (st, lab) in enumerate(items):
    col, row = k % 4, k // 4
    x0, y0 = lx + col * 292, ly + row * 36
    if st is None:
        xmark(x0 + 22, y0 - 11, 22, 22)
    else:
        edge(anchor(x0, y0), anchor(x0 + 64, y0), st)
    text(x0 + 72, y0 - 13, 215, 26, lab, "align=left;verticalAlign=middle;")

# ---------------- write ----------------
out = ['<mxfile host="drawio"><diagram id="fig2" name="Network architecture">'
       f'<mxGraphModel dx="1200" dy="1000" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
       f'fold="1" page="0" pageScale="1" pageWidth="{W}" pageHeight="1040" math="0" shadow="0"><root>'
       '<mxCell id="0"/><mxCell id="1" parent="0"/>']
q = {'"': '&quot;'}
for c in cells:
    if c[0] == 'v':
        _, i, lab, st, x, y, w, h = c
        out.append(f'<mxCell id="{i}" value="{escape(lab, q)}" style="{escape(st)}" vertex="1" parent="1">'
                   f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    else:
        _, i, lab, st, s, t, pts, sp, tp = c
        if sp: st += f"exitX={sp[0]};exitY={sp[1]};exitDx=0;exitDy=0;"
        if tp: st += f"entryX={tp[0]};entryY={tp[1]};entryDx=0;entryDy=0;"
        arr = ('<Array as="points">' + ''.join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts) + '</Array>') if pts else ''
        out.append(f'<mxCell id="{i}" value="{escape(lab, q)}" style="{escape(st)}labelBackgroundColor=#FFFFFF;" '
                   f'edge="1" parent="1" source="{s}" target="{t}"><mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>')
out.append('</root></mxGraphModel></diagram></mxfile>')
open('fig_network_architecture.drawio', 'w', encoding='utf-8').write(''.join(out))
print('cells', len(cells))
