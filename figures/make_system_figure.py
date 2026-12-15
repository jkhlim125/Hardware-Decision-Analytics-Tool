"""Draws figures/system.svg: data -> preparation -> Python engine and browser dashboard -> parity check.

Left to right only. Own parts solid, external dashed.
"""
W, H = 1000, 318
cols = [(28, "DATA"), (280, "PREPARE"), (532, "FILTER AND PARETO, TWICE"), (784, "CHECK")]
bw, bh = 196, 58
ys = [46, 128, 210]
boxes = {
    'A': (0, 0, True, "HW-NAS-Bench", "latency, energy on 6 devices"),
    'B': (0, 1, True, "NAS-Bench-201", "CIFAR-10 accuracy (NASLib)"),
    'C': (0, 2, False, "UROP1100 runs", "38 completed LUT runs"),
    'D': (1, 1, False, "Data preparation", "one row per candidate"),
    'E': (2, 0, False, "Python engine", "44 tests in CI"),
    'F': (2, 2, False, "Browser dashboard", "same steps in JavaScript"),
    'G': (3, 1, False, "parity_check.py", "same inputs through both"),
    'H': (3, 2, False, "Identical fronts", "7 cases, up to 15,284 cells"),
}
INK, INK2, LINE = "#1f2329", "#5b616b", "#9aa0a8"
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Helvetica Neue, Helvetica, Arial, sans-serif">',
     '<rect width="100%" height="100%" fill="#ffffff"/>',
     f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="{INK2}"/></marker></defs>']
for x, t in cols:
    o.append(f'<text x="{x}" y="26" font-size="12" font-weight="700" letter-spacing="1.2" fill="{INK2}">{t}</text>')
pos = {}
for k, (c, r, ext, t, sub) in boxes.items():
    x = cols[c][0]; y = ys[r]; pos[k] = (x, y)
    dash = ' stroke-dasharray="5 4"' if ext else ''
    o.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="4" fill="#ffffff" stroke="{LINE if ext else INK}" stroke-width="1.5"{dash}/>')
    o.append(f'<text x="{x + 12}" y="{y + 24}" font-size="14.5" font-weight="700" fill="{INK}">{t}</text>')
    o.append(f'<text x="{x + 12}" y="{y + 44}" font-size="12" fill="{INK2}">{sub}</text>')
line = f'stroke="{INK2}" stroke-width="1.4" fill="none"'
arrow = line + ' marker-end="url(#a)"'
mid = lambda k: pos[k][1] + bh / 2


def join(srcs, dst, label=None):
    """Sources on the left merge on a vertical bus, one arrow into dst."""
    x_out = pos[srcs[0]][0] + bw
    bus = (x_out + pos[dst][0]) / 2
    for k in srcs:
        o.append(f'<line x1="{x_out}" y1="{mid(k)}" x2="{bus}" y2="{mid(k)}" {line}/>')
    ys_ = [mid(k) for k in srcs] + [mid(dst)]
    o.append(f'<line x1="{bus}" y1="{min(ys_)}" x2="{bus}" y2="{max(ys_)}" {line}/>')
    o.append(f'<line x1="{bus}" y1="{mid(dst)}" x2="{pos[dst][0] - 2}" y2="{mid(dst)}" {arrow}/>')


def fork(src, dsts, label):
    """One source splits on a vertical bus into each destination."""
    x_out = pos[src][0] + bw
    bus = (x_out + pos[dsts[0]][0]) / 2
    o.append(f'<line x1="{x_out}" y1="{mid(src)}" x2="{bus}" y2="{mid(src)}" {line}/>')
    ys_ = [mid(k) for k in dsts] + [mid(src)]
    o.append(f'<line x1="{bus}" y1="{min(ys_)}" x2="{bus}" y2="{max(ys_)}" {line}/>')
    for k in dsts:
        o.append(f'<line x1="{bus}" y1="{mid(k)}" x2="{pos[k][0] - 2}" y2="{mid(k)}" {arrow}/>')
    o.append(f'<text x="{x_out + 6}" y="{mid(src) - 6}" font-size="11.5" fill="{INK2}">{label}</text>')


join('ABC', 'D')
fork('D', 'EF', 'site data')
join('EF', 'G')
x, y = pos['G']
o.append(f'<line x1="{x + bw / 2}" y1="{y + bh}" x2="{x + bw / 2}" y2="{pos["H"][1] - 2}" {arrow}/>')
ly = 306
o.append(f'<rect x="20" y="{ly - 12}" width="26" height="14" rx="2" fill="#fff" stroke="{INK}" stroke-width="1.5"/><text x="54" y="{ly}" font-size="12" fill="{INK2}">built in this project</text>')
o.append(f'<rect x="210" y="{ly - 12}" width="26" height="14" rx="2" fill="#fff" stroke="{LINE}" stroke-width="1.5" stroke-dasharray="5 4"/><text x="244" y="{ly}" font-size="12" fill="{INK2}">external: public benchmark data</text>')
o.append('</svg>')
open('figures/system.svg', 'w').write('\n'.join(o) + '\n')
