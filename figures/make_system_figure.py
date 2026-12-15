"""Draws figures/system.svg: data -> Python engine and browser dashboard -> parity check. Own parts solid, external dashed."""
W, H = 1000, 400
cols = [(28, "DATA"), (280, "PYTHON ENGINE"), (532, "CHECK"), (784, "BROWSER DASHBOARD")]
bw, bh = 196, 58
boxes = {
    'A': (0, 0, True, "HW-NAS-Bench", "latency, energy on 6 devices"),
    'B': (0, 1, True, "NAS-Bench-201", "CIFAR-10 accuracy (NASLib)"),
    'C': (0, 2, False, "UROP1100 runs", "38 completed LUT runs"),
    'D': (0, 3, False, "Data preparation", "one row per candidate"),
    'E': (1, 0, False, "Parsers", "CSV, JSON logs → one schema"),
    'F': (1, 1, False, "Constraint filter", "keeps why each one fails"),
    'G': (1, 2, False, "Pareto front", "missing flagged, ties kept"),
    'H': (1, 3, False, "44 tests in CI", "pytest"),
    'I': (3, 0, False, "Filter + Pareto in JS", "same steps as the engine"),
    'J': (3, 1, False, "Device and budget", "select a cell; URL keeps view"),
    'K': (3, 2, False, "Your CSV", "read in the browser only"),
    'L': (2, 0, False, "parity_check.py", "site data through both sides"),
    'M': (2, 1, False, "Identical fronts", "7 cases, up to 15,284 cells"),
}
ys = [46, 128, 210, 292]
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
arrow = f'stroke="{INK2}" stroke-width="1.4" fill="none" marker-end="url(#a)"'
for a, b in [('E', 'F'), ('F', 'G'), ('G', 'H'), ('I', 'J'), ('L', 'M')]:
    x, y = pos[a]
    o.append(f'<line x1="{x + bw / 2}" y1="{y + bh}" x2="{x + bw / 2}" y2="{pos[b][1] - 2}" {arrow}/>')
xa, _ = pos['A']; xd, yd = pos['D']; xe, ye = pos['E']; xi, yi = pos['I']; xl, yl = pos['L']; xk, yk = pos['K']
# three sources feed data preparation through a bus on the left
bus = xa - 14
for k in 'ABC':
    o.append(f'<line x1="{bus}" y1="{pos[k][1] + bh / 2}" x2="{xa}" y2="{pos[k][1] + bh / 2}" stroke="{INK2}" stroke-width="1.4"/>')
o.append(f'<line x1="{bus}" y1="{pos["A"][1] + bh / 2}" x2="{bus}" y2="{yd + bh / 2}" stroke="{INK2}" stroke-width="1.4"/>')
o.append(f'<line x1="{bus}" y1="{yd + bh / 2}" x2="{xa - 2}" y2="{yd + bh / 2}" {arrow}/>')
# data preparation writes the site data files the dashboard loads (the check reads the same files)
xm, ym = pos['M']; xj, yj = pos['J']; by = yd + bh + 18
o.append(f'<path d="M{xd + bw},{yd + bh / 2} H{xd + bw + 24} V{by} H{xk + bw + 10} V{yj + bh / 2} H{xj + bw + 2}" {arrow}/>')
o.append(f'<text x="{xd + bw + 32}" y="{by - 5}" font-size="11.5" fill="{INK2}">site data files</text>')
# engine -> check, dashboard -> check
xf, yf = pos['G']
o.append(f'<path d="M{xf + bw},{yf + bh / 2} H{xf + bw + 22} V{yl + bh / 2} H{xl - 2}" {arrow}/>')
o.append(f'<line x1="{xi}" y1="{yi + bh / 2}" x2="{xl + bw + 2}" y2="{yl + bh / 2}" {arrow}/>')
ly = 390
o.append(f'<rect x="20" y="{ly - 12}" width="26" height="14" rx="2" fill="#fff" stroke="{INK}" stroke-width="1.5"/><text x="54" y="{ly}" font-size="12" fill="{INK2}">built in this project</text>')
o.append(f'<rect x="210" y="{ly - 12}" width="26" height="14" rx="2" fill="#fff" stroke="{LINE}" stroke-width="1.5" stroke-dasharray="5 4"/><text x="244" y="{ly}" font-size="12" fill="{INK2}">external: public benchmark data</text>')
o.append('</svg>')
open('figures/system.svg', 'w').write('\n'.join(o) + '\n')
