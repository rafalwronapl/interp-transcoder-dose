"""Build main.pdf (pdflatex/bibtex x4) and report warnings."""
import subprocess, re, pathlib
H = pathlib.Path(__file__).resolve().parent
for cmd in [['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],['bibtex','main'],['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex']]:
    p = subprocess.run(cmd, cwd=H, capture_output=True, text=True, errors='replace')
    if p.returncode: print(p.stdout[-2000:]); raise SystemExit(1)
log = (H/'main.log').read_text(errors='replace')
bad = [l for l in log.splitlines() if re.search(r'Warning|Overfull|Underfull|undefined', l)]
pdftxt = subprocess.run(['pdftotext','main.pdf','-'],cwd=H,capture_output=True,text=True,errors='replace').stdout
print('warnings:', bad or 'none'); print('pages:', re.findall(r'Output written on main.pdf \((\d+) pages', log))
print('visible TODO/ef{:', [w for w in ('TODO','ef{','efsec','??') if w in pdftxt])
