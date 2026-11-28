"""Bramka pilota czasu (reguła C 19.11: „każdy bieg >30 min: pilot czasu + bramka ETA przed startem”).

Mierzy s/jednostkę W REALNYCH WARUNKACH (ta sama komenda, wątki z env, BELOW_NORMAL, ten sam RAM), liczy ETA = s/jedn × N
i porównuje z limitem z preregu × 1,5. Przekroczenie -> NIE kontynuuje, zapisuje PILOT_OVER + STAN.md, rc=3 (kolejka idzie dalej).
Zawsze zapisuje <dir>/PILOT.json (czyta go tools/status.py) i <dir>/pilot_gate.log.

Tryb A — osobny pilot (pełny bieg dopiero po przejściu bramki):
  python tools/pilot_gate.py --name X --dir D --limit-h 3 --units-total 36 --pilot-units 2 \
      --pilot-cmd "python pilot.py" [--pilot-json D/pilot_timing.json] [--full-cmd "python run.py --run"]
  pilot-json (opcjonalnie, pisze go pilot): {"fixed_s":..., "sec_per_unit":..., "units_done":...}; ETA = fixed_s + spu × (N − done).
  Bez pilot-json: spu = czas pilota / pilot-units.

Tryb B — pilot w biegu (dla biegów z zapisem po jednostce i wznowieniem): bramka uruchamia pełną komendę (po `--`),
  liczy jednostki sondą i po --pilot-units jednostkach (albo wcześniej, gdy dolna granica ETA już przekracza próg) decyduje.
  Przekroczenie -> kończy WŁASNE dziecko (to jest pilot; zrobione jednostki zostają na dysku dzięki checkpointom).
  Po przejściu: log %/ETA co 10 min do pilot_gate.log i PILOT.json.
  python tools/pilot_gate.py --name X --dir D --limit-h 0.5 --units-total 48 --pilot-units 2 \
      --probe "regex:D/console.txt::screen layer (\\d+)" -- python run.py
  Sondy: glob:<wzór>[!wyklucz] (liczba plików) | lines:<wzór glob> (liczba linii) | regex:<plik>::<wyrażenie> (liczba
  dopasowań) | etajson:<plik> (bieg sam pisze elapsed_s/eta_s; ETA = czas od startu + eta_s) | none (jednostka = koniec dziecka).
  Jednostki zliczane względem stanu w chwili startu (wznowienie); N = units-total − już zrobione.

API: from tools.pilot_gate import check  -> check(name, dir, sec_per_unit, units_total, limit_h, units_done=0, fixed_s=0)
"""
import argparse, glob, json, os, re, shlex, subprocess, sys, time
from pathlib import Path

FACTOR = 1.5
BN = 0x00004000; NOWIN = 0x08000000

def _now(): return time.strftime('%Y-%m-%d %H:%M:%S')

class Gate:
    def __init__(self, name, d, limit_h):
        self.name, self.d, self.limit_h = name, Path(d), float(limit_h)
        self.d.mkdir(parents=True, exist_ok=True); self.thr_h = self.limit_h * FACTOR
    def log(self, *a):
        with open(self.d / 'pilot_gate.log', 'a', encoding='utf-8') as f: f.write(_now() + ' ' + ' '.join(map(str, a)) + '\n')
    def stan(self, s):
        with open(self.d / 'STAN.md', 'a', encoding='utf-8') as f: f.write(f"- {time.strftime('%d.%m %H:%M')} pilot_gate[{self.name}]: {s}\n")
    def write(self, **kw):
        try:
            import psutil; free = round(psutil.virtual_memory().available / 2**30, 1)
        except Exception: free = None
        rec = dict(name=self.name, time=_now(), limit_h=self.limit_h, threshold_h=self.thr_h, factor=FACTOR, free_gib=free,
                   threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'ATLAS_THREADS') if os.environ.get(k)},
                   priority='BELOW_NORMAL', **kw)
        tmp = self.d / 'PILOT.json.tmp'; tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding='utf-8'); tmp.replace(self.d / 'PILOT.json')
        return rec
    def decide(self, spu, n_left, fixed_s=0.0, mode='', units_done=0, eta_h=None):
        eta_h = eta_h if eta_h is not None else (fixed_s + spu * n_left) / 3600
        over = eta_h > self.thr_h
        self.write(state='PILOT_OVER' if over else 'PASS', mode=mode, sec_per_unit=spu, units_left=n_left, units_done=units_done,
                   fixed_s=fixed_s, eta_h=round(eta_h, 2))
        msg = f"pilot {mode}: {spu if spu is None else round(spu, 1)} s/jedn, pozostało {n_left}, ETA {eta_h:.2f} h vs limit {self.limit_h} h ×{FACTOR} = {self.thr_h:.2f} h"
        self.log(msg, '->', 'PILOT_OVER' if over else 'PASS')
        if over:
            (self.d / 'PILOT_OVER').write_text(json.dumps(dict(time=_now(), eta_h=eta_h, threshold_h=self.thr_h)), encoding='utf-8')
            self.stan(f'PILOT_OVER — {msg}. Pełny bieg NIE uruchomiony/zatrzymany; decyzja C (aneks: skrócenie albo zgoda na dłuższy bieg). Kolejka idzie dalej.')
        else:
            self.stan(f'PASS — {msg}')
        return not over

def check(name, d, sec_per_unit, units_total, limit_h, units_done=0, fixed_s=0.0):
    """Bramka dla czekaczy krokowych: True = można dalej."""
    return Gate(name, d, limit_h).decide(sec_per_unit, max(units_total - units_done, 0), fixed_s, 'api', units_done)

def probe_fn(spec):
    if spec in (None, '', 'none'): return lambda: 0
    kind, _, arg = spec.partition(':')
    if kind == 'glob':
        pat, _, excl = arg.partition('!')
        return lambda: len([f for f in glob.glob(pat) if not (excl and excl in os.path.basename(f))])
    if kind == 'lines':
        def f():
            n = 0
            for p in glob.glob(arg):
                try: n += sum(1 for l in open(p, encoding='utf-8', errors='replace') if l.strip())
                except Exception: pass
            return n
        return f
    if kind == 'regex':
        path, _, rx = arg.partition('::')
        cr = re.compile(rx, re.M)
        def f():
            try: t = Path(path).read_text(encoding='utf-8', errors='replace')
            except Exception: return 0
            return sum(1 for _ in cr.finditer(t))  # liczba dopasowań (restart od zera też się liczy)
        return f
    raise SystemExit(f'nieznana sonda {spec}')

def _split(c):
    return c if os.name == 'nt' else shlex.split(c)  # Windows: CreateProcess sam parsuje cudzysłowy

def kill_tree(p):
    try:
        import psutil
        pr = psutil.Process(p.pid)
        for c in pr.children(recursive=True):
            try: c.terminate()
            except Exception: pass
        pr.terminate()
    except Exception:
        p.terminate()
    try: p.wait(60)
    except Exception: p.kill()

MIN_UNITS_LB = 2  # 20.11 (błąd: ranki ucięte po 60 s i 0 jedn. — ładowanie modelu liczone jak jednostka)
def warmup_s(limit_h): return max(600.0, 0.2 * limit_h * 3600)
def lb_check(t, u, t_first, n_left, limit_h, thr_h):
    """Dolna granica w trybie B. Bez ucięcia, dopóki nie ma >= MIN_UNITS_LB jednostek ORAZ nie minęła rozgrzewka
    (max(10 min, 20% limitu)) — wystarczy jedno z dwóch, by liczyć. Czas liczony od ukończenia pierwszej jednostki
    (ładowanie modelu wyłączone); przy 0 jedn. po rozgrzewce: bieżąca jednostka trwa >= t - rozgrzewka."""
    w = warmup_s(limit_h)
    if u < MIN_UNITS_LB and t < w: return False, None, 0.0
    if u >= 1 and t_first is not None: spu = (t - t_first) / u  # u-1 pełnych + bieżąca częściowa, od 1. jednostki
    else: spu = max(t - w, 0.0)
    lb = spu * n_left
    return lb / 3600 > thr_h, spu, lb

def selftest():
    thr = 0.75 * FACTOR
    assert not lb_check(60, 0, None, 48, 0.75, thr)[0], 'ranki: 60 s, 0 jedn. nie może ucinać'
    assert not lb_check(500, 1, 400, 48, 0.75, thr)[0], '1 jedn. przed rozgrzewką: nie ucinać'
    assert not lb_check(650, 0, None, 48, 0.75, thr)[0], '0 jedn., 50 s po rozgrzewce -> 0,67 h: nie ucinać'
    assert lb_check(4000, 0, None, 48, 0.75, thr)[0], '0 jedn. długo po rozgrzewce: ucinać'
    assert lb_check(400, 2, 100, 48, 0.75, thr)[0], '2 jedn. po 150 s od pierwszej -> 2 h: ucinać'
    assert not lb_check(400, 2, 350, 48, 0.75, thr)[0], 'szybkie jednostki po długim ładowaniu: nie ucinać'
    print('selftest OK')

def run_inrun(a, cmd):
    g = Gate(a.name, a.dir, a.limit_h)
    for f in ('PILOT_OVER',):
        if (g.d / f).exists() and not a.force: g.log('PILOT_OVER istnieje -> nie startuję (usuń plik po decyzji C)'); return 3
    eta_json = a.probe.split(':', 1)[1] if a.probe and a.probe.startswith('etajson:') else None
    pf = probe_fn(None if eta_json else a.probe); u0 = pf(); n_left = max(a.units_total - u0, 1) if a.units_total else None
    g.log('start (tryb B)', 'probe', a.probe, 'u0', u0, 'N_left', n_left, 'cmd', cmd)
    g.write(state='PILOT_RUNNING', mode='in-run', units_done=0, units_left=n_left)
    # 20.11: --child-log = stdout+stderr dziecka do pliku (bez tego Windows z NOWIN nie dziedziczy uchwytów -> 0 B logu)
    clog = open(a.child_log, 'a', encoding='utf-8', buffering=1) if a.child_log else None
    if clog: clog.write(chr(10) + "=== " + time.strftime("%F %T") + " start " + str(cmd) + chr(10)); clog.flush()
    t0 = time.time(); p = subprocess.Popen(cmd, creationflags=(BN | NOWIN) if os.name == 'nt' else 0,
                                           stdout=clog, stderr=subprocess.STDOUT if clog else None)
    decided = False; last = 0; t_first = None
    while p.poll() is None:
        time.sleep(a.poll)
        t = time.time() - t0; u = pf() - u0
        if not decided:
            if eta_json:
                try:
                    e = json.load(open(eta_json, encoding='utf-8'))
                    fresh = os.path.getmtime(eta_json) > t0
                except Exception: e, fresh = {}, False
                if fresh and 'eta_s' in e:
                    ok = g.decide(None, None, mode='in-run/etajson', eta_h=(t + float(e['eta_s'])) / 3600); decided = True
                    if not ok: kill_tree(p); return 3
                elif t / 3600 > g.thr_h:
                    g.decide(None, None, mode='in-run/etajson (brak ETA, czas przekroczył próg)', eta_h=t / 3600); kill_tree(p); return 3
                continue
            if u >= a.pilot_units:
                ok = g.decide(t / u, n_left, mode='in-run', units_done=u); decided = True
                if not ok: kill_tree(p); return 3
            else:
                if u >= 1 and t_first is None: t_first = t
                kill, spu_lb, lb = lb_check(t, u, t_first, n_left, a.limit_h, g.thr_h)
                if kill:
                    g.decide(spu_lb, n_left, mode=f'in-run/dolna granica po {u} jedn.', units_done=u, eta_h=lb / 3600)
                    kill_tree(p); return 3
        elif time.time() - last > 600 and n_left:
            last = time.time(); spu = t / max(u, 1); pct = 100 * min(u, n_left) / n_left
            eta = spu * max(n_left - u, 0) / 60
            g.log(f'postęp {u}/{n_left} ({pct:.0f}%), ETA {eta:.0f} min')
            try:
                rec = json.load(open(g.d / 'PILOT.json', encoding='utf-8')); rec.update(progress=f'{u}/{n_left}', pct=round(pct), eta_min=round(eta), progress_time=_now())
                (g.d / 'PILOT.json').write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding='utf-8')
            except Exception: pass
    rc = p.returncode; g.log('dziecko zakończone rc', rc, f'{(time.time() - t0) / 60:.1f} min')
    if not decided:  # krótszy niż pilot: zapisz faktyczny czas
        u = max(pf() - u0, 1); g.write(state='DONE_BEFORE_DECISION', mode='in-run', sec_per_unit=(time.time() - t0) / u, units_done=u, rc=rc)
    return rc

def run_pilot(a):
    g = Gate(a.name, a.dir, a.limit_h)
    if (g.d / 'PILOT_OVER').exists() and not a.force: g.log('PILOT_OVER istnieje -> nie startuję'); return 3
    g.log('start pilota (tryb A)', a.pilot_cmd); g.write(state='PILOT_RUNNING', mode='separate')
    t0 = time.time()
    with open(g.d / 'pilot_stdout.txt', 'a', encoding='utf-8') as fo:
        rc = subprocess.call(_split(a.pilot_cmd), stdout=fo, stderr=subprocess.STDOUT,
                             creationflags=(BN | NOWIN) if os.name == 'nt' else 0)
    t = time.time() - t0
    if rc != 0:
        g.write(state='PILOT_FAIL', rc=rc, sec=t); g.stan(f'pilot rc={rc} ({t / 60:.0f} min) — pełny bieg NIE uruchomiony'); return 4
    fixed, done = 0.0, a.pilot_units; spu = t / max(a.pilot_units, 1)
    if a.pilot_json and Path(a.pilot_json).exists():
        j = json.load(open(a.pilot_json, encoding='utf-8')); fixed = float(j.get('fixed_s', 0)); spu = float(j['sec_per_unit']); done = int(j.get('units_done', done))
    left = max(a.units_total - done, 0) if a.full_resumes else a.units_total
    if not g.decide(spu, left, fixed, 'separate', done): return 3
    if not a.full_cmd: return 0
    g.log('start pełnego biegu', a.full_cmd)
    with open(g.d / 'full_stdout.txt', 'a', encoding='utf-8') as fo:
        rc = subprocess.call(_split(a.full_cmd), stdout=fo, stderr=subprocess.STDOUT,
                             creationflags=(BN | NOWIN) if os.name == 'nt' else 0)
    g.log('pełny bieg rc', rc); return rc

def main():
    argv = sys.argv[1:]; cmd = []
    if argv == ['--selftest']: selftest(); return
    if '--' in argv: i = argv.index('--'); cmd = argv[i + 1:]; argv = argv[:i]
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--dir', required=True); ap.add_argument('--limit-h', type=float, required=True)
    ap.add_argument('--units-total', type=int, default=0); ap.add_argument('--pilot-units', type=int, default=1)
    ap.add_argument('--probe'); ap.add_argument('--poll', type=float, default=30)
    ap.add_argument('--pilot-cmd'); ap.add_argument('--pilot-json'); ap.add_argument('--full-cmd')
    ap.add_argument('--full-resumes', action='store_true', help='pełny bieg pomija jednostki zrobione w pilocie')
    ap.add_argument('--child-log', help='plik na stdout+stderr dziecka (tryb B)')
    ap.add_argument('--force', action='store_true', help='zignoruj istniejący PILOT_OVER (tylko po decyzji C)')
    a = ap.parse_args(argv)
    if a.pilot_cmd: sys.exit(run_pilot(a))
    if cmd: sys.exit(run_inrun(a, cmd))
    ap.error('podaj --pilot-cmd albo komendę po --')

if __name__ == '__main__': main()
