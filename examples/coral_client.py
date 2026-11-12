"""Example client for coral-hub: a detector with automatic fallback, score calibration and a shadow comparison.

Standard library only. Copy what you need.

CoralDetector   POSTs a JPEG to the hub over its unix socket and returns Det boxes in your classes of interest.
FallbackDetector  Coral first; on any hub error your own fallback detector (any object with .infer(raw) -> [Det])
                answers and the Coral is skipped for `cooldown` seconds.
Shadow          runs Coral models on a sample of the stills you already process, after your live answer is sent, and
                keeps comparison records (boxes and scores only, never pixels) so you can pick a model and a score
                cutoff on real data before switching anything.

Model specs: 'ssdlite_mobiledet_coco', or with tiles 'ssdlite_mobiledet_coco@2x2' (full frame plus 2x2 overlapping
crops), or with a fit 'yolov9_s_relu6_512~stretch' / '~letterbox' (how the still is fitted to the model input).
"""
import base64
import collections
import http.client
import json
import queue
import socket
import threading
import time
from dataclasses import dataclass

SOCK = '/run/coral/hub.sock'
KEEP = ('car', 'truck', 'bus', 'motorcycle', 'person', 'bicycle')   # classes you care about
VRU = ('person', 'bicycle')                                        # classes that get their own (usually higher) cutoff


@dataclass
class Det:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls: str


class _UnixConn(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__('localhost', timeout=timeout)
        self.unix_path = path

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.unix_path)
        self.sock = s


def hub_infer(raw, model, priority='realtime', threshold=0.1, tiles=None, sock=SOCK, timeout=2.0, fit=None):
    body = {'models': [model], 'image_b64': base64.b64encode(raw).decode('ascii'), 'priority': priority, 'threshold': threshold}
    if tiles:
        body['tiles'] = tiles
    if fit:
        body['fit'] = fit
    c = _UnixConn(sock, timeout)
    try:
        c.request('POST', '/v1/infer', body=json.dumps(body), headers={'Content-Type': 'application/json'})
        r = c.getresponse()
        data = r.read()
    finally:
        c.close()
    if r.status != 200:
        raise RuntimeError('coral-hub http %d: %s' % (r.status, data[:120]))
    return json.loads(data)


def parse_model(spec):
    """'model', 'model@2x2' (tiles), 'model~stretch' or 'model~letterbox' (how the still is fitted to the input)."""
    spec, _, fit = spec.partition('~')
    tiles = None
    if '@' in spec:
        spec, t = spec.split('@', 1)
        c, r = t.lower().split('x')
        tiles = [int(c), int(r)]
    return spec, tiles, (fit or None)


def load_calib(s):
    """Coral score -> your reference detector's score, piecewise linear: 'x:y,x:y,...' or a JSON file of [[x, y], ...].
    '' = identity. Use it so one confidence cutoff means the same thing whichever detector answered."""
    if not s:
        return None
    pts = json.load(open(s)) if s.endswith('.json') else [[float(v) for v in p.split(':')] for p in s.split(',')]
    pts = sorted(pts)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]

    def f(x):
        if x <= xs[0]:
            return ys[0] * x / xs[0] if xs[0] > 0 else ys[0]
        for i in range(1, len(xs)):
            if x <= xs[i]:
                return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
        return ys[-1]
    return f


class CoralDetector:
    name = 'coral'

    def __init__(self, spec, conf=0.16, person_conf=0.45, want_person=True, sock=SOCK, timeout=2.0, min_box=4, calib=''):
        self.spec = spec
        self.model, self.tiles, self.fit = parse_model(spec)
        self.conf, self.person_conf, self.want_person, self.min_box = conf, person_conf, want_person, min_box
        self.sock, self.timeout = sock, timeout
        self.cal = load_calib(calib)
        self.floor = 0.05 if self.cal else min(conf, person_conf)

    def infer(self, raw):
        r = hub_infer(raw, self.model, 'realtime', self.floor, self.tiles, self.sock, self.timeout, self.fit)
        out = []
        for o in r.get('objects', []):
            nm = o['label']
            if nm not in KEEP or (nm in VRU and not self.want_person):
                continue
            s = float(o['score'])
            if self.cal:
                s = self.cal(s)
            if s < (self.person_conf if nm in VRU else self.conf):
                continue
            x1, y1, x2, y2 = o['box']
            if x2 - x1 >= self.min_box and y2 - y1 >= self.min_box:
                out.append(Det(x1, y1, x2, y2, s, nm))
        return out


class FallbackDetector:
    def __init__(self, coral, fallback, cooldown=60.0, log=print):
        self.coral, self.fallback, self.cooldown, self.log = coral, fallback, cooldown, log
        self.name = 'coral+' + getattr(fallback, 'name', 'fallback')
        self.down_until = 0.0
        self.stats = {'coral': coral.spec, 'coral_calls': 0, 'fallback_calls': 0, 'coral_errors': 0, 'last_error': None}

    def infer(self, raw):
        if time.time() >= self.down_until:
            try:
                d = self.coral.infer(raw)
                self.stats['coral_calls'] += 1
                return d
            except Exception as e:
                self.stats['coral_errors'] += 1
                self.stats['last_error'] = '%s %r' % (time.strftime('%F %T'), e)
                self.down_until = time.time() + self.cooldown
                self.log('coral detector unavailable (%r): fallback for %.0f s' % (e, self.cooldown))
        self.stats['fallback_calls'] += 1
        return self.fallback.infer(raw)


class Shadow:
    def __init__(self, specs, sock=SOCK, every=2, keep=3000):
        self.specs = [s for s in specs if s]
        self.sock, self.every = sock, max(1, int(every))
        self.q = queue.Queue(maxsize=16)
        self.recs = collections.deque(maxlen=keep)
        self.n = 0
        self.st = {'models': self.specs, 'every': self.every, 'offered': 0, 'queued': 0, 'dropped': 0, 'done': 0, 'errors': 0,
                   'started': time.time()}
        threading.Thread(target=self._run, name='coral-shadow', daemon=True).start()

    def offer(self, raw, dets, hw):
        """Call after your live answer is sent. dets: your detector's Det list; hw: (height, width) of the still."""
        self.n += 1
        self.st['offered'] += 1
        if self.n % self.every:
            return
        ref = [[round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1), round(d.score, 3), d.cls] for d in dets]
        try:
            self.q.put_nowait((time.time(), raw, ref, [int(hw[0]), int(hw[1])]))
            self.st['queued'] += 1
        except queue.Full:
            self.st['dropped'] += 1

    def _run(self):
        while True:
            t, raw, ref, hw = self.q.get()
            rec = {'t': round(t, 1), 'hw': hw, 'reference': ref, 'coral': {}}
            for spec in self.specs:
                m, tiles, fit = parse_model(spec)
                try:
                    r = hub_infer(raw, m, 'background', 0.05, tiles, self.sock, 20.0, fit)
                    rec['coral'][spec] = {'tpu_ms': r.get('tpu_ms'), 'total_ms': r.get('total_ms'),
                                          'dets': [list(o['box']) + [round(float(o['score']), 3), o['label']]
                                                   for o in r.get('objects', []) if o['label'] in KEEP]}
                except Exception as e:
                    self.st['errors'] += 1
                    rec['coral'][spec] = {'error': repr(e)[:160]}
            self.recs.append(rec)
            self.st['done'] += 1

    def summary(self):
        return dict(self.st, kept=len(self.recs), up_s=int(time.time() - self.st['started']))

    def dump(self):
        return {'summary': self.summary(), 'records': list(self.recs)}


if __name__ == '__main__':
    import sys
    det = CoralDetector(sys.argv[2] if len(sys.argv) > 2 else 'ssdlite_mobiledet_coco', conf=0.3)
    for d in det.infer(open(sys.argv[1], 'rb').read()):
        print(d)
