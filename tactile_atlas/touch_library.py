"""Local tactile image archive, texture retrieval, t-SNE and Shapely contour export."""
from dataclasses import asdict, dataclass
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY = ROOT/'captures/touch-library'
FEATURE_VERSION = 'optical-texture-v1'


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB'))


def strength_field(rgb, blank=None, max_side=1024):
    """Dimensionless optical valley/edge strength, never a physical height map."""
    if blank is not None and blank.shape != rgb.shape:
        raise ValueError('Untouched reference must match the image dimensions')
    h, w = rgb.shape[:2]
    scale = min(1., max_side/max(h, w))
    size = (max(2, round(w*scale)), max(2, round(h*scale)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if blank is not None:
        gray -= cv2.cvtColor(blank, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    gray -= cv2.GaussianBlur(gray, (0, 0), max(3., min(size)/25))
    spread = float(np.percentile(gray, 99)-np.percentile(gray, 1))
    if spread < .5:
        return np.zeros(gray.shape, np.float32)
    # Do not normalize arbitrarily tiny camera noise to full strength.
    residual = np.uint8(np.clip(gray/max(spread, 12.)*.65+.5, 0, 1)*255)
    smooth = cv2.GaussianBlur(residual, (0, 0), .8)
    valley = np.zeros(gray.shape, np.float32)
    for radius in (3, 7, 15):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
        valley = np.maximum(valley, cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, k).astype(np.float32))
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    response = .7*valley + .3*cv2.magnitude(dx, dy)/4
    response = cv2.GaussianBlur(response, (0, 0), 1.)
    return np.clip(response/max(float(np.percentile(response, 99.5)), 6.), 0, 1).astype(np.float32)


def texture_descriptor(field):
    """Spatial gradient histograms + wrinkle distribution; not semantic anatomy recognition."""
    f = cv2.resize(field, (256, 192), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    mag, theta = cv2.cartToPolar(gx, gy)
    bins = np.int32((theta % np.pi)*12/np.pi).clip(0, 11)
    parts = []
    for y in range(4):
        for x in range(4):
            box = np.s_[y*48:(y+1)*48, x*64:(x+1)*64]
            hist = np.bincount(bins[box].ravel(), weights=mag[box].ravel(), minlength=12)
            parts.extend(np.sqrt(hist/max(hist.sum(), 1e-8)))
    spatial = cv2.resize(f, (8, 6), interpolation=cv2.INTER_AREA).ravel()
    spectrum = np.abs(np.fft.rfft2(f-f.mean()))
    radial = []
    yy, xx = np.indices(spectrum.shape)
    rr = np.hypot(np.minimum(yy, 192-yy)/192, xx/256)
    for lo, hi in zip(np.linspace(0, .5, 17)[:-1], np.linspace(0, .5, 17)[1:]):
        radial.append(np.mean(spectrum[(rr>=lo)&(rr<hi)]))
    radial = np.sqrt(np.array(radial)/max(sum(radial), 1e-8))
    result = np.float32([*parts, *(spatial*2), *(radial*3)])
    return result/max(float(np.linalg.norm(result)), 1e-8)


class TouchLibrary:
    def __init__(self, root=DEFAULT_LIBRARY):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root/'items').mkdir(exist_ok=True)
        (self.root/'exports').mkdir(exist_ok=True)
        with self.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY, label TEXT NOT NULL, source TEXT NOT NULL,
                created TEXT NOT NULL, width INTEGER, height INTEGER,
                feature_version TEXT, descriptor BLOB, metadata TEXT)''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.root/'library.sqlite3', timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute('SELECT id,label,source,created,width,height,metadata FROM images ORDER BY created,id')]

    def folder(self, item_id):
        if len(item_id) != 64 or any(c not in '0123456789abcdef' for c in item_id):
            raise ValueError('Invalid library image ID')
        return self.root/'items'/item_id

    def add(self, path, label='', blank_path=None, metadata=None):
        path = Path(path)
        rgb = read_rgb(path)
        blank = read_rgb(blank_path) if blank_path else None
        return self.add_rgb(rgb, str(path.resolve()), label or path.stem, blank, metadata)

    def add_rgb(self, rgb, source='live GelSight', label='Touch', blank=None, metadata=None):
        rgb = np.asarray(rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2:
            raise ValueError('Expected an RGB image')
        digest = hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes())
        if blank is not None: digest.update(blank.tobytes())
        digest.update(FEATURE_VERSION.encode())
        item_id = digest.hexdigest()
        with self.connect() as db:
            if db.execute('SELECT id FROM images WHERE id=?', (item_id,)).fetchone():
                return item_id
        folder = self.folder(item_id); folder.mkdir(exist_ok=True)
        field = strength_field(rgb, blank)
        desc = texture_descriptor(field)
        Image.fromarray(rgb).save(folder/'image.png')
        if blank is not None: Image.fromarray(blank).save(folder/'untouched.png')
        thumb = Image.fromarray(rgb); thumb.thumbnail((600, 450)); thumb.save(folder/'thumbnail.png')
        np.save(folder/'strength.npy', field, allow_pickle=False)
        Image.fromarray(np.uint8(field*255)).save(folder/'strength.png')
        details = dict(metadata or {})
        details.update(reference='paired untouched image' if blank is not None else 'estimated smooth illumination',
                       strength_units='dimensionless optical response', analysis_wh=list(field.shape[::-1]),
                       feature_version=FEATURE_VERSION)
        (folder/'metadata.json').write_text(json.dumps(details, indent=2), encoding='utf8')
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO images VALUES (?,?,?,?,?,?,?,?,?)',
                (item_id, label, source, datetime.now(timezone.utc).isoformat(),
                 rgb.shape[1], rgb.shape[0], FEATURE_VERSION, desc.astype('<f4').tobytes(), json.dumps(details)))
        return item_id

    def rename(self, item_id, label):
        with self.connect() as db: db.execute('UPDATE images SET label=? WHERE id=?', (label, item_id))

    def nearest(self, item_id, count=8):
        with self.connect() as db:
            query = db.execute('SELECT descriptor FROM images WHERE id=?', (item_id,)).fetchone()
            if query is None: raise KeyError(item_id)
            q = np.frombuffer(query['descriptor'], '<f4')
            rows = db.execute('SELECT id,label,descriptor FROM images WHERE feature_version=? AND id!=?',
                              (FEATURE_VERSION, item_id)).fetchall()
        if np.linalg.norm(q) < 1e-8: return []
        result = []
        for row in rows:
            vector = np.frombuffer(row['descriptor'], '<f4')
            if np.linalg.norm(vector) < 1e-8: continue
            distance = float(np.clip(1-np.dot(q, vector), 0, 2))
            result.append(dict(id=row['id'], label=row['label'], distance=distance))
        return sorted(result, key=lambda row: (row['distance'], row['id']))[:count]

    def embedding(self, limit=1000):
        with self.connect() as db:
            rows = db.execute('SELECT id,descriptor FROM images WHERE feature_version=? ORDER BY created,id LIMIT ?',
                              (FEATURE_VERSION, limit)).fetchall()
        n = len(rows)
        if n < 3:
            return {r['id']:[float(i), 0.] for i, r in enumerate(rows)}
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA
        x = np.stack([np.frombuffer(row['descriptor'], '<f4') for row in rows])
        if np.max(np.std(x, axis=0)) < 1e-8:
            points = np.zeros((n, 2))
        else:
            x = PCA(n_components=min(40, n-1, x.shape[1]), random_state=42).fit_transform(x)
            points = TSNE(perplexity=min(30., max(2., (n-1)/3)), init='random',
                          learning_rate='auto', max_iter=750, random_state=42).fit_transform(x)
        result = {row['id']:point.tolist() for row, point in zip(rows, points)}
        temp = self.root/f'.embedding-{uuid.uuid4().hex}.json'
        temp.write_text(json.dumps(dict(points=result, feature_version=FEATURE_VERSION,
                             note='Exploratory t-SNE layout; nearest search uses original descriptors, not map distance.')))
        temp.replace(self.root/'embedding.json')
        return result


@dataclass(frozen=True)
class ContourSettings:
    width_mm: float = 100.
    levels: int = 6
    low: float = .25
    high: float = .85
    smooth_px: float = 1.2
    simplify_mm: float = .12
    minimum_length_mm: float = 1.5

    def validate(self):
        if not all(np.isfinite(v) for v in asdict(self).values()): raise ValueError('Contour settings must be finite')
        if not 5 <= self.width_mm <= 1000 or not 1 <= self.levels <= 30:
            raise ValueError('Use width 5-1000 mm and 1-30 levels')
        if not 0 < self.low <= self.high < 1: raise ValueError('Use 0 < low <= high < 1')
        if not 0 <= self.smooth_px <= 20 or not 0 <= self.simplify_mm <= 5 or not 0 <= self.minimum_length_mm <= 100:
            raise ValueError('Invalid contour smoothing, simplification or minimum length')


def export_contours(field, destination, settings=ContourSettings(), metadata=None):
    """Marching contour lines -> Shapely clip/simplify -> physical-size SVG."""
    import contourpy
    from shapely.geometry import LineString, box
    settings.validate()
    field = np.asarray(field, np.float32)
    if field.ndim != 2 or min(field.shape) < 2 or not np.isfinite(field).all():
        raise ValueError('Contour input must be a finite 2D field')
    if settings.smooth_px:
        field = cv2.GaussianBlur(field, (0, 0), settings.smooth_px)
    height, width = field.shape
    w = settings.width_mm; h = w*height/width
    boundary = box(0, 0, w, h)
    generator = contourpy.contour_generator(x=np.linspace(0,w,width), y=np.linspace(0,h,height), z=field)
    svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width=f'{w:g}mm', height=f'{h:g}mm',
                     viewBox=f'0 0 {w:g} {h:g}', style='background:white')
    ET.SubElement(svg, 'title').text = 'Wrinkle-strength contours (not height or pressure)'
    preview = np.full((max(2,round(1200*h/w)),1200,3),255,np.uint8)
    paths = 0; length = 0.
    levels = np.linspace(settings.low, settings.high, settings.levels)
    for level in levels:
        group = ET.SubElement(svg, 'g', {'id':f'strength-{level:.3f}', 'fill':'none', 'stroke':'black',
                               'stroke-width':'.2', 'stroke-linecap':'round', 'stroke-linejoin':'round'})
        for coords in generator.lines(float(level)):
            if len(coords) < 2: continue
            clipped = LineString(coords).intersection(boundary)
            segments = [clipped] if clipped.geom_type == 'LineString' else list(getattr(clipped, 'geoms', []))
            for segment in segments:
                if segment.geom_type != 'LineString': continue
                segment = segment.simplify(settings.simplify_mm, preserve_topology=True)
                if segment.length < settings.minimum_length_mm or segment.is_empty: continue
                xy = np.asarray(segment.coords)
                d = 'M '+' L '.join(f'{x:.4f},{y:.4f}' for x,y in xy)
                ET.SubElement(group, 'path', d=d)
                cv2.polylines(preview, [np.rint(xy*1200/w).astype(np.int32)], False, (0,0,0), 1, cv2.LINE_AA)
                paths += 1; length += segment.length
                if paths > 20000: raise ValueError('Too many paths; raise threshold or minimum length')
    destination = Path(destination); destination.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(svg).write(destination, encoding='utf-8', xml_declaration=True)
    Image.fromarray(preview).save(destination.with_suffix('.png'))
    details = dict(settings=asdict(settings), width_mm=w, height_mm=h, paths=paths,
                   total_line_length_mm=length, levels=levels.tolist(), input=metadata or {},
                   note='Artistic print dimensions, not calibrated skin size. Contours measure optical strength, not physical pressure or height.')
    destination.with_suffix('.json').write_text(json.dumps(details, indent=2), encoding='utf8')
    return details
