"""Multimodal crease edges and a tangent-continuation model in the scan plane."""
from collections import defaultdict
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .wrinkles import thin

CROSS_CELL_GAP_MM = .85

@dataclass(frozen=True)
class Thresholds:
    edge_percent: int = 65
    prominence_percent: int = 60
    min_extent_mm: float = .15
    # RGB, depth, normal. Percentages of each component's adaptive Canny high threshold.
    feed_levels: tuple | None = None

    def __post_init__(self):
        if not (15 <= self.edge_percent <= 200 and 10 <= self.prominence_percent <= 200
                and .05 <= self.min_extent_mm <= 1.2):
            raise ValueError('Wrinkle thresholds outside their supported range')
        if self.feed_levels is not None:
            levels = tuple(tuple(map(float,pair)) for pair in self.feed_levels)
            if len(levels)!=3 or any(len(pair)!=2 or not (.05<=pair[0]<=pair[1]<=400) for pair in levels):
                raise ValueError('Each Canny channel needs 0.05% ≤ low ≤ high ≤ 400%')
            object.__setattr__(self,'feed_levels',levels)

    def canny_levels(self):
        return self.feed_levels or ((.45*self.edge_percent,self.edge_percent),)*3


STANDARD = Thresholds(100,100,.30)


def canny_fields(fields, edge_percent=100, *, levels=None):
    """Find hysteresis edges independently in each scalar component."""
    edges = np.zeros(fields[0].shape, bool)
    for field in fields:
        low, high = np.percentile(field, [1, 99])
        if high-low < 1e-6:
            if np.ptp(field) < 1e-6:
                continue
            low, high = field.min(), field.max()
        scaled = np.clip((field-low)*(255/(high-low)), 0, 255).astype(np.uint8)
        gx = cv2.Sobel(scaled, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(scaled, cv2.CV_32F, 0, 1)
        magnitude = cv2.magnitude(gx, gy)
        mid = np.median(magnitude)
        noise = 1.4826*np.median(np.abs(magnitude-mid))
        reference = max(18., mid+3*noise)/100
        low_pct,high_pct = levels or (.45*edge_percent,edge_percent)
        edges |= cv2.Canny(scaled,low_pct*reference,high_pct*reference,L2gradient=True)!=0
    return edges


def crease_edges(rgb, depth, normals, blank, width_mm, height_mm, thresholds=STANDARD):
    h,w = depth.shape
    px,py = width_mm/w, height_mm/h
    scale = max(px,py)
    def blur(field, mm):
        return cv2.GaussianBlur(field,(0,0),max(.65,mm/px),sigmaY=max(.65,mm/py))
    def nearby(field, mm):
        rx,ry = math.ceil(mm/px),math.ceil(mm/py)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rx+1,2*ry+1))
        return cv2.dilate(field.astype(np.uint8),kernel).astype(bool)

    rgb_signal = rgb.astype(np.float32)
    if blank is not None:
        rgb_signal -= blank
    rgb_signal = blur(rgb_signal,.045)
    rgb_level,depth_level,normal_level = thresholds.canny_levels()
    rgb_edges = canny_fields(cv2.split(rgb_signal-blur(rgb_signal,.5)),levels=rgb_level)
    z = blur(depth,.045)
    z -= blur(z,.50)
    depth_edges = canny_fields([z],levels=depth_level)
    # Convert unit normals to signed slope, so a ridge and a valley turn oppositely.
    slope = -normals[:,:,:2]/np.maximum(normals[:,:,2:3],.05)
    slope = blur(slope,.045)
    slope -= blur(slope,.50)
    normal_edges = canny_fields(cv2.split(slope),levels=normal_level)
    dxx = cv2.Sobel(z,cv2.CV_32F,2,0)/(4*px*px)
    dyy = cv2.Sobel(z,cv2.CV_32F,0,2)/(4*py*py)
    dxy = cv2.Sobel(z,cv2.CV_32F,1,1)/(4*px*py)
    theta = .5*np.arctan2(2*dxy,dxx-dyy)
    ux,uy = np.cos(theta),np.sin(theta)
    yy,xx = np.indices(z.shape,dtype=np.float32)
    def sample(field, mm):
        return cv2.remap(field,xx+mm*ux/px,yy+mm*uy/py,cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    curvature = .5*(dxx+dyy)
    spread = np.hypot(.5*(dxx-dyy),dxy)
    valley = (curvature+spread > 1.6*np.abs(curvature-spread))
    valley &= (sample(z,scale)>z) & (sample(z,-scale)>z)
    prominence = np.minimum(sample(z,.13),sample(z,-.13))-z
    noise = depth-blur(depth,.045)
    floor = max(1e-6,2*1.4826*np.median(np.abs(noise-np.median(noise)))) * thresholds.prominence_percent/100
    delta = sample(slope,.13)-sample(slope,-.13)
    turning = delta[:,:,0]*ux + delta[:,:,1]*uy
    valley &= (turning>0) & (prominence>floor)
    valley &= nearby(depth_edges,.14) & nearby(normal_edges,.14)
    valley &= nearby(rgb_edges,.14) | (prominence>2*floor)
    # Need measured flanks on both sides of a candidate.
    valley &= (xx*px>=.16)&((w-1-xx)*px>=.16)&(yy*py>=.16)&((h-1-yy)*py>=.16)
    skeleton = thin(valley)
    _,labels,stats,_ = cv2.connectedComponentsWithStats(skeleton.astype(np.uint8),8)
    keep = np.hypot(stats[:,cv2.CC_STAT_WIDTH]*px,stats[:,cv2.CC_STAT_HEIGHT]*py)>=thresholds.min_extent_mm
    keep[0] = False
    return keep[labels],theta,{'rgb':rgb_edges,'depth':depth_edges,'normal':normal_edges}


def sensor_pattern(mask, theta, pitch):
    """Nearest crease orientation in a 0.08 mm band, in camera coordinates."""
    region = np.full(mask.shape,255,np.uint8)
    if mask.any():
        dist,labels = cv2.distanceTransformWithLabels((~mask).astype(np.uint8),cv2.DIST_L2,5,
                                                      labelType=cv2.DIST_LABEL_PIXEL)
        angles = np.zeros(int(labels.max())+1,np.uint8)
        angles[labels[mask]] = (np.rad2deg(theta[mask]) % 180).astype(np.uint8)
        near = dist*pitch <= .08
        region[near] = angles[labels[near]]
    return region


def recurrent_votes(mask, pattern, neighbor):
    difference = np.abs(pattern.astype(np.int16)-neighbor)
    return mask & (neighbor!=255) & ((difference<=25)|(difference>=155))


def trace_paths(mask, pixel_mm, min_length=.30):
    """Walk skeleton paths, ending at junctions so crossings retain separate identities."""
    pixels = set(zip(*np.nonzero(mask)))
    adjacent = {}
    for y,x in pixels:
        near = []
        for dy,dx in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)):
            other = y+dy,x+dx
            if other in pixels and not (dx and dy and ((y,x+dx) in pixels or (y+dy,x) in pixels)):
                near.append(other)
        adjacent[y,x] = near
    remaining = {p for p,n in adjacent.items() if len(n)<=2}
    ends = sorted(p for p in remaining if sum(q in remaining for q in adjacent[p])<2)
    paths = []
    for start in ends+sorted(remaining):
        if start not in remaining:
            continue
        chain = [start]
        remaining.remove(start)
        while True:
            q = next((q for q in adjacent[chain[-1]] if q in remaining),None)
            if q is None:
                break
            chain.append(q)
            remaining.remove(q)
        points = np.array(chain,dtype=np.float32)[:,::-1]
        length = np.linalg.norm(np.diff(points,axis=0)*pixel_mm,axis=1).sum()
        if length >= min_length:
            closed = len(chain)>2 and start in adjacent[chain[-1]]
            paths.append((points,closed))
    return paths


def connect_traces(traces):
    """Mutual, unambiguous endpoint matches using a distance and tangent cost."""
    ends = []
    bins = defaultdict(list)
    for trace in traces:
        if trace['closed']:
            continue
        coords = trace['xy_mm']
        for side,path in enumerate((coords,coords[::-1])):
            distances = np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))
            index = min(1+int(np.searchsorted(distances,.20)),len(path)-1)
            vector = path[0]-path[index]
            norm = np.linalg.norm(vector)
            if norm < .06:
                continue
            loc = path[0]
            key = tuple(np.floor(loc/CROSS_CELL_GAP_MM).astype(int))
            bins[key].append(len(ends))
            ends.append((trace['id'],trace['cell'],side,loc,vector/norm,key))
    options = defaultdict(list)
    for i,(tid,cell,_,loc,tangent,key) in enumerate(ends):
        for ix in range(key[0]-1,key[0]+2):
            for iy in range(key[1]-1,key[1]+2):
                for j in bins[ix,iy]:
                    other,other_cell,_,target,heading,_ = ends[j]
                    if j<=i or other==tid or max(abs(a-b) for a,b in zip(cell,other_cell))>1:
                        continue
                    gap = float(np.linalg.norm(target-loc))
                    limit = .45 if cell==other_cell else CROSS_CELL_GAP_MM
                    if gap < 1e-5 or gap>limit:
                        continue
                    direction = (target-loc)/gap
                    align_a,align_b = float(tangent@direction),float(-heading@direction)
                    if min(align_a,align_b)<math.cos(math.radians(35)) or -heading@tangent < math.cos(math.radians(30)):
                        continue
                    cost = gap/limit + 2*(2-align_a-align_b)
                    options[i].append((cost,j,gap))
                    options[j].append((cost,i,gap))
    choices = {}
    for i,items in options.items():
        items.sort()
        if len(items)==1 or items[1][0]-items[0][0]>=.15:
            choices[i] = items[0]
    links = []
    for i,(cost,j,gap) in choices.items():
        if j<=i or j not in choices or choices[j][1]!=i:
            continue
        a,b = ends[i],ends[j]
        links.append(dict(a=a[0],b=b[0],cell_a=a[1],cell_b=b[1],gap_mm=round(gap,4),
                          cost=round(cost,4),xy_mm=[a[3].tolist(),b[3].tolist()]))
    return links
