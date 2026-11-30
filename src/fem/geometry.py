"""Single-hole ID and two-hole same-family OOD geometry.

Mesh, SDF and hydraulic measurements share one polygonal outline. Circular
arcs use the configured resolution, so the FE boundary and SDF agree exactly.
"""
import hashlib
import json
import numpy as np


def hole_boundary(hole, segments=96):
    if hole['family'] == 'circle':
        theta = np.linspace(0, 2*np.pi, segments, endpoint=False)
        points = hole['diameter']/2*np.column_stack((np.cos(theta), np.sin(theta)))
    elif hole['family'] == 'rectangle':
        w, height, r = hole['width'], hole['height'], hole['corner_radius']
        if not 0 < r < min(w, height)/2:
            raise ValueError('Rounded rectangle requires 0 < radius < half the smaller side.')
        a, b = w/2-r, height/2-r
        points = []
        for cx, cy, start in ((a, -b, -np.pi/2), (a, b, 0), (-a, b, np.pi/2), (-a, -b, np.pi)):
            theta = np.linspace(start, start+np.pi/2, max(2, segments//4)+1)
            points.extend(np.column_stack((cx+r*np.cos(theta), cy+r*np.sin(theta))))
        points = np.asarray(points)
    else:
        raise ValueError('Only circle and rounded rectangle holes are supported.')
    angle = hole.get('rotation', 0.)
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]]) + [hole['cx'], hole['cy']]


def area_perimeter(points):
    x, y = points.T
    area = abs(np.sum(x*np.roll(y, -1)-np.roll(x, -1)*y))/2
    perimeter = np.linalg.norm(np.roll(points, -1, axis=0)-points, axis=1).sum()
    return float(area), float(perimeter)


def signed_distance(x, y, points):
    """Negative inside the hole; minimum segment distance plus ray casting."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    qx, qy = x.ravel(), y.ravel()
    d2, inside = np.full(qx.shape, np.inf), np.zeros(qx.shape, bool)
    for start, end in zip(points, np.roll(points, -1, axis=0)):
        edge = end-start
        length2 = float(edge @ edge)
        if length2 <= 1e-28:
            raise ValueError('Zero-length boundary segment.')
        t = np.clip(((qx-start[0])*edge[0]+(qy-start[1])*edge[1])/length2, 0, 1)
        d2 = np.minimum(d2, (qx-start[0]-t*edge[0])**2+(qy-start[1]-t*edge[1])**2)
        if edge[1] != 0:
            inside ^= ((start[1] > qy) != (end[1] > qy)) & (qx < start[0]+edge[0]*(qy-start[1])/edge[1])
    return np.where(inside, -np.sqrt(d2), np.sqrt(d2)).reshape(x.shape)


def polygons_overlap(a, b):
    """Separating-axis test; all supported hole outlines are convex."""
    for polygon in (a, b):
        edges = np.roll(polygon, -1, axis=0)-polygon
        for edge in edges:
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def case_boundaries(cfg, case):
    holes = case['holes']
    if len(holes) not in (1, 2) or any(h['family'] != case['family'] for h in holes):
        raise ValueError('A case must contain one or two holes of the same family.')
    boundaries = [hole_boundary(h, cfg.curved_boundary_segments) for h in holes]
    for points in boundaries:
        low, high = points.min(axis=0), points.max(axis=0)
        clearance = min(*low, cfg.Lx-high[0], cfg.Ly-high[1])
        if clearance < cfg.minimum_clearance-1e-12:
            raise ValueError('Hole violates the outer-wall clearance.')
    if len(boundaries) == 2:
        a, b = boundaries
        gap = min(signed_distance(*a.T, b).min(), signed_distance(*b.T, a).min())
        if polygons_overlap(a, b) or gap < cfg.minimum_clearance-1e-12:
            raise ValueError('Holes overlap or violate the inter-hole clearance.')
    return boundaries


def case_sdf(x, y, boundaries):
    return np.minimum.reduce([signed_distance(x, y, p) for p in boundaries])


def geometry_key(case):
    outlines = []
    for hole in case['holes']:
        if hole['family'] == 'circle':
            values = ['circle', np.rint(np.array([hole['cx'], hole['cy'], hole['diameter']])/1e-11).astype(np.int64).tolist()]
        else:
            values = ['rectangle', sorted(map(tuple, np.rint(hole_boundary(hole)/1e-11).astype(np.int64).tolist()))]
        outlines.append(json.dumps(values, sort_keys=True))
    return hashlib.sha256(json.dumps(sorted(outlines)).encode()).hexdigest()


def build_mesh(cfg, boundaries):
    from netgen.geom2d import SplineGeometry
    from ngsolve import Mesh
    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (cfg.Lx, cfg.Ly), leftdomain=1, rightdomain=0,
                     bcs=['bottom', 'right', 'top', 'left'])
    for index, points in enumerate(boundaries):
        ids = [geo.AppendPoint(float(x), float(y)) for x, y in points]
        for start, end in zip(ids, ids[1:]+ids[:1]):
            geo.Append(['line', start, end], leftdomain=0, rightdomain=1, bc=f'hole_{index}')
    return Mesh(geo.GenerateMesh(maxh=cfg.maxh))
