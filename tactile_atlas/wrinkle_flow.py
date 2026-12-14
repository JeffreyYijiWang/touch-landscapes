"""Phase-seeded, forward/backward-checked wrinkle point tracking."""
import cv2
import numpy as np
from .overlap_study import SIZE, transform, rigid_fit, overlap


def flow_match(a, b, settings):
    points = cv2.goodFeaturesToTrack(b, 350, .015, 8, blockSize=5)
    if points is None or len(points) < 16: return None
    window = cv2.createHanningWindow(SIZE, cv2.CV_32F)
    starts = []
    for angle in (-12, -6, 0, 6, 12):
        m = np.eye(3); m[:2] = cv2.getRotationMatrix2D((280, 200), angle, 1)
        rotated = cv2.warpAffine(b, m[:2], SIZE)
        shift, response = cv2.phaseCorrelate(rotated.astype(np.float32), a.astype(np.float32), window)
        if not np.isfinite(shift).all() or response < .06: continue
        m[:2, 2] += shift
        starts.append((response, m))
    results = []
    for response, seed in sorted(starts, key=lambda v: v[0], reverse=True)[:2]:
        initial = transform(points[:, 0], seed).astype(np.float32).reshape(-1, 1, 2)
        params = dict(winSize=(25, 25), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, .01))
        target, good, err = cv2.calcOpticalFlowPyrLK(b, a, points, initial,
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params)
        if target is None: continue
        back, bgood, _ = cv2.calcOpticalFlowPyrLK(a, b, target, None, **params)
        if back is None: continue
        pa, pb = target[:, 0], points[:, 0]
        keep = good.ravel().astype(bool) & bgood.ravel().astype(bool)
        keep &= np.isfinite(pa).all(1) & (err.ravel() < 18)
        keep &= np.linalg.norm(back[:, 0]-pb, axis=1) < 1.25
        keep &= (pa[:, 0]>12)&(pa[:, 0]<548)&(pa[:, 1]>12)&(pa[:, 1]<388)
        if settings.exclude_stationary: keep &= np.linalg.norm(pa-pb, axis=1) >= 8
        pa, pb = pa[keep], pb[keep]
        minimum = max(12, settings.min_inliers)
        if len(pa) < minimum: continue
        affine, mask = cv2.estimateAffinePartial2D(pb, pa, method=cv2.RANSAC,
                ransacReprojThreshold=settings.reprojection_px, maxIters=2000, confidence=.995)
        if affine is None or not .9 < np.linalg.norm(affine[:, 0]) < 1.1: continue
        use = mask.ravel().astype(bool)
        if use.sum() < minimum: continue
        m = rigid_fit(pb[use], pa[use])
        errors = np.linalg.norm(transform(pb, m)-pa, axis=1)
        use = errors < settings.reprojection_px
        if use.sum() < minimum or use.mean() < max(.35, settings.min_inlier_fraction): continue
        if cv2.contourArea(cv2.convexHull(pa[use])) < 1500: continue
        m = rigid_fit(pb[use], pa[use]); area = overlap(m)
        if area['a_percent'] < 3: continue
        # Hold-out image-level check; points alone may align periodic ridges incorrectly.
        warped = cv2.warpAffine(b.astype(np.float32), m[:2], SIZE)
        valid = cv2.warpAffine(np.ones(b.shape, np.uint8), m[:2], SIZE).astype(bool)
        valid[:16] = valid[-16:] = False; valid[:, :16] = valid[:, -16:] = False
        if valid.sum() < 1000 or np.std(warped[valid]) < 1 or np.std(a[valid]) < 1: continue
        correlation = float(np.corrcoef(a[valid], warped[valid])[0, 1])
        if correlation < .15: continue
        stationary = bool(np.median(np.linalg.norm(pa[use]-pb[use], axis=1)) < 8)
        if stationary and settings.exclude_stationary: continue
        error = float(np.median(np.linalg.norm(transform(pb[use], m)-pa[use], axis=1)))
        results.append(dict(matrix=m.tolist(), points_a=pa[use].tolist(), points_b=pb[use].tolist(),
                            inliers=int(use.sum()), matches=len(pa), median_error_px=error,
                            channel='phase_lk', support=['phase_lk'], unique_landmarks=int(use.sum()),
                            phase_response=float(response), optical_correlation=correlation,
                            overlap=area, sensor_fixed_warning=stationary,
                            quality=10+min(40, int(use.sum()))-2*error-50*stationary))
    return max(results, key=lambda r: r['quality']) if results else None
