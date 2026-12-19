"""Register a visible D435 surface to the centered Z-up SAM3D mesh, in robot metres."""
import json
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def kettle_scale(spec, radii):
    model = spec["body_radii_m"]
    xy = sum(radii[:2]) / sum(model[:2])
    return np.array([xy, xy, radii[2] / model[2]])


def rotation_between(a, b):
    """Shortest rotation carrying unit vector a to b, including the antipodal case."""
    cross = np.cross(a, b)
    sine = np.linalg.norm(cross)
    cosine = np.clip(a @ b, -1., 1.)
    if sine > 1e-8:
        return Rotation.from_rotvec(cross * (np.arctan2(sine, cosine) / sine)).as_matrix()
    if cosine > 0:
        return np.eye(3)
    axis = np.eye(3)[np.argmin(np.abs(a))]
    axis = np.cross(a, axis)
    return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()


def equivalent_rotation(measured, prior, order):
    if order == 0:
        # Depth gives the axis of a round vessel. Preserve twist about that axis.
        return rotation_between(prior[:, 2], measured[:, 2]) @ prior
    if order == 1:
        return measured
    copies = measured @ Rotation.from_euler("z", np.arange(order)*2*np.pi/order).as_matrix()
    return max(copies, key=lambda r: np.trace(prior.T @ r))


def bowl_rim(points, center, diameter, table):
    """Estimate the lip plane from the upper edge in independent angular sectors."""
    local = (points-center) @ table[:3,:3]
    radius = np.linalg.norm(local[:,:2], axis=1)
    local = local[(radius > .30*diameter) & (radius < .67*diameter)]
    bins = np.floor((np.arctan2(local[:,1], local[:,0])+np.pi)*12/(2*np.pi)).astype(int) % 12
    rim = []
    for i in range(12):
        sector = local[bins == i]
        if len(sector) >= 3:
            rim.append(sector[np.argmin(np.abs(sector[:,2]-np.quantile(sector[:,2], .88)))])
    if len(rim) < 8:
        return None
    rim = np.asarray(rim)
    tri = rim[np.asarray(list(combinations(range(len(rim)), 3)))]
    normals = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    norms = np.linalg.norm(normals, axis=1)
    use = norms > diameter**2*.065
    if not use.any():
        return None
    normals = normals[use]/norms[use,None]
    normals *= np.where(normals[:,2:3] >= 0, 1, -1)
    distance = np.abs(np.einsum("ijk,ik->ij", rim-tri[use,0,None,:], normals))
    distance[normals[:,2] < .45] = np.inf
    err = np.sort(distance, axis=1)
    winner = np.argmin(err[:,:max(6,round(.75*len(rim)))].mean(axis=1))
    keep = distance[winner] < max(.0035, diameter*.04)
    if keep.sum() < max(7,.7*len(rim)):
        return None
    inliers = rim[keep]
    _, span, vt = np.linalg.svd(inliers-inliers.mean(0),full_matrices=False)
    if span[1] < diameter*.40:
        return None
    axis = vt[-1] * (1 if vt[-1,2] >= 0 else -1)
    return table[:3,:3] @ axis


class SurfaceModel:
    def __init__(self, points, symmetry, *, rim=False, spout_axis=None):
        self.points = points
        self.tree = cKDTree(points)
        self.size = np.ptp(points, axis=0)
        self.radius = float(self.size.max())
        self.symmetry = symmetry
        self.rim = rim
        self.spout_axis = spout_axis
        self.last = None

    def distances(self, points, rotation, center):
        return self.tree.query((points-center) @ rotation)

    def align(self, points, rotation, center, depth_center, support, *, fixed_axis=None):
        # ICP maps local mesh samples to their visible RGB-D correspondences.
        for _ in range(8):
            distance, indices = self.distances(points, rotation, center)
            keep = distance <= np.quantile(distance, .84)
            a, b = self.points[indices[keep]], points[keep]
            ma, mb = a.mean(0), b.mean(0)
            u, _, vt = np.linalg.svd((a-ma).T @ (b-mb))
            v = vt.T
            v[:, -1] *= np.sign(np.linalg.det(v @ u.T))
            rotation = v @ u.T
            if fixed_axis is not None:
                rotation = rotation_between(rotation[:,2], fixed_axis) @ rotation
            center = mb - rotation @ ma
            # Single-view correspondences alone can slide far inside a partial surface.
            delta = center-depth_center
            center = depth_center + delta * min(1., self.radius*.27 / max(1e-9, np.linalg.norm(delta)))
        dist, _ = self.distances(points, rotation, center)
        rmse = np.sqrt(np.mean(np.sort(dist)[:max(1,int(len(dist)*.85))]**2))
        penalty = .07*np.linalg.norm(center-depth_center)
        if support is not None:
            # When the observed bottom is on the tabletop, penalize a mesh crossing it.
            normal, origin = support
            bottom = center @ normal + np.quantile(self.points @ (rotation.T @ normal), .015)
            penalty += .24 * abs(bottom - origin @ normal)
            penalty += .09*self.radius * np.arccos(np.clip(rotation[:,2] @ normal, -1., 1.))
        return float(rmse + penalty), float(rmse), rotation, center

    def fit(self, raw, center, table, direction=None):
        if len(raw) < 18:
            return None
        pts = raw[np.linspace(0, len(raw)-1, min(len(raw), 112), dtype=int)]
        extent = np.ptp(pts, axis=0)
        spread = np.linalg.svd(pts-pts.mean(0), compute_uv=False)/np.sqrt(len(pts))
        if spread[1] < max(.002, self.radius*.035) or np.linalg.norm(extent) < self.radius*.30:
            return None
        normal = table[:3,2]
        heights = (raw-table[:3,3]) @ normal
        on_table = np.quantile(heights, .04) < .034
        support = (normal, table[:3,3]) if on_table else None
        up = table[:3,:3]
        prior = self.last[0] if self.last is not None else up
        signature = np.quantile(pts-center, [.15,.5,.85], axis=0)
        if self.rim:
            axis = bowl_rim(raw, center, max(self.size[:2]), table)
            # Dark glazed rims often lose their far edge. On a supported bowl
            # choose the tabletop normal unless the rim resolves a substantial lean.
            support_axis = on_table and (axis is None or axis @ normal > np.cos(np.deg2rad(22)))
            if support_axis:
                axis = normal
            if axis is None:
                return None
            rotation = rotation_between(prior[:,2], axis) @ prior
            _, rmse, rotation, origin = self.align(pts, rotation, center, center, None, fixed_axis=axis)
            if rmse > max(.005, self.radius*.095):
                return None
            pose = self.result(equivalent_rotation(rotation, prior, 0), origin, center, signature, "axis_only", rmse)
            pose["method"] = "table_support" if support_axis else "rim_fit"
            return pose
        heading = None
        if direction is not None and self.spout_axis is not None:
            flat = direction-normal*(normal @ direction)
            if np.linalg.norm(flat) > .55:
                heading = flat/np.linalg.norm(flat)

        def heading_cost(rotations):
            if heading is None:
                return 0.
            axes = rotations @ self.spout_axis
            flat = axes - np.expand_dims(axes @ normal, -1)*normal
            length = np.maximum(np.linalg.norm(flat, axis=-1), 1e-6)
            return self.radius*.16 * (1-np.clip((flat @ heading)/length, -1., 1.))

        if self.last is not None:
            r0, t0, prev_center, prev_sig, previous_kind = self.last
            if np.linalg.norm(center-prev_center) < .008 and np.max(np.abs(signature-prev_sig)) < .004:
                moved = t0 + center-prev_center
                d, _ = self.distances(pts, r0, moved)
                error = np.sqrt(np.mean(np.sort(d)[:int(.85*len(d))]**2))
                if error < max(.004, .075*self.radius) and heading_cost(r0) < .002 and (heading is None or previous_kind == "full"):
                    return self.result(r0, moved, center, signature, previous_kind, error)

        headings = max(1, 24//self.symmetry) if self.symmetry else 1
        seeds = list(up @ Rotation.from_euler("z", np.arange(headings)*2*np.pi/max(1,self.symmetry)/headings).as_matrix())
        seeds.append(prior)
        if heading is not None:
            loc = up.T @ heading
            yaw = np.arctan2(loc[1],loc[0])-np.arctan2(self.spout_axis[1],self.spout_axis[0])
            seeds.append(up @ Rotation.from_euler("z", yaw).as_matrix())
        # A lifted or leaning utensil may point along either a broad or a thin
        # principal direction of this partial view. Evaluate both against its mesh.
        _, axes = np.linalg.eigh(np.cov(pts.T))
        for axis in (axes[:,0], axes[:,-1]):
            axis = axis if axis @ prior[:,2] >= 0 else -axis
            oriented = rotation_between(prior[:,2], axis) @ prior
            seeds.append(oriented)
            if self.symmetry == 1:
                seeds.extend(oriented @ Rotation.from_euler("z", [np.pi/2,np.pi,3*np.pi/2]).as_matrix())

        seeds = np.array(seeds)
        offsets = (pts-center) @ seeds
        distances, _ = self.tree.query(offsets)
        coarse = np.mean(np.sort(distances, axis=1)[:,:int(len(pts)*.85)], axis=1)
        coarse += heading_cost(seeds)
        selected = list(np.argsort(coarse)[:3])
        fits = [self.align(pts, seeds[i], center, center, support) for i in selected]
        if support is not None:
            level = int(np.argmin(coarse[:headings]))
            fits.append(self.align(pts, seeds[level], center, center, support, fixed_axis=normal))
        best = min(fits, key=lambda x:x[0]+heading_cost(x[2]))
        _, rmse, rotation, origin = best
        if rmse > max(.004, self.radius*.095):
            return None
        kind = "full" if self.symmetry == 1 else "axis_only" if self.symmetry == 0 else "symmetric"
        if self.symmetry == 1:
            # An indistinct view of e.g. a kettle body may not resolve its spout.
            opposite = [i for i,r in enumerate(seeds) if (r[:,0] @ rotation[:,0]) < -.25]
            if (heading is None and opposite and min(coarse[i] for i in opposite) < min(coarse) + .007*self.radius
                    or heading_cost(rotation) > .004):
                kind = "ambiguous"
                if self.last is not None:
                    rotation = equivalent_rotation(rotation, prior, 0)
        rotation = equivalent_rotation(rotation, prior, self.symmetry)
        result = self.result(rotation, origin, center, signature, kind, rmse)
        if heading is not None and kind == "full":
            result["method"] = "mesh_landmarks"
        return result

    def result(self, rotation, origin, center, signature, kind, rmse):
        self.last = rotation, origin, center, signature, kind
        return dict(orientation_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(), position_m=origin.tolist(), method="mesh_fit",
                    orientation_constraint=kind, fit_rmse_m=round(float(rmse), 5))


class ToolPoseEstimator:
    def __init__(self, directory, catalog):
        data = json.loads((directory/"pose-models.json").read_bytes())
        self.models = {}
        for ident, model in data["models"].items():
            if model["size_m"] != catalog[ident]["size_m"]:
                raise ValueError(f"GLB calibration and physical dimensions disagree for {ident}")
            points = np.asarray(model["points"], dtype=float)*data["unit_m"]
            self.models[ident] = SurfaceModel(points, catalog[ident]["yaw_symmetry_order"],
                                                 rim=ident in {"tea_bowl", "black_bowl"},
                                                 spout_axis=catalog[ident].get("spout_axis"))

    def reset(self):
        for model in self.models.values():
            model.last = None

    def fit(self, centers, surfaces, table, directions=None):
        result = {}
        for ident, points in surfaces.items():
            if ident in self.models:
                pose = self.models[ident].fit(points, centers[ident], table, (directions or {}).get(ident))
                if pose is not None:
                    result[ident] = pose
        return result
