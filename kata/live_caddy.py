"""Depth-first caddy identification for the live operator overlay."""
from copy import copy
from functools import cached_property
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .detection import NoTarget
from .taught import checked
from .utensil_depth import match_caddy_lid


class LiveCaddy:
    def __init__(self, library, model, table):
        self.directory = library / "references/sadocomplete-caddy"
        self.rules = json.loads((self.directory / "manifest.json").read_bytes())
        self.model = model
        self.table = table

    @cached_property
    def templates(self):
        return [cv2.imread(str(checked(self.directory / view["file"], view["sha256"])), cv2.IMREAD_GRAYSCALE)
                for view in self.rules["templates"]]

    def candidates(self, images):
        x, y, z, _, workspace, above, _ = images
        low, high = self.rules["lid_height_m"]
        mask = workspace & (above >= low) & (above <= high)
        opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
        for index, (u, v, w, h, area) in enumerate(stats[1:], 1):
            if area < 150 or not (15 <= w <= 85 and 12 <= h <= 85):
                continue
            region = np.s_[v:v+h, u:u+w]
            inside = labels[region] == index
            pts = np.column_stack([a[region][inside] for a in (x, y, z, above)])
            top = pts[pts[:, 3] >= np.quantile(pts[:, 3], .8) - .005]
            lower, upper = np.quantile(top[:, :3], [.03, .97], axis=0)
            span = upper - lower
            if span[2] > .018 or not np.all((span[:2] > .030) & (span[:2] < .085)):
                continue
            lid = (lower + upper) / 2
            radius2 = (x-lid[0])**2 + (y-lid[1])**2
            # The whisk also has a round cross section in this height band.
            # Check the uncut cloud for bristles extending above the putative lid.
            core = workspace & (radius2 < .024**2)
            if not core.any() or np.quantile(above[core], .9) > high:
                continue
            # A bowl rim can fit a partial cylinder but has no filled lid.
            if np.mean(np.abs(z[core] - lid[2]) < .008) < .40:
                continue
            selected = workspace & (above > .012) & (above <= high) & (radius2 < .036**2)
            points = np.column_stack([a[selected] for a in (x, y, z)])
            # Share the spatial index but never seed one candidate with another's fit.
            model = copy(self.model)
            model.last = None
            fit = model.fit(points, lid - self.table[:3, 2] * self.model.size[2]/2, self.table)
            if fit is not None:
                yield lid, fit

    def locate(self, images, color, whisk):
        candidates = list(self.candidates(images))
        if not candidates:
            return None
        if len(candidates) == 1:
            lid, fit = candidates[0]
            axis = Rotation.from_quat(fit["orientation_xyzw"]).as_matrix()[:, 2]
            if (fit["fit_rmse_m"] <= .0035 and axis @ self.table[:3, 2] > .96
                    and (whisk is None or np.linalg.norm(lid[:2] - whisk[:2]) > .045)):
                return dict(fit, lid_xyz_m=lid.tolist())
        # Only uncertain geometry pays for rotated pattern matching. Never use
        # a lid from another part of the scene to validate a different mesh.
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        xyz, quality, _ = match_caddy_lid(gray, images, self.rules, self.templates)
        matches = [fit for lid, fit in candidates if np.linalg.norm(lid - xyz) <= .020]
        if len(matches) == 1:
            return dict(matches[0], lid_xyz_m=xyz.tolist(), lid_match_score=quality["match_score"])
        raise NoTarget("棗の蓋と一致する点群を一つに絞れません")
