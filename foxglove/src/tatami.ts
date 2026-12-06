import * as T from "three";

/** Wrap the mat over the rounded tabletop in the source GLB's Y-up coordinates. */
export function applyTatami(desk: T.Object3D, texture: T.Texture) {
  const top = desk.getObjectByName("Top_R50_thickness25") as T.Mesh | undefined;
  if (!top?.isMesh || Array.isArray(top.material)) throw new Error("机の天板メッシュを取得できません");

  const geometry = top.geometry;
  const positions = geometry.getAttribute("position");
  const normals = geometry.getAttribute("normal");
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox!;
  const width = max.x - min.x;
  const depth = max.z - min.z;
  const uv = new Float32Array(positions.count * 2);
  for (let i = 0; i < positions.count; i++) {
    // Fold the edge down the existing sidewall. The top stays on the measured plane.
    const drop = max.y - positions.getY(i);
    const x = positions.getX(i) - drop * normals.getX(i);
    const z = positions.getZ(i) - drop * normals.getZ(i);
    uv[i * 2] = (x - min.x) / width;
    uv[i * 2 + 1] = (max.z - z) / depth;
  }
  geometry.setAttribute("uv", new T.BufferAttribute(uv, 2));

  const covered: number[] = [], underside: number[] = [];
  const index = geometry.getIndex();
  const count = index?.count ?? positions.count;
  for (let i = 0; i < count; i += 3) {
    const a = index ? index.getX(i) : i;
    const b = index ? index.getX(i + 1) : i + 1;
    const c = index ? index.getX(i + 2) : i + 2;
    const faces = normals.getY(a) < -0.999 ? underside : covered;
    faces.push(a, b, c);
  }
  geometry.setIndex(covered.concat(underside));
  geometry.clearGroups();
  geometry.addGroup(0, covered.length, 0);
  geometry.addGroup(covered.length, underside.length, 1);

  texture.colorSpace = T.SRGBColorSpace;
  const mat = new T.MeshStandardMaterial({ map: texture, color: 0xe0e4f2, roughness: 1 });
  top.material = [mat, top.material];
}
