import * as T from "three";
import { originMatrix, RobotAsset } from "./model";

export function robotLinks(asset: RobotAsset) {
  const links = new Map<string, T.Group>();
  const geometries = new Map<string, T.BufferGeometry>();
  const materials = [0xc1cbd0, 0x94a5ad, 0xb5c0c5].map(color =>
    new T.MeshStandardMaterial({ color, roughness: .68, metalness: .23, side: T.DoubleSide }),
  );
  asset.links.forEach((link, i) => {
    const group = new T.Group();
    group.matrixAutoUpdate = false;
    links.set(link.name, group);
    for (const v of link.visuals) {
      let geometry = geometries.get(v.mesh);
      if (!geometry) {
        const mesh = asset.meshes[v.mesh];
        geometry = new T.BufferGeometry();
        geometry.setAttribute("position", new T.Float32BufferAttribute(mesh.positions, 3));
        geometry.setIndex(mesh.indices);
        geometry.computeVertexNormals();
        geometries.set(v.mesh, geometry);
      }
      const mesh = new T.Mesh(geometry, materials[i % materials.length]);
      mesh.applyMatrix4(originMatrix(v));
      group.add(mesh);
    }
  });
  return links;
}
