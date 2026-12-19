import type { Configuration } from "webpack";

export function webpack(config: Configuration): Configuration {
  // Installed panels have no filesystem access, so models and textures travel with the extension.
  config.module!.rules!.push({ test: /\.(glb|jpg|wav)$/, type: "asset/inline" });
  return config;
}
