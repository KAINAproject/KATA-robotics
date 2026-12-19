import tools from "./placementTools.jpg";
import right from "./placementRight.jpg";

// Source D435 pixel coordinates. Anchor the visible reference point, not the
// bounding box centre (particularly for the spout and the tall whisk).
const photos: Record<string, [number, number, string]> = {
  "やかん": [383, 204, "M298 184 Q283 182 277 151 L266 149 268 119 276 118 274 100 Q336 59 412 105 L424 134 Q457 144 463 181 L504 164 Q514 154 531 166 L499 199 472 223 C453 301 310 309 297 216 Z M296 176 Q310 135 357 128 Q318 107 282 143 L291 171 Z"],
  "棗": [639, 251, "M594 246 C595 195 683 197 685 249 L678 299 C669 333 608 327 602 300 Z"],
  "茶筅": [782, 223, "M739 201 C734 151 820 146 828 192 Q831 215 795 251 L785 292 Q779 307 754 296 L756 254 Q741 221 739 201 Z"],
  "茶巾": [928, 418, "M882 395 L889 393 889 382 Q913 383 953 377 Q970 374 964 397 L974 435 965 455 Q928 451 897 457 L889 436 889 411 882 404 Z"],
  "茶碗・右": [700, 272, "M634 282 C633 251 648 210 682 209 C724 204 773 258 765 297 C759 325 727 343 690 337 Q638 331 634 282 Z"],
  "茶碗・左": [659, 500, "M564 493 C565 448 605 404 657 406 C710 405 756 448 752 499 L745 548 C729 626 593 636 570 550 Z"],
};

export function placementPhotos(refresh: () => void) {
  const images = [tools, right].map(src => {
    const img = new Image();
    img.onload = refresh;
    img.src = src;
    return img;
  });
  const outlines = new Map(Object.entries(photos).map(([name, [, , d]]) => [name, new Path2D(d)]));
  return (g: CanvasRenderingContext2D, name: string, x: number, y: number, opacity: number, color: string) => {
    const img = images[name === "茶碗・右" ? 1 : 0]!;
    const shape = outlines.get(name);
    if (!shape || !img.naturalWidth) return false;
    const [u, v] = photos[name]!;
    const scale = g.canvas.width / img.naturalWidth;
    g.save();
    g.translate(x, y);
    g.scale(scale, scale);
    g.translate(-u, -v);
    g.save();
    g.clip(shape, "evenodd");
    g.globalAlpha = opacity;
    g.drawImage(img, 0, 0);
    g.restore();
    g.lineWidth = 3 / scale;
    g.strokeStyle = color;
    g.stroke(shape);
    g.restore();
    return true;
  };
}
