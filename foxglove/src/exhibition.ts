import { confirmed, ObservedObject, CloudData, PerceptionData, recognizedPosition } from "./types";
import * as guide from "./placement.json";

const { width, height } = guide;

export const rgbTopic = "/camera/center/rgb";
type ImageMessage = {
  frame_id: string;
  timestamp: { sec: number; nsec: number };
  data: Uint8Array;
};

// Same fixed D435 mount and undistorted color intrinsics as scripts/placement.py.
const angle = 61 * Math.PI / 180;
const c = Math.cos(angle), s = Math.sin(angle);
export function project(x: number, y: number, z: number) {
  x -= .09;
  y -= .05;
  z -= .15;
  const depth = c*x - s*z;
  if (!(depth > 0)) return;
  return [662.220825 - 916.137573*y/depth, 368.087341 - 914.599609*(s*x+c*z)/depth];
}

const stride = 8, cols = width / stride, rows = height / stride;
type Rect = {left: number; top: number; right: number; bottom: number};

export function boxColor(obj: ObservedObject) {
  if (!recognizedPosition(obj)) return "#ff4848";
  return confirmed(obj) ? "#44ef83" : "#ffd54a";
}

function projectedBounds(obj: ObservedObject): Rect | undefined {
  if (!obj.bounds_m) return;
  const [lo, hi] = obj.bounds_m;
  const rect = {left:width, top:height, right:0, bottom:0};
  for (const x of [lo[0],hi[0]]) for (const y of [lo[1],hi[1]]) for (const z of [lo[2],hi[2]]) {
    const uv = project(x,y,z);
    if (!uv) return;
    rect.left = Math.min(rect.left,uv[0]);
    rect.right = Math.max(rect.right,uv[0]);
    rect.top = Math.min(rect.top,uv[1]);
    rect.bottom = Math.max(rect.bottom,uv[1]);
  }
  if (rect.right <= rect.left || rect.bottom <= rect.top) return;
  return rect;
}

// Keep the largest connected surface. Reflections can produce detached points
// far enough from the kettle to pull a min/max rectangle across the table.
export function kettleSurface(pixels: Uint8Array): Rect | undefined {
  let largest = 19, best;
  for (let i=0; i<pixels.length; i++) {
    if (!pixels[i]) continue;
    const queue = [i];
    pixels[i] = 0;
    let left = width, top = height, right = 0, bottom = 0;
    for (let k=0; k<queue.length; k++) {
      const x = queue[k] % cols, y = Math.floor(queue[k]/cols);
      left = Math.min(left,x*stride);
      right = Math.max(right,x*stride);
      top = Math.min(top,y*stride);
      bottom = Math.max(bottom,y*stride);
      for (let v=Math.max(0,y-1); v<=Math.min(rows-1,y+1); v++)
        for (let u=Math.max(0,x-1); u<=Math.min(cols-1,x+1); u++) {
          const j = v*cols+u;
          if (pixels[j]) { pixels[j] = 0; queue.push(j); }
        }
    }
    if (queue.length > largest) {
      largest = queue.length;
      best = {left:left-5, top:top-5, right:right+5, bottom:bottom+5};
    }
  }
  return best;
}

function kettleBounds(obj: ObservedObject, depth: CloudData) {
  if (!obj.bounds_m || !depth.cloud || depth.bowl) return;
  const bytes = Uint8Array.from(atob(depth.cloud.xyz_mm_le), c => c.charCodeAt(0));
  if (bytes.length !== depth.cloud.count * 6) return;
  const xyz = new DataView(bytes.buffer), pixels = new Uint8Array(cols*rows);
  const [lo, hi] = obj.bounds_m;
  for (let i=0; i<bytes.length; i+=6) {
    const x = xyz.getInt16(i,true)/1000, y = xyz.getInt16(i+2,true)/1000, z = xyz.getInt16(i+4,true)/1000;
    if (x < lo[0]-.009 || x > hi[0]+.009 || y < lo[1]-.009 || y > hi[1]+.009 ||
        z < lo[2]-.003 || z > hi[2]+.014) continue;
    const uv = project(x,y,z);
    if (!uv) continue;
    const u = Math.round(uv[0]/stride), v = Math.round(uv[1]/stride);
    if (u >= 0 && u < cols && v >= 0 && v < rows) pixels[v*cols+u] = 1;
  }
  return kettleSurface(pixels);
}

// The bridge removes floating objects, except when the robot is holding them.
// Do not leave a red last-position box suspended above the table in that case.
function aboveTable(obj: ObservedObject, table?: number[][]) {
  if (!table || !obj.bounds_m) return false;
  let gap = 0;
  for (let i=0; i<3; i++) {
    const normal = table[i]?.[2];
    gap += normal * (obj.bounds_m[normal >= 0 ? 0 : 1][i] - table[i]?.[3]);
  }
  return gap > .08;
}

export function boxTracker() {
  let lastKettle: {rect:Rect; position:number[]} | undefined;
  return (packet: PerceptionData, depth?: CloudData, table?: number[][]) => {
    const boxes = [];
    if (packet.frame && packet.frame !== "R_shoulder_pitch_v4.0") return [];
    if (!packet.objects.some(o => o.id === "kettle")) lastKettle = undefined;
    for (const obj of packet.objects) {
      const seen = recognizedPosition(obj);
      if (!seen && aboveTable(obj,table)) continue;
      let rect = projectedBounds(obj);
      if (!rect) continue;
      if (obj.id === "kettle") {
        if (lastKettle && obj.position_m.some((n,i) => Math.abs(n-lastKettle!.position[i]) > .025))
          lastKettle = undefined;
        const surface = seen && depth && Math.abs(Number(depth.timestamp_ns)-Number(packet.timestamp_ns)) <= 600e6
          ? kettleBounds(obj,depth) : undefined;
        if (surface) lastKettle = {rect:surface, position:obj.position_m};
        if (lastKettle) rect = lastKettle.rect;
        else {
          // No full depth during DP3 or on initial connection. Approximate the
          // rounded body from its center rather than projecting empty box corners.
          const center = project(...obj.position_m);
          if (!center) continue;
          const rx = (rect.right-rect.left)*.38, ry = (rect.bottom-rect.top)*.38;
          rect = {left:center[0]-rx, right:center[0]+rx, top:center[1]-ry, bottom:center[1]+ry};
        }
      }
      const left = Math.max(0,rect.left), top = Math.max(0,rect.top);
      const w = Math.min(width,rect.right)-left, h = Math.min(height,rect.bottom)-top;
      if (w > 0 && h > 0) boxes.push({left,top,w,h,label:obj.label,color:boxColor(obj),seen, floating:aboveTable(obj,table)});
    }
    return boxes;
  };
}

export function exhibition(root: ShadowRoot) {
  const control = root.querySelector<HTMLElement>(".control")!;
  const area = document.createElement("section");
  area.className = "exhibit";
  area.innerHTML = `<div class="bar"><button class="small">推論操作</button></div>
    <div class="feed"><canvas width="${width}" height="${height}"></canvas><span></span></div>`;
  control.replaceWith(area);
  const bar = area.querySelector(".bar")!;
  const toggle = area.querySelector("button")!;
  const feed = area.querySelector<HTMLElement>(".feed")!;
  const caption = feed.querySelector("span")!;
  const g = feed.querySelector("canvas")!.getContext("2d")!;
  bar.prepend(control.querySelector('[data-id="state"]')!);
  bar.append(control.querySelector('[data-act="stop"]')!);
  area.append(control, control.querySelector('[data-id="alert"]')!);
  control.hidden = true;
  toggle.onclick = () => {
    feed.hidden = !feed.hidden;
    control.hidden = !feed.hidden;
    toggle.textContent = feed.hidden ? "D435 映像" : "推論操作";
  };

  let track = boxTracker();
  let visible: ReturnType<typeof track> = [], table: number[][] | undefined;
  let frame: ImageBitmap | undefined, packet: PerceptionData | undefined;
  let depth: CloudData | undefined;
  let imageMs = 0, generation = 0, timer = 0;
  let pending: ImageMessage | undefined, decoding = false;
  function clear(message = "映像待ち") {
    generation++;
    pending = packet = depth = table = undefined;
    visible = [];
    track = boxTracker();
    window.clearTimeout(timer);
    frame?.close();
    frame = undefined;
    g.clearRect(0, 0, width, height);
    caption.textContent = "D435 正面 · " + message;
  }
  function draw() {
    if (!frame) return;
    g.drawImage(frame, 0, 0, width, height);
    const fresh = Math.abs(imageMs - Number(packet?.timestamp_ns)/1e6) <= 600;
    caption.textContent = "D435 正面 · " + (fresh ? visible.filter(b => b.seen).length + "件検出" : "認識待ち");
    g.font = "bold 30px sans-serif";
    for (const {left,top,w,h,label,color,floating} of visible) {
      if (!fresh && floating) continue;
      g.lineWidth = 8;
      g.strokeStyle = "#07151bbb";
      g.strokeRect(left,top,w,h);
      g.lineWidth = 4;
      g.strokeStyle = g.fillStyle = fresh ? color : "#ff4848";
      g.strokeRect(left,top,w,h);
      const size = g.measureText(label).width + 20;
      const x = Math.min(left,width-size), y = Math.max(0,top-42);
      g.fillRect(x,y,size,42);
      g.fillStyle = "#07151b";
      g.fillText(label,x+10,y+32);
    }
  }
  function update() {
    if (packet) visible = track(packet,depth,table);
    draw();
  }
  // Decode only the newest queued JPEG without blocking operator status or commands.
  async function decode() {
    decoding = true;
    while (pending) {
      const msg = pending, token = generation;
      pending = undefined;
      try {
        if (msg.frame_id !== "d435_color_optical_frame") { clear("座標系が一致しません"); continue; }
        const ms = Number(msg.timestamp.sec)*1000 + msg.timestamp.nsec/1e6;
        const next = await createImageBitmap(new Blob([new Uint8Array(msg.data)], {type:"image/jpeg"}));
        if (token !== generation) { next.close(); continue; }
        if (next.width*height !== next.height*width) {
          next.close();
          clear("映像の縦横比が校正と異なります");
          continue;
        }
        frame?.close();
        frame = next;
        imageMs = ms;
        draw();
        window.clearTimeout(timer);
        timer = window.setTimeout(() => clear("映像停止"), 2500);
      } catch {
        if (token === generation) clear("画像を読み込めません");
      }
    }
    decoding = false;
  }
  clear();
  return {
    clear,
    observe(data: PerceptionData) { packet = data; update(); },
    cloud(data: CloudData) { depth = data; table = data.table ?? table; update(); },
    image(message: unknown) {
      pending = message as ImageMessage;
      if (!decoding) void decode();
    },
  };
}
