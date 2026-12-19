import { placementPhotos } from "./placementPhotos";
import type { PanelExtensionContext } from "@foxglove/extension";
import guide from "./placement.json";

const topic = "/camera/center/rgb";
const colors = ["#ffcf60", "#7fffd4", "#ff95cc", "#81d5ff", "#c6ff75", "#c6ff75", "#ff9966"];

export function placementPanel(ctx: PanelExtensionContext) {
  const host = document.createElement("section");
  host.style.cssText = "height:100%;display:flex;flex-direction:column;background:#10171f;color:white;font:14px sans-serif";
  host.innerHTML = `
    <header style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:10px">
      <strong>設置モード</strong><span>正面 D435 ｜ 学習位置の中央値</span>
      <select aria-label="茶碗の位置"><option>茶碗・右（初期）</option><option>茶碗・左</option><option>左右両方</option></select>
      <select aria-label="ガイドの表示"><option>写真重ね合わせ</option><option>物体の基準点</option><option>天板上の位置</option></select>
      <label><input type="checkbox" checked>ガイド</label>
      <label>写真の濃さ <input type="range" min="0" max="100" value="60" style="vertical-align:middle;width:100px"> <output>60%</output></label>
      <span role="status" style="color:#ffca73">映像待ち</span>
    </header>
    <canvas style="width:100%;flex:1;min-height:0;object-fit:contain"></canvas>
    <footer style="padding:10px;display:flex;flex-wrap:wrap;gap:12px"></footer>`;
  ctx.panelElement.replaceChildren(host);
  const canvas = host.querySelector("canvas")!;
  canvas.width = guide.width;
  canvas.height = guide.height;
  const g = canvas.getContext("2d")!;
  const [bowl, mode] = host.querySelectorAll("select");
  const visible = host.querySelector("input")!;
  const opacity = host.querySelector<HTMLInputElement>('input[type="range"]')!;
  const photo = placementPhotos(draw);
  opacity.oninput = () => {
    host.querySelector("output")!.value = opacity.value + "%";
    draw();
  };
  const status = host.querySelector<HTMLElement>("[role=status]")!;
  const footer = host.querySelector("footer")!;
  let frame: ImageBitmap | undefined;
  let generation = 0;
  let timer: number | undefined;

  function showTarget(name: string) {
    if (name === "茶碗・右") return bowl.selectedIndex !== 1;
    if (name === "茶碗・左") return bowl.selectedIndex !== 0;
    return true;
  }

  const trayIndex = guide.targets.findIndex(target => target.rim);
  const rim = new Path2D(guide.targets[trayIndex].rim);

  function draw() {
    g.clearRect(0, 0, canvas.width, canvas.height);
    if (frame) g.drawImage(frame, 0, 0);
    if (!frame || !visible.checked) return;
    // Draw the rim behind the utensil photos, markers and labels.
    g.strokeStyle = "#10171f";
    g.lineWidth = 7;
    g.stroke(rim);
    g.strokeStyle = colors[trayIndex];
    g.lineWidth = 3;
    g.stroke(rim);
    guide.targets.forEach((target, i) => {
      if (!showTarget(target.name)) return;
      const [x, y] = mode.selectedIndex === 2 ? target.table : target.center;
      if (mode.selectedIndex === 0 && photo(g, target.name, x, y, opacity.valueAsNumber / 100, colors[i])) return;
      g.beginPath();
      g.arc(x, y, target.rim ? 14 : 23, 0, Math.PI * 2);
      g.moveTo(x-13, y); g.lineTo(x+13, y);
      g.moveTo(x, y-13); g.lineTo(x, y+13);
      g.strokeStyle = "#10171f";
      g.lineWidth = 7;
      g.stroke();
      g.strokeStyle = colors[i];
      g.lineWidth = 3;
      g.stroke();
      g.font = "bold 23px sans-serif";
      g.textAlign = "center";
      const w = g.measureText(target.name).width + 20;
      g.fillStyle = "#10171fe6";
      // Keep the left bowl label below its marker, clear of the tray center.
      const labelX = target.rim ? x - 85 : x;
      const labelY = target.rim ? y + 8 : target.name === "茶碗・左" ? y + 60 : y - 40;
      g.fillRect(labelX-w/2, labelY-25, w, 33);
      g.fillStyle = colors[i];
      g.fillText(target.name, labelX, labelY);
    });
  }

  function update() {
    opacity.parentElement!.hidden = mode.selectedIndex !== 0;
    footer.textContent = "ロボット座標 X / Y（mm）";
    guide.targets.forEach((target, i) => {
      if (!showTarget(target.name)) return;
      const item = document.createElement("span");
      item.style.color = colors[i];
      item.textContent = target.name + "  " + target.xyz.slice(0, 2).map(v => Math.round(v*1000)).join(" / ");
      item.title = target.source + " · 学習 " + target.count + " 件";
      footer.append(item);
    });
    draw();
  }
  host.onchange = update;
  update();

  function clear(message: string) {
    generation++;
    window.clearTimeout(timer);
    frame?.close();
    frame = undefined;
    status.textContent = message;
    draw();
  }
  ctx.watch("currentFrame");
  ctx.watch("didSeek");
  ctx.subscribe([{ topic }]);
  ctx.onRender = async (state, done) => {
    if (state.didSeek) clear("映像待ち");
    const token = generation;
    try {
      const event = state.currentFrame?.filter(e => e.topic === topic).pop();
      if (!event) return;
      const { data, frame_id } = event.message as { data: Uint8Array; frame_id: string };
      if (frame_id !== "d435_color_optical_frame") return clear("D435のカラー座標系を確認してください");
      const next = await createImageBitmap(new Blob([new Uint8Array(data)], { type: "image/jpeg" }));
      if (generation !== token) return next.close();
      if (next.width !== guide.width || next.height !== guide.height) {
        next.close();
        return clear("校正と映像サイズが一致しません");
      }
      frame?.close();
      frame = next;
      status.textContent = "";
      draw();
      window.clearTimeout(timer);
      timer = window.setTimeout(() => clear("映像停止"), 2500);
    } catch {
      if (generation === token) clear("画像を読み込めません");
    } finally {
      done();
    }
  };
  return () => { clear(""); host.remove(); };
}
