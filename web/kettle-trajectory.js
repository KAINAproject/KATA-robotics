const byId = id => document.getElementById(id);
const form = byId("edit-form");
const axes = ["x", "y", "z"].map(axis => byId("offset-" + axis));
const clearance = byId("clearance");
const slider = byId("track-frame");
const save = byId("save-edit");
const chooser = byId("edit-point");
const pointAxes = ["x", "y", "z"].map(axis => byId("point-" + axis));
let report, previewed, scene, busy = false;
let selected = "seat";
let waypoints = [];

function settings() {
  return {seat_offset_mm: axes.map(field => field.valueAsNumber), clearance_mm: clearance.valueAsNumber,
    waypoints: [...waypoints].sort((a, b) => a.progress-b.progress)};
}

function fill(values) {
  axes.forEach((field, i) => { field.value = values.seat_offset_mm[i]; });
  clearance.value = values.clearance_mm;
  waypoints = values.waypoints.map(point => ({...point, offset_mm: [...point.offset_mm]}));
  if (selected && selected !== "seat" && selected !== "hover" && !activeWaypoint()) selected = "seat";
}

function activeWaypoint() {
  return waypoints.find(point => String(point.progress) === selected);
}

function availableProgress() {
  const frame = Number(slider.value);
  if (!report || frame <= 0 || frame >= report.draft.hover) return undefined;
  return Math.min(95, Math.max(5, 5 * Math.round(20 * frame / report.draft.hover)));
}

function pointFrame() {
  if (selected === "seat") return report.draft.seated;
  if (selected === "hover") return report.draft.hover;
  return report.draft.waypoints.find(point => String(point.progress) === selected)?.frame;
}

function pointTools() {
  chooser.replaceChildren(new Option("軌道を確認", ""), new Option("設置点", "seat"),
    new Option("下降開始点", "hover"),
    ...settings().waypoints.map(point => new Option(`経由点 ${point.progress} %`, String(point.progress))));
  chooser.value = selected;
  const point = activeWaypoint();
  byId("waypoint-inputs").hidden = !point;
  byId("delete-point").hidden = !point;
  if (point) pointAxes.forEach((input, i) => { input.value = point.offset_mm[i]; });
  buttons();
}

function buttons() {
  byId("edit-fields").disabled = busy || !report;
  byId("use-offset").disabled = busy;
  byId("use-default").disabled = busy || !report;
  byId("reload-editor").disabled = busy;
  chooser.disabled = busy || !report;
  byId("delete-point").disabled = busy;
  const progress = availableProgress();
  byId("insert-point").disabled = busy || progress === undefined || waypoints.some(point => point.progress === progress);
  pointAxes.forEach(input => { input.disabled = busy || !report; });
  if (scene) scene.gizmo.enabled = !busy;
  save.disabled = busy || !report || JSON.stringify(settings()) !== previewed
    || previewed === JSON.stringify(report?.saved);
}

async function call(endpoint, body) {
  const response = await fetch("/api/kettle-trajectory" + endpoint, body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  } : {cache: "no-store"});
  const json = await response.json();
  if (!response.ok) throw new Error(json.error || "設置軌道を読み込めませんでした。");
  return json;
}

function signed(value) {
  return (value > 0 ? "+" : "") + value.toFixed(1);
}

function show(next) {
  report = next;
  const {reference, incident, limits} = report;
  byId("reference").textContent = `${reference.session} エピソード${reference.episode} · フレーム ${reference.first_frame}〜${reference.last_frame}`;
  byId("incident").hidden = !incident;
  byId("preview-source").textContent = incident ? "停止した実行の設置開始姿勢から計算" : "教示の設置開始姿勢から計算";
  byId("estimate").hidden = !incident;
  if (incident) {
    byId("incident-error").textContent = `本体中心 ${incident.error_mm.toFixed(1)} mm · 傾き ${incident.tilt_deg.toFixed(1)}°`;
    byId("incident-delta").textContent = `関節実測から推定した移動量  X ${signed(incident.delta_mm[0])} / Y ${signed(incident.delta_mm[1])} / Z ${signed(incident.delta_mm[2])} mm`;
    byId("use-offset").hidden = !incident.suggested_offset_mm;
    byId("estimate").textContent = `停止時と同じ追従ずれを仮定した設置誤差 ${incident.estimated_error_after_edit_mm.toFixed(1)} mm。解放判定の許容誤差 ${report.tolerance_mm} mm。`;
  }
  axes.forEach(input => { input.min = -limits.offset_mm; input.max = limits.offset_mm; });
  [clearance.min, clearance.max] = limits.clearance_mm;
  byId("offset-limit").textContent = `ロボット座標で移動量 ${limits.offset_mm} mm以内。Zの正方向は上。`;
  slider.max = report.draft.times_s.length - 1;
  slider.value = pointFrame() ?? slider.value;
  slider.disabled = false;
  scene?.update(report);
  pointTools();
  redraw();
}

async function update(operation) {
  if (busy) return;
  const status = byId("editor-status");
  const fault = byId("editor-error");
  fault.hidden = true;
  busy = true;
  buttons();
  status.textContent = operation === "save" ? "設置軌道を保存しています。" : "設置軌道を計算しています。";
  try {
    const draft = settings();
    const next = operation ? await call("/" + operation, {revision: report.revision, settings: draft}) : await call("");
    if (operation !== "preview") fill(next.saved);
    show(next);
    previewed = JSON.stringify(settings());
    status.textContent = operation === "save" ? "保存しました。次回の実機再生から反映します。"
      : operation === "preview" ? "修正案を表示しています。" : "保存済みの設定を読み込みました。";
  } catch (error) {
    fault.textContent = error.message;
    fault.hidden = false;
    status.textContent = "入力値と接続状態を確認してください。";
  } finally {
    busy = false;
    buttons();
  }
}

function changed() {
  byId("editor-error").hidden = true;
  byId("editor-status").textContent = "プレビューを更新すると、編集した軌道を確認できます。";
  buttons();
}

function selectPoint(frame, key) {
  if (busy || !report) return;
  selected = key;
  slider.value = frame ?? pointFrame() ?? slider.value;
  pointTools();
  redraw();
}

function movePoint(key, delta) {
  if (busy || !report) return;
  const mm = n => Math.round(n * 10) / 10;
  if (key === "seat") axes.forEach((input, index) => { input.value = mm(input.valueAsNumber + delta[index]); });
  else if (key === "hover") clearance.value = mm(clearance.valueAsNumber + delta[2]);
  else {
    const point = activeWaypoint();
    if (!point) return;
    point.offset_mm = point.offset_mm.map((value, index) => mm(value + delta[index]));
    pointTools();
  }
  changed();
  update("preview");
}

function drawChart(canvas, values, xlabel, ylabel) {
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const context = canvas.getContext("2d");
  context.scale(scale, scale);
  const curves = [report.current, report.draft].map(values);
  const domains = [0, 1].map(axis => {
    const points = curves.flat().map(point => point[axis]);
    const low = Math.min(...points), high = Math.max(...points);
    const timeAxis = xlabel === "秒" && axis === 0;
    const padding = Math.max((high - low) * .09, timeAxis ? .15 : 4);
    return [timeAxis ? 0 : low - padding, high + padding];
  });
  const [left, top, right, bottom] = [49, 17, width - 16, height - 34];
  const [xRange, yRange] = domains.map(([low, high]) => high - low);
  if (xlabel === "X mm") {
    const unit = Math.max(xRange / (right - left), yRange / (bottom - top));
    domains.forEach(([low, high], i) => {
      const span = unit * (i === 0 ? right - left : bottom - top);
      domains[i] = [(low + high - span) / 2, (low + high + span) / 2];
    });
  }
  function project([x, y]) {
    const [[x0, x1], [y0, y1]] = domains;
    return [left + (right - left) * (x - x0) / (x1 - x0),
      bottom - (bottom - top) * (y - y0) / (y1 - y0)];
  }
  context.font = "11px system-ui, sans-serif";
  context.strokeStyle = "#d5e3d9";
  context.fillStyle = "#476256";
  for (let i = 0; i <= 4; i++) {
    const x = left + (right - left) * i / 4;
    const y = bottom - (bottom - top) * i / 4;
    const tick = ([low, high], decimals) => (low + (high - low) * i / 4).toFixed(decimals);
    context.beginPath();
    context.moveTo(x, top); context.lineTo(x, bottom);
    context.moveTo(left, y); context.lineTo(right, y);
    context.stroke();
    context.textAlign = i === 4 ? "right" : "center";
    context.fillText(tick(domains[0], xlabel === "秒" ? 1 : 0), x, bottom + 15);
    context.textAlign = "right";
    context.fillText(tick(domains[1], 0), left - 6, y + 4);
  }
  context.textAlign = "right";
  context.fillText(xlabel, right, height - 4);
  context.textAlign = "left";
  context.fillText(ylabel, 7, 12);
  curves.forEach((line, i) => {
    context.strokeStyle = i ? "#185b49" : "#596b79";
    context.lineWidth = i ? 2.5 : 2;
    context.setLineDash(i ? [] : [4, 4]);
    context.beginPath();
    line.forEach((point, j) => {
      const [x, y] = project(point);
      if (j === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
  });
  const mark = (index, color, radius) => {
    const [x, y] = project(curves[1][index]);
    context.fillStyle = color;
    context.beginPath(); context.arc(x, y, radius, 0, Math.PI * 2); context.fill();
  };
  mark(Number(slider.value), "#185b49", 5);
  mark(report.draft.seated, "#a96412", 4);
}

function redraw() {
  if (!report) return;
  drawChart(byId("plan-chart"), trace => trace.points_mm.map(([x, y]) => [x, y]), "X mm", "Y mm");
  drawChart(byId("height-chart"), trace => trace.points_mm.map((xyz, i) => [trace.times_s[i], xyz[2]]), "秒", "Z mm");
  const frame = Number(slider.value);
  scene?.showFrame(frame, selected);
  const [x, y, z] = report.draft.points_mm[frame].map(value => value.toFixed(1));
  const label = frame === report.draft.seated ? " · 設置点" : "";
  byId("track-point").textContent = `${report.draft.times_s[frame].toFixed(2)} 秒 · X ${x} / Y ${y} / Z ${z} mm${label}`;
}

form.addEventListener("submit", event => { event.preventDefault(); update("preview"); });
form.addEventListener("input", changed);
save.addEventListener("click", () => update("save"));
byId("reload-editor").addEventListener("click", () => update());
byId("use-default").addEventListener("click", () => { fill(report.defaults); pointTools(); changed(); });
byId("use-offset").addEventListener("click", () => {
  fill({...settings(), seat_offset_mm: report.incident.suggested_offset_mm});
  changed();
});
chooser.addEventListener("change", () => selectPoint(undefined, chooser.value));
slider.addEventListener("input", () => selectPoint(Number(slider.value), ""));
byId("insert-point").addEventListener("click", () => {
  const progress = availableProgress();
  waypoints.push({progress, offset_mm: [0, 0, 0]});
  selected = String(progress);
  pointTools();
  update("preview");
});
byId("delete-point").addEventListener("click", () => {
  waypoints = waypoints.filter(point => String(point.progress) !== selected);
  selected = "";
  pointTools();
  update("preview");
});
pointAxes.forEach(input => input.addEventListener("input", () => {
  activeWaypoint().offset_mm = pointAxes.map(field => field.valueAsNumber);
  changed();
}));
byId("reset-view").addEventListener("click", () => scene?.home());
new ResizeObserver(redraw).observe(document.querySelector(".trajectory-plots"));
const robotStatus = byId("robot-status");
function setRobotStatus(error) {
  robotStatus.textContent = error || "";
  robotStatus.hidden = !error;
  byId("reset-view").hidden = !!error;
}
import("/kettle-trajectory-scene.js").then(({KettleTrajectoryScene}) => {
  scene = new KettleTrajectoryScene(byId("robot-viewport"), selectPoint, movePoint, setRobotStatus);
  if (report) scene.update(report);
  redraw();
}).catch(() => setRobotStatus("3D表示を利用できません。平面図と入力欄で編集できます。"));
update();
