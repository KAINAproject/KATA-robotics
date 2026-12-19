export const css = `
:host { display:block; height:100%; min-height:0; color-scheme:dark; }
* { box-sizing:border-box; }
.app { --canvas:#131a20;--panel:#1a222a;--raised:#242f39;--line:#35414b;--fg:#eef3f6;--muted:#a8b6c1;--accent:#7fe0cc;
  background:var(--canvas);color:var(--fg);font:13px/1.5 Inter,"Noto Sans JP",system-ui,sans-serif; height:100%; min-height:0;
  display:flex;flex-direction:column; }
.app.light { --canvas:#eef2f3;--panel:#fff;--raised:#edf2f3;--line:#c7d2d6;--fg:#1d2b32;--muted:#485b63;--accent:#147665;color-scheme:light; }
header,.bar,.leg,.actions,.step,.row,.state { display:flex;align-items:center; }
header { position:relative;z-index:5;padding:0 12px;border-bottom:1px solid var(--line);gap:10px;flex:0 0 46px;white-space:nowrap; }
header .mode { min-width:0;flex-shrink:2;overflow:hidden; }
header .mode span {overflow:hidden;text-overflow:ellipsis}
.device-menu { min-width:0;max-width:48%; }
.device-menu summary {cursor:pointer;line-height:30px;padding:0 9px;border-radius:5px;background:var(--raised);color:var(--muted);overflow:hidden;text-overflow:ellipsis;}
.device-menu.ok summary {color:var(--accent)}
.device-menu.fault summary {background:#8e2832;color:#fff;font-weight:700}
.device-pop {position:absolute;right:8px;top:100%;width:min(420px,96%);max-height:60cqh;overflow:auto;white-space:normal;background:var(--panel);border:1px solid var(--line);box-shadow:0 6px 20px #0005;border-radius:7px;}
.device-bar {display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:10px;}
.device-bar span {color:var(--muted)}
.device-alert {white-space:pre-line;padding:10px 14px;line-height:1.8;border-top:1px solid var(--line)}
.device-menu.fault .device-alert {background:#571e23;color:#fff1ed}
.brand { font-size:16px;font-weight:800;letter-spacing:.08em; }
header h1 { font-size:16px;border-left:1px solid var(--line);padding-left:13px; }
h1,h2,p,ol { margin:0; }
h2 { font-size:14px;font-weight:680; }
.mode { margin-left:auto;display:flex;align-items:center;gap:7px;color:var(--muted); }
.dot { width:8px;height:8px;border-radius:50%;background:#89949d; }
.online .dot { background:#67d6b6; }
.live .dot { background:#ff9b47; }
.workspace { flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,1.28fr) minmax(245px,1fr); }
.viewport { min-height:0;min-width:0;display:flex;flex-direction:column;background:#111a20;color:#e2eaf0; }
.bar { padding:12px 15px;justify-content:space-between;gap:7px; }
.scene-bar,.layers { flex-wrap:wrap; }
.layers,.layers label { display:flex;align-items:center;gap:6px; }
.layers { gap:6px 14px;font-size:12px; }
.layers label { min-height:26px; }
.layers input { margin:0; }
.frame { color:#a4b5c3;font:11px/1.4 ui-monospace,monospace; }
.canvas { flex:1;position:relative;min-height:0; }
.canvas canvas { display:block;width:100%;height:100%;touch-action:none; }
.leg { flex-wrap:wrap;gap:7px 14px;padding:8px 14px;font-size:11px;border-top:1px solid #2d3a43;color:#c5d0d8; }
.object-coords { padding:6px 14px;border-top:1px solid #2d3a43;font-size:11px;color:#c5d0d8; }
.object-coords summary {cursor:pointer;}
.object-coords div {white-space:pre-line;max-height:8em;overflow:auto;font-variant-numeric:tabular-nums;}
.leg span { display:inline-flex;align-items:center;gap:5px; }
.leg .sent-ee {color:#fff;} .leg .measured-ee {color:#32e6d1;} .leg .ik-target {color:#ffdc52;} .leg .ik-ee {color:#ff72e6;}
.leg i { width:17px;height:2px;background:#ffa557; }.leg .left { background:#57d5e0; }.leg .dp {background:#ffdc52;}
.small { padding:4px 8px;font-size:11px;min-height:26px; }
.rail { display:grid;container:operator-rail / inline-size;grid-template-rows:minmax(8em,1fr) minmax(6em,1fr);
  min-height:0;overflow:auto;border-left:1px solid var(--line);
  font-size:calc(clamp(16px,1.45cqw,19px) * var(--rail-font-scale,1)); }
.rail h2 { font-size:1.15em;line-height:1.3; }
.history,.control,.record { background:var(--panel);min-width:0;min-height:0; }
.history { display:flex;flex-direction:column; }
.history .bar { flex-wrap:wrap; }
.history h2 small { display:inline-block;font-size:.72em;font-weight:500;color:var(--muted);white-space:nowrap; }
.history label { color:var(--muted);font-size:.85em;white-space:nowrap; }
input { accent-color:#62cbbb;vertical-align:middle; }
ol { padding:0;list-style:none;overflow:auto;overscroll-behavior:contain;flex:1; }
.step { align-items:flex-start;gap:8px;border-top:1px solid var(--line);padding:6px 14px; }
.step.sub { padding-left:28px; }
.step time { flex:none;min-width:5.5ch;color:var(--muted);font:.8em/1.65 ui-monospace,monospace;text-align:right; }
.step div { min-width:0;flex:1; }
.step b,.step small { display:block;overflow-wrap:anywhere; }
.step b { font-weight:610;line-height:1.45; }
.step b span { display:inline-block;max-width:100%; }
.note,.empty,.caption { color:var(--muted);font-size:11px; }
.step small,.history .empty,.control .note { color:var(--muted);font-size:.85em; }
.step small,.control .note { white-space:pre-line; }
.step em { color:var(--muted);font-size:.85em;font-style:normal;white-space:nowrap; }
.step:first-child {background:var(--raised);box-shadow:inset 3px 0 var(--accent);padding-block:10px;}
.step:first-child b {font-size:1.4em;font-weight:750;line-height:1.35;}
.step.running em {color:var(--accent);} .step.error em,.error { color:#ed906f; }
.empty { padding:14px; }.control { padding:12px 15px;border-top:1px solid var(--line);overflow:auto; }
.exhibit { min-height:0;min-width:0;display:flex;flex-direction:column;background:var(--panel);border-top:1px solid var(--line); }
.exhibit > .bar { padding:6px 10px;gap:8px;flex-wrap:wrap; }
.exhibit > .alert:empty { display:none; }
.exhibit > .alert { max-height:4em;overflow:auto;padding:0 10px; }
.exhibit > .bar button { font-size:.85em; }
.exhibit .pill { margin-right:auto;font-size:.85em; }
.exhibit button.stop { font-size:.85em;padding:5px 10px; }
.exhibit .control { flex:1; }
.feed { flex:1;min-height:0;position:relative;background:#091015; }
.feed canvas { position:absolute;width:100%;height:100%;object-fit:contain; }
.feed span { position:absolute;left:8px;bottom:8px;border-radius:4px;padding:3px 8px;background:#061619d9;color:#fff;font-size:.8em; }
@container operator-panel (max-width:550px) { .exhibit { height:max(300px,65cqw); } }
.state { justify-content:space-between;gap:8px; }
.pill { font-size:11px;border:1px solid var(--line);border-radius:20px;padding:2px 9px;white-space:nowrap; }
p.note { margin:6px 0;overflow-wrap:anywhere; }
.task { display:flex;gap:8px;align-items:center;margin:10px 0;color:var(--muted);font-size:12px; }
select,button { border:1px solid var(--line);border-radius:5px;background:var(--raised);color:var(--fg);font:inherit; }
select { padding:5px;min-width:0;max-width:100%; }
button { cursor:pointer;padding:8px 12px;font-weight:650; }
button:hover:enabled { filter:brightness(1.13); }
button:focus-visible,select:focus-visible { outline:2px solid var(--accent);outline-offset:2px; }
button:disabled { opacity:.42;cursor:default; }
.primary {background:#88dfc9;border-color:#88dfc9;color:#10241f;}
.stop {color:#f6ad98;border-color:#825748;} .light .stop {color:#93402c;}
.actions { flex-wrap:wrap;gap:8px; }
.task-settings { display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,9em),1fr));gap:.5em;margin-block:.65em; }
.task-settings label { min-width:0;color:var(--muted);font-size:.85em; }
.task-settings select { display:block;width:100%;margin-top:.2em; }
.grasp-settings,.other-settings { margin-block:.65em; }
.other-settings label { display:inline-block;margin-block:.35em; }
.other-settings label:first-of-type { display:block; }
.other-settings button { display:block;margin-block:.35em; }
.grasp-settings summary,.other-settings summary { cursor:pointer;font-weight:650; }
.grasp-settings label { display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.3em .6em;margin-block:.4em;font-size:.85em; }
.control .state { flex-wrap:wrap;justify-content:flex-start; }
.control .pill { font-size:.85em; }
.font-size { display:inline-flex;align-items:center;flex-wrap:wrap;max-width:100%;gap:0 .4em;margin-inline-start:auto;
  font-size:max(13px,.85em);white-space:nowrap;color:var(--muted); }
.font-size select { padding:2px 5px; }
.control .actions { display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,7.5em),1fr)); }
.control .actions button { min-height:2.6em;padding-inline:.55em; }
.action-picker { margin-block: .65em; }
.action-picker summary { cursor: pointer; font-weight: 650; }
.action-picker fieldset { border: 0; padding: 0; margin: 0; min-width: 0; }
.action-count { color: var(--muted); margin-inline-start: .5em; font-variant-numeric: tabular-nums; }
.selection-tools { display: flex; gap: .5em; margin-block: .5em; }
.selection-tools button { font-size: .85em; padding: .25em .7em; }
.action-list { max-height: 10em; overflow: auto; }
.action-list label { display: flex; align-items: center; gap: .5em; min-height: 2em; cursor: pointer; }
.action-list input { flex: none; width: 1.1em; height: 1.1em; accent-color: var(--accent); }
.selection-hint { color: var(--muted); font-size: .85em; }
.actions button { min-height:38px; }
.record { flex:1;overflow:auto;padding:clamp(14px,4vw,34px); }
.recbody { max-width:760px;margin:0 auto; }
.rectop { display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:14px; }
.clock { font:500 clamp(25px,5vw,42px)/1 ui-monospace,monospace; font-variant-numeric:tabular-nums; }
table { width:100%;border-collapse:collapse;margin:16px 0 12px; }
th,td { padding:8px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums; }
th { color:var(--muted);font-size:11px;font-weight:500; }
td:first-child,th:first-child { text-align:left; }
output { display:block;overflow-wrap:anywhere; }
.file { margin:10px 0;font:12px/1.6 ui-monospace,monospace; }
.alert { margin-top:6px;color:#ee997e;overflow-wrap:anywhere; }
[hidden] { display:none !important; }
@container operator-rail (max-width:18em) {
  .step { display:grid;grid-template-columns:minmax(0,1fr) auto;row-gap:0; }
  .step time { grid-area:1 / 1;text-align:left; }
  .step em { grid-area:1 / 2; }
  .step div { grid-row:2;grid-column:1 / -1; }
}
@container operator-panel (max-width:550px) {
  .workspace { display:flex;flex-direction:column;overflow:auto; }.viewport {flex:0 0 46%;min-height:178px;}
  .rail {flex:1 0 auto;min-height:0;border-left:0;grid-template-rows:auto auto;}
  .history ol {flex:none;max-height:14em;} .control{padding:8px 12px;}
}
`;
