export const css = `
:host { display:block; height:100%; min-height:0; color-scheme:dark; }
* { box-sizing:border-box; }
.app { --canvas:#131a20;--panel:#1a222a;--raised:#242f39;--line:#35414b;--fg:#eef3f6;--muted:#a8b6c1;--accent:#7fe0cc;
  background:var(--canvas);color:var(--fg);font:13px/1.5 Inter,"Noto Sans JP",system-ui,sans-serif; height:100%; min-height:0;
  display:flex;flex-direction:column; }
.app.light { --canvas:#eef2f3;--panel:#fff;--raised:#edf2f3;--line:#c7d2d6;--fg:#1d2b32;--muted:#485b63;--accent:#147665;color-scheme:light; }
header,.bar,.leg,.actions,.step,.row,.state { display:flex;align-items:center; }
header { padding:10px 16px;border-bottom:1px solid var(--line);gap:13px;min-height:46px; }
.brand { font-size:16px;font-weight:800;letter-spacing:.08em; }
header h1 { font-size:16px;border-left:1px solid var(--line);padding-left:13px; }
h1,h2,p,ol { margin:0; }
h2 { font-size:14px;font-weight:680; }
.now { min-width:0; margin-left:6px; padding:2px 12px; border-left:3px solid var(--line); }
.now small,.now strong { display:block; }
.now small { color:var(--muted); font-size:11px; font-weight:600; }
.now strong { font-size:clamp(19px,2.6cqw,29px); line-height:1.3; letter-spacing:.01em; overflow-wrap:anywhere; }
.now.active { border-color:var(--accent); } .now.active small {color:var(--accent);}
.mode { margin-left:auto;display:flex;align-items:center;gap:7px;color:var(--muted); }
.dot { width:8px;height:8px;border-radius:50%;background:#89949d; }
.online .dot { background:#67d6b6; }
.live .dot { background:#ff9b47; }
.workspace { flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,1.28fr) minmax(245px,1fr); }
.viewport { min-height:0;min-width:0;display:flex;flex-direction:column;background:#111a20;color:#e2eaf0; }
.bar { padding:12px 15px;justify-content:space-between;gap:7px; }
.frame { color:#a4b5c3;font:11px/1.4 ui-monospace,monospace; }
.canvas { flex:1;position:relative;min-height:0; }
.canvas canvas { display:block;width:100%;height:100%;touch-action:none; }
.leg { flex-wrap:wrap;gap:7px 14px;padding:8px 14px;font-size:11px;border-top:1px solid #2d3a43;color:#c5d0d8; }
.leg span { display:inline-flex;align-items:center;gap:5px; }
.leg i { width:17px;height:2px;background:#ffa557; }.leg .left { background:#57d5e0; }.leg .dp {background:#ffdc52;}
.small { padding:4px 8px;font-size:11px;min-height:26px; }
.rail { display:grid;grid-template-rows:minmax(0,1fr) minmax(0,1fr);min-height:0;border-left:1px solid var(--line); }
.history,.control,.record { background:var(--panel);min-width:0;min-height:0; }
.history { display:flex;flex-direction:column; }
.history label { color:var(--muted);font-size:11px;white-space:nowrap; }
input { accent-color:#62cbbb;vertical-align:middle; }
ol { padding:0;list-style:none;overflow:auto;overscroll-behavior:contain;flex:1; }
.step { align-items:flex-start;gap:8px;border-top:1px solid var(--line);padding:6px 14px; }
.step.sub { padding-left:28px; }
.step time { flex:none;min-width:39px;color:var(--muted);font:10px/1.8 ui-monospace,monospace;text-align:right; }
.step div { min-width:0;flex:1; }
.step b,.step small { display:block;overflow-wrap:anywhere; }
.step b { font-weight:610;font-size:12px; }
.step small,.note,.empty,.caption { color:var(--muted);font-size:11px; }
.step em { color:var(--muted);font-size:10px;font-style:normal;white-space:nowrap; }
.step.running:not(.sub) {background:var(--raised);border-inline-start:3px solid var(--accent);}
.step.running em {color:var(--accent);} .step.error em,.error { color:#ed906f; }
.empty { padding:14px; }.control { padding:12px 15px;border-top:1px solid var(--line);overflow:auto; }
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
.control .actions { display:grid;grid-template-columns:repeat(auto-fit,minmax(88px,1fr)); }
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
@container (max-width:550px) {
  header:has(.now) {flex-wrap:wrap;gap:4px 10px;} .now {order:1;flex-basis:100%;margin:2px 0 0;}
  .workspace { display:flex;flex-direction:column;overflow:auto; }.viewport {flex:0 0 46%;min-height:178px;}
  .rail {flex:1;min-height:285px;border-left:0;grid-template-rows:minmax(100px,1fr) auto;} .control{padding:8px 12px;}
}
`;
