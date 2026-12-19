const assert = require("node:assert/strict");
const test = require("node:test");
require("./register-ts.js");
const { deviceAlert, deviceSummary, DeviceVoice } = require("../src/deviceAlerts.ts");
test("one announcement on onset, mute, delayed unlock and power reset", () => {
  const v = new DeviceVoice();
  const faults = [{joint:"right_thumb_mpa",label:"右親指MPA",flags:64,reasons:["過負荷"]}];
  const {keys,text} = deviceAlert({fresh:true,faults});
  assert.match(text,/右親指MPA.*過負荷/);
  assert.equal(v.next(keys,false),undefined);
  assert.equal(v.next(keys,true),"right_thumb_mpa/過負荷");
  assert.equal(v.next(keys,true),undefined);
  assert.equal(v.next([...keys,"new"],true),"new");
  assert.equal(v.next(keys,true),undefined);
  assert.equal(v.next(deviceAlert({fresh:false,faults}).keys,true),undefined);
  assert.equal(v.next(keys,true),keys[0]);
  assert.match(deviceSummary({fresh:true,faults}),/右親指MPA/);
  assert.equal(deviceSummary({fresh:true,faults:[]}),"機器異常なし");
});
test("all 38 joints and all fault codes have recorded speech", () => {
  const audio = require("../src/deviceVoice.json");
  assert.equal(Object.keys(audio).filter(k => /^(right|left)_/.test(k)).length,38);
  for (const k of ["通信異常","関節実測の更新停止","診断値の更新停止","入力電圧異常","過熱","電気系異常","過負荷","その他の機器異常"])
    assert.ok(audio[k][1] > 0);
});
test("board announcements preserve diagnostic details and recognize voltage faults", () => {
  const { deviceSpeech } = require("../src/deviceAlerts.ts");
  const clips = require("../src/deviceVoice.json");
  for (const reason of ["電圧異常", "機器異常 / 入力電圧低下 31 V", "Input voltage error", "undervoltage"])
    assert.deepEqual(deviceSpeech("board/"+reason, clips).words, ["board","入力電圧異常"]);
  assert.deepEqual(deviceSpeech("right_thumb_mpa/過負荷",clips).words, ["right_thumb_mpa","過負荷"]);
  assert.deepEqual(deviceSpeech("board/過熱 / 電圧異常",clips).words, ["board","入力電圧異常","過熱"]);
  assert.equal(deviceSpeech("board/センサー A/B 無応答",clips).message, "センサー A/B 無応答");
});
