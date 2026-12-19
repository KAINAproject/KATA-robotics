const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const clips = require("../src/deviceVoice.json");

test("offline recovery clips cover grasp objects and corrections up to 10 mm", () => {
  for (const name of ["やかん", "茶巾", "茶筅", "建水", "棗", "茶碗"]) {
    assert.ok(clips[`クウェンは今の位置では${name}を掴めないと判断しました。深度を測って補正方向を確認します。`]);
    assert.ok(clips[`クウェンが${name}を掴めると判断しました。指を閉じて把持します。`]);
  }
  assert.ok(clips.correction);
  for (let mm = 0; mm <= 10; mm++) assert.ok(clips[mm]);
});

test("every offline clip is within the mono PCM file", () => {
  const wav = fs.readFileSync(path.join(__dirname, "../src/deviceVoice.wav"));
  assert.equal(wav.readUInt16LE(22), 1);
  assert.equal(wav.readUInt16LE(34), 16);
  const rate = wav.readUInt32LE(24);
  const frames = wav.readUInt32LE(40) / 2;
  let end = 0;
  for (const [offset, duration] of Object.values(clips).sort(([a], [b]) => a - b)) {
    assert.equal(Math.round(offset * rate), end);
    assert.ok(duration > 0);
    end += Math.round(duration * rate);
  }
  assert.equal(end, frames);
});

require("./register-ts.js");
const { voiceClip } = require("../src/voiceClip.ts");
test("each decoded phrase matches the source PCM sample for sample", () => {
  const audio = { createBuffer(channels, frames, rate) {
    assert.equal(channels, 1);
    assert.equal(rate, 24000);
    const data = new Float32Array(frames);
    return { getChannelData: () => data };
  }};
  for (const name of ["deviceVoice", "operator-call", "voltage-low"]) {
    const wav = fs.readFileSync(path.join(__dirname, "../src", name + ".wav"));
    assert.equal(wav.readUInt32LE(24), 24000);
    assert.equal(wav.readUInt32LE(40), wav.length - 44);
    const url = "data:audio/wav;base64," + wav.toString("base64");
    for (const range of name === "deviceVoice" ? Object.values(clips) : [undefined]) {
      const data = voiceClip(audio, url, range).getChannelData(0);
      const start = 44 + 2 * Math.round((range?.[0] ?? 0) * 24000);
      assert.equal(data.length, range ? Math.round(range[1] * 24000) : (wav.length - 44) / 2);
      for (let i = 0; i < data.length; i++) {
        assert.equal(data[i], wav.readInt16LE(start + i * 2) / 32768);
      }
    }
  }
});
