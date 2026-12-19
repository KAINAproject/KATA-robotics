// device_voice.py writes canonical 44-byte WAV headers, mono PCM16 at 24 kHz.
// Decode only the base64 groups intersecting this clip, in bounded chunks.
export function voiceClip(audio: BaseAudioContext, url: string, range?: number[]): AudioBuffer {
  const rate = 24000;
  const base = url.indexOf(",") + 1;
  const start = 44 + 2 * Math.round((range?.[0] ?? 0) * rate);
  const size = (url.length - base) / 4 * 3 - (url.endsWith("==") ? 2 : url.endsWith("=") ? 1 : 0);
  const frames = range ? Math.round(range[1] * rate) : (size - start) / 2;
  if (!base || start < 44 || frames <= 0 || start + frames * 2 > size) throw Error("Invalid voice clip");
  const buffer = audio.createBuffer(1, frames, rate);
  const samples = buffer.getChannelData(0);
  for (let i = 0; i < frames; i += 8192) {
    const offset = start + 2 * i;
    const count = Math.min(8192, frames - i);
    const bytes = atob(url.slice(base + 4 * Math.floor(offset / 3),
      base + 4 * Math.ceil((offset + count * 2) / 3)));
    for (let j = 0, k = offset % 3; j < count; j++, k += 2) {
      const value = bytes.charCodeAt(k) | (bytes.charCodeAt(k + 1) << 8);
      samples[i + j] = (value << 16 >> 16) / 32768;
    }
  }
  return buffer;
}
