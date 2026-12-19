export type DeviceStatus = {
  fresh: boolean;
  faults: { joint: string; label: string; flags: number; reasons: string[] }[];
};

export function deviceAlert(devices: DeviceStatus | undefined) {
  if (!devices?.fresh) return { text: "機器診断待ち（電源・通信を確認）", keys: [] as string[] };
  const rows = devices.faults;
  return {
    text: rows.length ? ["機器異常　" + rows.length + "軸",
      ...rows.map(row => row.label + "　" + row.reasons.join("・") + "（" + row.flags + "）")].join("\n") : "",
    keys: rows.flatMap(row => row.reasons.map(reason => row.joint + "/" + reason)),
  };
}

export class DeviceVoice {
  private heard = new Set<string>();
  next(keys: string[], ready: boolean): string | undefined {
    this.heard = new Set(keys.filter(key => this.heard.has(key)));
    const next = ready ? keys.find(key => !this.heard.has(key)) : undefined;
    if (next) this.heard.add(next);
    return next;
  }
}

export function deviceSummary(devices?: DeviceStatus) {
  if (!devices?.fresh) return "機器診断待ち";
  const rows = devices.faults;
  if (!rows.length) return "機器異常なし";
  return "機器異常 " + rows.length + "軸　" + rows[0].label + " " + rows[0].reasons.join("・");
}

// BoardHealth can include free text, measurements and slashes in the message.
export function deviceSpeech(key: string, clips: Record<string, number[]>) {
  const split = key.indexOf("/");
  const joint = key.slice(0, split);
  const reason = key.slice(split + 1).trim();
  const target = Array.isArray(clips[joint]) ? joint : "unknown";
  const causes = [
    [/通信異常/, "通信異常"],
    [/関節実測の更新停止/, "関節実測の更新停止"],
    [/診断値の更新停止/, "診断値の更新停止"],
    [/電圧(?:の)?(?:異常|低下|上昇|不足|超過|エラー)|(?:過|低)電圧|(?:under|over)[ -]?voltage|voltage (?:error|fault|abnormal|low|high)|(?:low|high) voltage/i, "入力電圧異常"],
    [/過熱|overheat/i, "過熱"],
    [/電気系異常/, "電気系異常"],
    [/過負荷|overload/i, "過負荷"],
  ] as const;
  const words = causes.filter(([pattern]) => pattern.test(reason)).map(([, name]) => name);
  if (words.length) return { words: [target, ...words] };
  if (!reason || reason === "機器異常" || reason === "その他の機器異常")
    return { words: [target, reason || "機器異常"] };
  return { words: [target, "機器異常"], message: reason };
}
