export const ceremonyTask = "sadocomplete";

/** Shared checkbox control for the phone UI and the Foxglove inference panel. */
export class TeachingActions {
  /**
   * @param {HTMLElement} host
   * @param {unknown} saved
   * @param {(ids: number[]) => void} changed
   */
  constructor(host, saved, changed) {
    host.innerHTML = `<details class="action-picker" open>
      <summary>実験する所作 <span class="action-count"></span></summary>
      <fieldset disabled aria-label="実験する所作">
        <div class="selection-tools"><button type="button">全選択</button><button type="button">全解除</button></div>
        <div class="action-list"></div>
      </fieldset>
    </details><p class="selection-hint" hidden>途中から始めるときは、道具の位置と把持状態をその所作の開始時に合わせてください。</p>`;
    this.group = /** @type {HTMLFieldSetElement} */ (host.querySelector("fieldset"));
    this.list = /** @type {HTMLElement} */ (host.querySelector(".action-list"));
    this.count = /** @type {HTMLElement} */ (host.querySelector(".action-count"));
    this.hint = /** @type {HTMLElement} */ (host.querySelector(".selection-hint"));
    this.buttons = this.group.querySelectorAll("button");
    this.key = "";
    this.retryRun = "";
    this.dismissedRun = "";
    /** @type {number[] | undefined} */
    this.retryIds = undefined;
    /** @type {{id:number, name:string}[]} */
    this.options = [];
    /** @type {HTMLInputElement[]} */
    this.boxes = [];
    /** @type {Set<number> | undefined} */
    this.saved = Array.isArray(saved) && saved.every(Number.isInteger) ? new Set(saved) : undefined;
    /** @param {number[]} ids */
    const choose = (ids) => {
      if (this.group.disabled) return;
      this.dismissedRun = this.retryRun;
      this.retryIds = undefined;
      this.saved = new Set(ids);
      changed(ids);
    };
    this.buttons[0].onclick = () => choose(this.options.map(a => a.id));
    this.buttons[1].onclick = () => choose([]);
    this.list.onchange = () => choose(this.options.filter((_, i) => this.boxes[i].checked).map(a => a.id));
  }

  /** @param {string | undefined} task
   * @param {{state:string, task?:string, action?:string, run_id?:string, selected_action_ids?:number[], current_actions?:{id?:number}[]} | undefined} run
   * @param {{id:number}[]} options */
  prepareRetry(task, run, options) {
    if (this.retryIds && task === this.retryTask && run?.task === task && (run?.action === "home" || run?.action === "check")) return;
    this.retryIds = undefined;
    this.retryRun = "";
    if (!task || run?.task !== task || run.action !== "start" || run.state !== "error" ||
        !run.run_id || run.run_id === this.dismissedRun) return;
    const available = options.map(a => a.id);
    const selected = run.selected_action_ids ?? available;
    const failed = selected.findIndex(id => run.current_actions?.some(a => a.id === id));
    if (failed < 0 || !selected.every(id => available.includes(id))) return;
    this.retryRun = run.run_id;
    this.retryTask = task;
    this.retryIds = selected.slice(failed);
  }

  get retryLabel() {
    return this.retryIds ? "所作" + String(this.retryIds[0]).padStart(2, "0") + "から再試行" : "";
  }

  get ids() {
    return this.retryIds ?? this.options.filter(a => !this.saved || this.saved.has(a.id)).map(a => a.id);
  }

  /**
   * @param {{id:number, name:string}[]} options
   * @param {boolean} locked
   * @param {number[] | undefined} [runningIds]
   */
  render(options, locked, runningIds) {
    const key = JSON.stringify(options);
    if (key !== this.key) {
      this.key = key;
      this.options = options;
      this.boxes = [];
      const rows = options.map(action => {
        const label = document.createElement("label");
        const box = document.createElement("input");
        box.type = "checkbox";
        box.value = String(action.id);
        this.boxes.push(box);
        label.append(box, String(action.id).padStart(2, "0") + "　" + action.name);
        return label;
      });
      this.list.replaceChildren(...rows);
    }
    const ids = runningIds ?? this.ids;
    this.boxes.forEach((box, i) => { box.checked = ids.includes(options[i].id); });
    this.group.disabled = locked || !options.length;
    this.buttons[0].disabled = ids.length === options.length;
    this.buttons[1].disabled = !ids.length;
    this.count.textContent = ids.length + " / " + options.length;
    this.hint.hidden = !ids.length || (!this.retryIds && ids.length === options.length);
  }
}
