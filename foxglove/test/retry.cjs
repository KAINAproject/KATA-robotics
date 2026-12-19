const test = require("node:test");
const assert = require("node:assert/strict");

test("retry uses failed action and remaining selection, preserving manual changes", async () => {
  const { TeachingActions } = await import("../../web/teaching-actions.js");
  const group = { querySelectorAll: () => [{}, {}] };
  const picker = new TeachingActions({ querySelector: () => group }, [1, 3, 5], () => {});
  const options = picker.options = [1,2,3,4,5].map(id => ({id}));
  const run = {task:"tea", action:"start", state:"error", run_id:"a", step:12,
    selected_action_ids:[1,3,5], current_actions:[{id:3}]};
  const update = changes => picker.prepareRetry("tea", {...run, ...changes}, options);
  for (const changes of [{state:"stopped"}, {task:"other"}, {current_actions:[]}, {action:"home"}]) {
    update(changes);
    assert.equal(picker.retryLabel, "");
  }
  update({});
  assert.deepEqual(picker.ids, [3,5]);
  assert.equal(picker.retryLabel, "所作03から再試行");
  update({action:"home", state:"complete"});
  assert.deepEqual(picker.ids, [3,5]);
  picker.buttons[0].onclick();
  update({});
  assert.deepEqual(picker.ids, [1,2,3,4,5]);
  update({run_id:"b", selected_action_ids:[3,5], current_actions:[{id:5}]});
  assert.deepEqual(picker.ids, [5]);
  update({state:"complete"});
  assert.deepEqual(picker.ids, [1,2,3,4,5]);
});
