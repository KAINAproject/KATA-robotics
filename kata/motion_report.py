"""Operator-facing results of the pre-motion kinematic checks."""


def motion_steps(steps, actions, skills):
    result = []
    for number, step in enumerate(steps, 1):
        skill = skills[step["skill"]]
        ids = step.get("action_ids", [])
        title = "・".join(f"所作{i:02d} {actions[i]['name']}" for i in ids)
        label = skill.get("name", step["skill"])
        args = step.get("args", {})
        moved = {actions[i]["object"] for i in ids if "object" in actions[i]}
        if any(actions[i].get("action") == "place" and actions[i].get("destination") == "bowl" for i in ids):
            moved.add("bowl")
        if step["skill"] == "reference-home-v1":
            label = "終了時の初期姿勢" if args.get("phase") == "return" else "開始姿勢への移動"
        result.append(dict(step=number, skill=step["skill"], operation=skill["operation"],
                           profile=step["profile"], args=args, action_ids=ids,
                           label=f"{title}（{label}）" if title else label,
                           moves=sorted(moved),
                           window=skill.get("teaching_refinement", {}).get("grasp_window")))
    return result


def report_for(rows):
    failures = [f"{row['label']}　{issue['text']}" for row in rows for issue in row["issues"]]
    state = "failed" if failures else "checked"
    message = f"動作の事前チェック　{len(rows)}区間"
    if failures:
        message += f"、問題{len(failures)}件。\n" + "\n".join(failures)
    else:
        pending = sum(bool(row["pending"]) for row in rows)
        message += f"、実行時に再確認する区間は{pending}件です。"
    return dict(state=state, rows=rows, message=message)


def include_search_views(previous, report):
    """Keep checked camera withdrawals when the scene and full plan are checked again."""
    current = {row["search_view"] for row in report["rows"] if "search_view" in row}
    earlier = [row for row in previous.get("rows", []) if "search_view" in row and row["search_view"] not in current]
    return report_for([*earlier, *report["rows"]]) if earlier else report
