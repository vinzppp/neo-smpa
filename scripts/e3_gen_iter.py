"""E3' gen_iter design loop: the controller's own model designs, then revises, the memory fields and the action policy
of each task from its own train-episode logs. Train split only; the frozen result is experiments/e3_gen_iter/gen_iter.json.

  seed   RUN_DIR                 round 0: the one-shot gen design of train ep 0 (arm gen) -> gi_r0.json
  revise RUN_DIR K               feedback from the gi_rK train rows -> one model call per task -> gi_r{K+1}.json
  select RUN_DIR K_MAX           per task, the round with the most train successes (ties -> the earlier round)
                                 -> gen_iter.json and train_curve.json

RUN_DIR is a harness run directory (<out>/<run-id>) with rows under <stage>/clean/<task>_ep<n>_<arm>/result.json.
Every model prompt and answer is written to experiments/e3_gen_iter/log/. revise needs OPENAI_API_KEY and
OPENAI_API_URL and the MEMI checkout on sys.path (--memi-root).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN_DIR = ROOT / "experiments/e3_gen_iter"
LOG_DIR = DESIGN_DIR / "log"
TASKS = ["RouteStick", "SwingXtimes", "VideoUnmaskSwap", "StopCube", "VideoRepick"]
MODEL, EFFORT, MAX_TOKENS = "openai/gpt-6-luna", "low", 16000
MAX_FAILED_SHOWN, SEGMENT_CHARS, DEMO_CHARS = 5, 900, 5000

REVISE_SYSTEM = "You improve the task-specific prompts of a robot controller. Answer with JSON only."
REVISE_PROMPT = """You prepare the controller of a robot arm for a table-top task. The same prompts are used for every
episode of this task. Episodes differ in their goal details (for example counts, colours or which object), in object
positions and in the demonstration, so the prompts must work from what each episode shows, not from one episode.

The controller is another model. At each decision step it sees: the task goal; the observation steps recorded
since its previous decision (text from the simulator: each visible object by kind with its position [y, x] in a
256 x 256 front image, the gripper's position, height and finger opening, all with a timestep t); and the menu of
commands. On the first decision step it also sees the demonstration, if the task has one. It does not see earlier
steps again. Instead it keeps a small memory of named fields: at every decision step it reads the values it wrote at
the previous step and writes the changes. The episode allows at most 50 decisions.

The current prompts are:
1. The memory policy: the fields the controller records (1 to 6), each with a name and a description that says what
   the field holds, its value at the start, and exactly when and how to update it.
2. The action policy: instructions for choosing the menu command (and its point [y, x] when it needs one) from the
   fields and the current observations, up to and including when the task is complete.

CURRENT PROMPTS
{design}

EXAMPLE MENU
{menu}

EXAMPLE GOAL AND DEMONSTRATION (train episode {example_episode})
  goal: {example_goal}
{example_demo}

RESULTS WITH THE CURRENT PROMPTS ON {n} TRAIN EPISODES: {successes} succeeded, {failures} failed.
Goals of all {n} episodes:
{goals}

LOGS OF FAILED EPISODES (for each decision: the newest observation lines, the chosen command, the memory written)
{failed_logs}

Find why the controller failed, and rewrite the memory policy and the action policy so that it succeeds on new
episodes of this task. Keep what works. Write general rules, not rules for these particular episodes.

Answer with JSON only:
{{"diagnosis": "...", "fields": [{{"name": "...", "description": "..."}}], "policy_prompt_for_subgoal": "..."}}"""


def rows(run_dir: Path, arm: str) -> dict[str, list[dict]]:
    out = {task: [] for task in TASKS}
    for path in sorted(run_dir.rglob(f"*_{arm}/result.json")):
        row = json.loads(path.read_text())
        if row.get("arm") == arm and row.get("task") in out:
            out[row["task"]].append(row)
    for task in out:
        out[task].sort(key=lambda r: int(r["episode"]))
    return out


def design_of(row: dict) -> dict:
    gen = (row.get("policy") or {}).get("generated") or {}
    return {"fields": gen.get("fields") or [], "policy_prompt_for_subgoal": gen.get("policy_prompt_for_subgoal") or ""}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")


def seed(run_dir: Path) -> None:
    """Round 0 = the existing one-shot gen prompt, called once per task on train ep 0 (arm gen in the run)."""
    by_task, design = rows(run_dir, "gen"), {}
    for task in TASKS:
        first = [r for r in by_task[task] if int(r["episode"]) == 0]
        if not first:
            raise SystemExit(f"no gen row for {task} train ep0")
        design[task] = design_of(first[0])
        generate = [c for c in first[0]["policy"]["log"] if c.get("kind") == "generate"][0]
        write_json(LOG_DIR / f"r0_{task}.json", {"round": 0, "task": task, "source": "gen arm, train ep0",
                                               "prompt": generate.get("prompt"), "answer": generate.get("raw"),
                                               "status": generate.get("status")})
        if not design[task]["policy_prompt_for_subgoal"]:
            raise SystemExit(f"round 0 design for {task} is empty")
    write_json(DESIGN_DIR / "gi_r0.json", design)


def episode_log(row: dict) -> str:
    calls = [c for c in (row.get("policy") or {}).get("log") or [] if c.get("kind") == "decide"]
    lines = [f"--- train ep{row['episode']}: outcome {row.get('outcome')} "
             f"({(row.get('terminal') or {}).get('status')}), {len(calls)} decisions",
             f"  goal: {row.get('goal')}"]
    for d, c in zip(row.get("decisions") or [], calls):
        seg = (d.get("segment") or "").strip()
        if len(seg) > SEGMENT_CHARS:
            seg = "...\n" + seg[-SEGMENT_CHARS:]
        lines.append(f"[decision {d.get('index')}] observations t={d.get('t_from')}..{d.get('t_to')}:")
        lines.extend("    " + s for s in seg.splitlines())
        lines.append(f"  command: {c.get('command')}  result: {d.get('result')} {d.get('error') or ''}".rstrip())
        lines.append(f"  memory written: {c.get('memory_updates')}")
    return "\n".join(lines)


def demo_of(row: dict) -> str:
    decisions = row.get("decisions") or []
    head, sep, _ = (decisions[0].get("segment", "") if decisions else "").partition("EXECUTION STEPS")
    demo = head.strip() if sep and "DEMONSTRATION" in head else "(this task has no demonstration)"
    return demo if len(demo) <= DEMO_CHARS else demo[:DEMO_CHARS] + "\n  ... (demonstration cut)"


def menu_text(menu: list[dict]) -> str:
    return "\n".join(f"  {m.get('label')}. {m.get('action')}" + (" [needs a point]" if m.get("need_parameter") else "")
                     for m in menu or [])


def revise(run_dir: Path, k: int, memi_root: Path) -> None:
    sys.path.insert(0, str(memi_root))
    from memi.llm.parse import parse_object
    from memi.llm.rollout_client import RolloutClient

    arm, current = f"gi_r{k}", json.loads((DESIGN_DIR / f"gi_r{k}.json").read_text())
    by_task, chat, new = rows(run_dir, arm), RolloutClient(MODEL, EFFORT, MAX_TOKENS, 300.0), {}
    for task in TASKS:
        task_rows = by_task[task]
        if not task_rows:
            raise SystemExit(f"no {arm} rows for {task}")
        failed = [r for r in task_rows if not r.get("success")]
        example = task_rows[0]
        prompt = REVISE_PROMPT.format(
            design=json.dumps(current[task], indent=1, ensure_ascii=False), menu=menu_text(example.get("menu")),
            example_episode=example["episode"], example_goal=example.get("goal"), example_demo=demo_of(example),
            n=len(task_rows), successes=len(task_rows) - len(failed), failures=len(failed),
            goals="\n".join(f"  ep{r['episode']} ({'success' if r.get('success') else 'failed'}): {r.get('goal')}"
                            for r in task_rows),
            failed_logs="\n\n".join(episode_log(r) for r in failed[:MAX_FAILED_SHOWN]) or "(none failed)")
        text, rec = chat.send(REVISE_SYSTEM, [{"role": "user", "content": prompt}],
                              f"oracle.e3_gen_iter_revise.{task}.round{k + 1}")
        answer = parse_object(text) if text else None
        ok = isinstance(answer, dict) and isinstance(answer.get("fields"), list) and answer.get("fields") \
            and isinstance(answer.get("policy_prompt_for_subgoal"), str) and answer["policy_prompt_for_subgoal"]
        new[task] = ({"fields": [f for f in answer["fields"] if isinstance(f, dict)],
                      "policy_prompt_for_subgoal": answer["policy_prompt_for_subgoal"]} if ok else current[task])
        write_json(LOG_DIR / f"r{k + 1}_{task}.json", {
            "round": k + 1, "task": task, "from_round": k, "train_successes": len(task_rows) - len(failed),
            "train_episodes": [int(r["episode"]) for r in task_rows], "status": "valid" if ok else "unparseable_kept_previous",
            "diagnosis": answer.get("diagnosis") if isinstance(answer, dict) else None,
            "prompt": prompt, "answer": text, "usage": {key: rec.get(key) for key in rec if key != "raw"}})
        print(task, "valid" if ok else "UNPARSEABLE (kept previous)", rec.get("input_tokens"), rec.get("output_tokens"))
    write_json(DESIGN_DIR / f"gi_r{k + 1}.json", new)


def select(run_dir: Path, k_max: int) -> None:
    curve, final = {}, {}
    for k in range(k_max + 1):
        by_task = rows(run_dir, f"gi_r{k}")
        curve[f"gi_r{k}"] = {task: [sum(bool(r.get("success")) for r in by_task[task]), len(by_task[task])]
                             for task in TASKS}
    for task in TASKS:
        best = max(range(k_max + 1), key=lambda k: (curve[f"gi_r{k}"][task][0], -k))
        final[task] = json.loads((DESIGN_DIR / f"gi_r{best}.json").read_text())[task]
        curve.setdefault("selected_round", {})[task] = best
    write_json(DESIGN_DIR / "gen_iter.json", final)
    write_json(DESIGN_DIR / "train_curve.json", curve)
    print(json.dumps(curve, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("seed", "revise", "select"))
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("k", type=int, nargs="?")
    ap.add_argument("--memi-root", type=Path, default=Path("/root/e1/memi"))
    a = ap.parse_args()
    if a.command == "seed":
        seed(a.run_dir)
    elif a.command == "revise":
        revise(a.run_dir, a.k, a.memi_root)
    else:
        select(a.run_dir, a.k)


if __name__ == "__main__":
    main()
