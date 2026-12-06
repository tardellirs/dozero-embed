"""The 21 MTEB-BR (por, v1) tasks.
Uses the registered benchmark when the installed mteb has it; otherwise builds the same task list from task_types.json.
The tasks themselves need an mteb that includes them (see docs/RECIPE.md, section 0)."""
import json, os
import mteb

TASK_TYPES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task_types.json")


def mteb_br_tasks():
    try:
        return list(mteb.get_benchmark("MTEB-BR (por, v1)").tasks)
    except Exception:
        names = list(json.load(open(TASK_TYPES)))
        tasks = list(mteb.get_tasks(tasks=names, languages=["por"]))
        missing = sorted(set(names) - {t.metadata.name for t in tasks})
        assert not missing, f"this mteb lacks MTEB-BR tasks: {missing}"
        return tasks
