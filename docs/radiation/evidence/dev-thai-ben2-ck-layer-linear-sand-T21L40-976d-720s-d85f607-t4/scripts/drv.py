"""Small local helper around tools/colab/colab_run.Driver (from the 30-day study).

    The state directory (holding runtime.json) is $COLAB_STATE_DIR.

    drv.py exec SESSION CODEFILE          run CODEFILE's source in SESSION, print stdout
    drv.py job TAG JOBFILE ARGS_JSON [FILE=DEST ...]
                                          write extra files on the runtime, then launch
                                          JOBFILE as a detached job (colab_jobs) with ARGS
    drv.py poll TAG                       one poll of a job
"""
import json
import os
import sys

STATE = os.environ["COLAB_STATE_DIR"]
sys.path.insert(0, os.path.join(os.environ.get("PALINTROPOS", "/home/user/Palintropos"), "tools", "colab"))
from colab_run import Driver  # noqa: E402
import colab_jobs  # noqa: E402

d = Driver(STATE)
cmd = sys.argv[1]
if cmd == "exec":
    res = d.execute(open(sys.argv[3]).read(), session=sys.argv[2])
    print(res.structured.get("stdout", ""), end="")
    if res.structured.get("stderr"):
        print(res.structured["stderr"], file=sys.stderr, end="")
    if res.failed:
        print(res.execution_error_text or res.error_text, file=sys.stderr)
        sys.exit(3)
elif cmd == "job":
    tag, jobfile, args = sys.argv[2], sys.argv[3], [sys.argv[4]]
    for pair in sys.argv[5:]:
        src, dest = pair.split("=", 1)
        code = (f"import os\nos.makedirs(os.path.dirname({dest!r}), exist_ok=True)\n"
                f"open({dest!r}, 'w').write({open(src).read()!r})\nprint('wrote', {dest!r})")
        res = d.execute(code, session="launcher")
        print(res.structured.get("stdout", ""), end="")
        if res.failed:
            sys.exit(3)
    res = d.execute(colab_jobs.launch_code(tag, open(jobfile).read(), args), session="launcher")
    print(res.structured.get("stdout", ""), end="")
    if res.failed:
        print(res.execution_error_text or res.error_text, file=sys.stderr)
        sys.exit(3)
    d.state.setdefault("jobs", {})[tag] = {"custom_job": os.path.basename(jobfile),
                                           "args": args}
    d.save()
elif cmd == "poll":
    out = d.poll(sys.argv[2])
    print(json.dumps({"verdict": out["verdict"], **(out["poll"] or {})}, indent=1))
