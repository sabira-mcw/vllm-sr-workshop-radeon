"""Build vllm_sr_workshop.ipynb from source cells. Run with .venv-build/bin/python build_notebook.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Route every prompt to the right model: vLLM Semantic Router on AMD Radeon

**Hardware:** one AMD Radeon PRO W7900 (48 GB, gfx1100) per attendee
**Software:** ROCm, Docker, vLLM `v0.35.0` (ROCm image), vLLM Semantic Router `v0.5.0`
**Models:** Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B, served side by side on the one GPU

Most chat traffic is easy: greetings, quick facts, short rewrites. Send all of it to your biggest model and you pay big-model prices for work a small model could do. The vLLM Semantic Router (`vllm-sr`) sits in front of your models, reads each request and sends it to the cheapest model that can answer it well.

In this notebook you will:

1. Start three vLLM backends (2B, 4B, 9B) on one 48 GB GPU
2. Install and start the vLLM Semantic Router and its Dashboard
3. See which signals fire for a prompt, which decision wins and which model answers
4. Fix a routing mistake on the running router, without a restart
5. Replay a 30-prompt workload and measure what routing saves
6. Go from routing to a Mixture of Models: Select, Cascade, Fusion and Workflow
7. Score all four modes against two baselines (always 2B, always 9B) on questions with known answers
8. Design your own routing policy and score it

> The prices in this notebook are notional estimates we set in the config so cost shows up in the numbers. They are not quotes for any real service.
""")

md(r"""
## How semantic routing works

![one model vs a routed fleet](docs/diagrams/01-one-model-vs-fleet.png)

The router does three things for every request:

| Step | What happens | In this workshop |
|---|---|---|
| **Signals** | Small questions about the prompt, answered fast | `task` (chat, facts, writing, code, stem, analysis) and `depth` (instant, light, multi_step, deep), answered by a small decision model on the **CPU**; one regex keyword signal |
| **Decisions** | Rules over signals, checked from highest priority down; first match wins | `hard-to-large` (300), `medium-to-4b` (200), `easy-to-small` (100, the catch-all) |
| **Model** | The decision names the backend model | 2B, 4B or 9B, each a normal vLLM server |

![signals, decisions, models](docs/diagrams/02-signals-decisions-models.png)

Your app keeps using the OpenAI API. The only change is the model name: `vllm-sr/auto`.
""")

md(r"""
## What runs where

![workshop topology](docs/diagrams/03-workshop-topology.png)

The decision model runs on the CPU, so the whole GPU goes to the three backends. Each backend gets a fixed VRAM budget (measured on the reference run, see the README): 7.6 + 13.0 + 23.5 = 44.1 GiB of the card's 44.7 GiB (48 GB).
""")

md(r"""
---
# Part 1: Check the GPU

All three models must fit on your GPU together, so check its memory first. You need about 44 GiB free.

Anything that starts with `sr.` comes from `workshop_helpers.py`, the helper file next to this notebook.
""")
code(r"""
import json, time
import workshop_helpers as sr

gpu = sr.gpu_report()
""")

md(r"""
---
# Part 2: Start three models on one GPU

The router needs models to choose from, so we start those first.

| Model | Port | GPU memory | Used for |
|---|---|---|---|
| Qwen3.5-2B | 8001 | 7.6 GiB | chat, greetings, quick facts |
| Qwen3.5-4B | 8002 | 13.0 GiB | writing, summaries, light analysis |
| Qwen3.5-9B | 8003 | 23.5 GiB | code, maths, multi-step reasoning |

Each model runs in its own container and gets a fixed share of the memory. Otherwise the first one would take most of the GPU.

The first start takes about 7 minutes. While you wait, open `configs/routing-rules.yaml`, the file with the routing rules, and look at `decisions`. Which model should answer "Write a haiku about GPUs"?
""")
code(r"""
t0 = time.time()
for b in sr.FLEET:
    sr.start_backend(b)
    sr.wait_backend(b)
print(f"\nfleet up in {time.time() - t0:.0f} s")
sr.gpu_report();
""")

md(r"""
Check that each model answers on its own, before we add the router.
""")
code(r"""
for b in sr.FLEET:
    r = sr.chat_direct(b, "In one sentence: what is a GPU?", max_tokens=48)
    print(f"{r['model']:18s} {r['latency_s']:.2f}s  {r['answer'].strip()[:90]}")
""")

md(r"""
---
# Part 3: Start the router

The models are running. Now install the router, which will choose between them for each question.
""")
code(r"""
%pip install -q vllm-sr==0.5.0
!{sr.vllm_sr()} --version
""")

md(r"""
### The routing rules

`configs/routing-rules.yaml` tells the router when to use each model:

- **Signals** describe the question. `task` is the kind of work, and `depth` is how much thinking it needs.
- **Decisions** are the rules, such as "code goes to the 9B". If several match, the highest priority wins.

The file also gives each model a made-up price, so we can compare costs later. The 9B costs six times as much as the 2B.
""")
code(r"""
import yaml
cfg = yaml.safe_load(open("configs/routing-rules.yaml"))
for d in cfg["recipes"][0]["decisions"]:
    conds = [f"{c['type']}:{c['name']}" + (f"={c['label']}" if "label" in c else "")
             for c in d["rules"]["conditions"]] or ["(always)"]
    print(f"priority {d['priority']}  {d['name']:15s} -> {d['modelRefs'][0]['model']:16s}  if {' OR '.join(conds)}")
""")
code(r"""
print(sr.cli("config", "validate", "--config", "configs/routing-rules.yaml").stdout.splitlines()[0])
""")

md(r"""
### Start it

This starts the router and its web page, the Dashboard. The router reads each question with a small model of its own. `--platform cpu` keeps that model off the GPU.

It takes about 15 seconds, or longer the first time because of the download.
""")
code(r"""
t0 = time.time()
sr.cli("serve", "--config", "configs/routing-rules.yaml", "--platform", "cpu",
       "--minimal", "--dashboard", timeout=2400)
sr.wait_router()
print(f"serve took {time.time() - t0:.0f} s")
""")

md(r"""
### Ask without choosing a model

Send the question to `vllm-sr/auto`, and the router chooses for you. The `x-vsr-*` lines show which rule and model it used, and the cost.
""")
code(r"""
res = sr.ask("What is the capital of Japan?")
sr.show(res)
print()
for k in ("x-vsr-selected-decision", "x-vsr-selected-model", "x-vsr-cost"):
    print(f"{k}: {res['headers'].get(k)}")
""")

md(r"""
Now try four different prompts. Before you run the cell, guess which model each one will go to.

<details>
<summary>Check your guesses</summary>

The greeting goes to the 2B, the rewrite to the 4B, and the code and maths prompts to the 9B. Routing adds roughly 0.15 s to each request.

</details>
""")
code(r"""
prompts = [
    "Good morning! How are you today?",
    "Rewrite this to sound more polite: send me the report now.",
    "Write a Python function that checks whether a string is a palindrome.",
    "Solve for x: 2x^2 - 8x + 6 = 0. Show the steps.",
]
for p in prompts:
    sr.show(sr.ask(p, max_tokens=200)); print()
""")

md(r"""
---
# Part 4: See why it picked that model

The Dashboard shows every request with its rule, model and cost. This cell creates a login for it:
""")
code(r"""
sr.register_admin()
""")

md(r"""
Open **http://localhost:8700** and sign in. (On a remote machine, first run `ssh -L 8700:localhost:8700 <host>`.) Find your questions under **Requests**, then look at the rules under **Decisions**.

![Dashboard: decisions](docs/screens/decisions.png)

To see the scores behind a choice, use `route preview`. It doesn't call any of the three models, so it is a quick way to test a rule.
""")
code(r"""
for p in ["What is the capital of Japan?",
          "Summarize the key points of our CI pipeline in three bullets.",
          "Write a Python function that checks whether a string is a palindrome."]:
    sr.show_preview(sr.preview(p))
""")

md(r"""
---
# Part 5: Your turn: fix a routing mistake

The router makes mistakes too. This is an easy question, but watch where it goes:
""")
code(r"""
sr.show_preview(sr.preview("What does HTTP status 404 mean?"))
""")

md(r"""
The router sees that this is a `facts` question, but it also thinks the question needs `deep` thinking. So the rule `hard-to-large` wins, and the **9B** answers. That costs about six times more than it should.

**Your task:** send "what does X mean?" questions to the 2B. Fill in the two blanks at the top of the cell:

1. `PATTERN`: a regex (text pattern) that matches `what does ... mean`.
2. `PRIORITY`: a number that beats `hard-to-large`, which has 300.

The cell saves your rule in `configs/my-workshop.yaml` and loads it into the running router.

<details>
<summary>Hint</summary>

`^` means "starts with" and `.+` means "any text". So `^how do I .+ work` matches "How do I make this work".

</details>

<details>
<summary>Solution</summary>

`PATTERN = r"^what does .+ mean"` and `PRIORITY = 400`. For a stricter pattern, see `configs/exercise-solution.yaml`.

</details>
""")
code(r"""
PATTERN = r""      # <- your regex here
PRIORITY = 0       # <- your priority here

import copy
my = copy.deepcopy(cfg)
recipe = my["recipes"][0]

# 1. The signal: a case-insensitive regex.
recipe["signals"]["keywords"].append({
    "name": "definition_lookup",
    "operator": "OR",
    "method": "regex",
    "case_sensitive": False,
    "keywords": [PATTERN],
})

# 2. The decision: if the signal matches, use the 2B.
recipe["decisions"].append({
    "name": "definition-to-small",
    "description": "Short 'what does X mean' lookups go to the 2B.",
    "priority": PRIORITY,
    "rules": {"operator": "AND",
              "conditions": [{"type": "keyword", "name": "definition_lookup"}]},
    "modelRefs": [{"model": "Qwen/Qwen3.5-2B", "use_reasoning": False}],
})

if PATTERN and PRIORITY:
    yaml.safe_dump(my, open("configs/my-workshop.yaml", "w"), sort_keys=False)
    sr.apply_config("configs/my-workshop.yaml")
else:
    print("Fill in PATTERN and PRIORITY first, then run this cell again.")
""")

md(r"""
Now check your rule. The first two questions should go to `definition-to-small` and the 2B. The other two should not change.
""")
code(r"""
time.sleep(3)
for p in ["What does HTTP status 404 mean?", "What does idempotent mean?",
          "What is the capital of Japan?",
          "Write a Python function that checks whether a string is a palindrome."]:
    sr.show_preview(sr.preview(p))
sr.show(sr.ask("What does HTTP status 404 mean?", max_tokens=80))
""")

md(r"""
Put the original rules back before Part 6, so that everyone measures the same thing.
""")
code(r"""
sr.apply_config("configs/routing-rules.yaml")
time.sleep(3)
sr.show_preview(sr.preview("What does HTTP status 404 mean?"))
""")

md(r"""
---
# Part 6: What does routing save?

We send 30 prompts that look like a day of chat at work (`data/30-prompts.json`): 15 easy, 7 medium and 8 hard. The router records what it spent, and what the 9B would have cost for the same work. That second number is our **baseline**.
""")
code(r"""
from collections import Counter
workload = sr.load_workload()
t_start = time.time()
rows = sr.run_workload(workload)
elapsed = time.time() - t_start

per_model = Counter(r["model"] for r in rows)
for m, n in sorted(per_model.items()):
    print(f"{m:18s} {n:2d} requests  ({n / len(rows):.0%})")
""")
code(r"""
time.sleep(2)                      # let the router flush its replay records
u = sr.usage(time.time() - t_start)
assert u["requests"]["completed"] == len(rows), f"usage window caught {u['requests']['completed']} requests, expected {len(rows)}"
c = next(x for x in u["cost"] if x["currency"] == "USD")
print(f"requests        : {u['requests']['completed']} completed, {u['requests']['failed']} failed")
print(f"actual spend    : ${c['actual_spend']:.6f}   (notional prices)")
print(f"9B baseline     : ${c['baseline_spend']:.6f}")
print(f"saved           : ${c['total_saved']:.6f}  = {c['total_saved'] / c['baseline_spend']:.1%}")
""")

code(r"""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(["all on Qwen3.5-9B", "routed (vllm-sr/auto)"], [c["baseline_spend"] * 1e3, c["actual_spend"] * 1e3],
        color=["#7f7f7f", "#ED1C24"])
ax.set_xlabel("notional cost for 30 requests (USD x 1000)")
ax.set_title(f"Routing saved {c['total_saved'] / c['baseline_spend']:.0%} on this workload (estimate)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.show()
""")

md(r"""
### Where did the router get it wrong?

The saving only counts if hard prompts still reach a model that can answer them. We labelled each prompt with the size we would pick. An **over-route** used a bigger model than needed and wastes money. An **under-route** used a smaller one and risks a bad answer.

In our run there were five over-routes and no under-routes.
""")
code(r"""
tier_of = {"Qwen/Qwen3.5-2B": "small", "Qwen/Qwen3.5-4B": "medium", "Qwen/Qwen3.5-9B": "large"}
rank = {"small": 0, "medium": 1, "large": 2}
for r in rows:
    got = tier_of.get(r["model"], "?")
    if got != r["expected_tier"]:
        kind = "over-route " if rank[got] > rank[r["expected_tier"]] else "under-route"
        print(f"{kind}  expected {r['expected_tier']:6s} got {got:6s}  {r['prompt'][:70]}")
""")

md(r"""
---
# Part 7: Let models work together

So far, one model has answered each question. In a **Mixture of Models** (MoM), several models work on the same question, so one can catch a mistake that another makes.

| Mode | `model` you send | What happens |
|---|---|---|
| **Select** | `vllm-sr/auto` | The router picks one model, as in Parts 3-6 |
| **Cascade** | `vllm-sr/cascade` | The 2B tries first; if it is not sure, the 4B, then the 9B |
| **Fusion** | `vllm-sr/fusion` | The 2B and 4B both answer; the 9B writes the final answer |
| **Workflow** | `vllm-sr/flow` | The 4B writes a draft; the 9B reviews and finishes it |

`configs/teamwork-modes.yaml` has the same rules as before, plus the settings for the three new modes. Load it:
""")
code(r"""
import requests
sr.apply_config("configs/teamwork-modes.yaml")
time.sleep(3)
print([m["id"] for m in requests.get(f"{sr.ROUTER}/v1/models").json()["data"]])
""")

md(r"""
### Select: pick one model

We will give all four modes the same maths question, taken from `data/24-questions-with-answers.json`. Select goes first.
""")
code(r"""
mom = yaml.safe_load(open("configs/teamwork-modes.yaml"))
items = sr.load_mom_eval()
q = items[12]           # a GSM8K maths problem
print(q["q"], "\nknown answer:", q["a"], "\n")
sr.show_mode(q, "vllm-sr/auto")
""")

md(r"""
### Cascade: start small, move up if unsure

The 2B answers first. The router can't tell if the answer is right, so it checks how **sure** the 2B was.

For each word it writes, the 2B gives a score from 0 to 1 for how sure it is. If the average is 0.95 or higher, the router keeps the answer. Otherwise it asks the next model. You can see this limit in the settings below, as `gte: 0.95` (`gte` means "greater than or equal to").

In our run the 2B was sure of a wrong answer, so the router never asked the 9B.
""")
code(r"""
sr.show_recipe(mom, "cascade")
sr.show_mode(q, "vllm-sr/cascade")
""")

md(r"""
### Fusion: two models answer, a third decides

The 9B is the judge: it reads both answers and writes the final one. In our run the 2B and 4B disagreed. The judge usually got it right, but sometimes its answer hit the length limit and was cut off, which counts as wrong.
""")
code(r"""
sr.show_recipe(mom, "fusion")
sr.show_mode(q, "vllm-sr/fusion")
d = requests.post(f"{sr.ROUTER}/v1/chat/completions", timeout=300, json={
    "model": "vllm-sr/fusion", "messages": [{"role": "user", "content": q["q"] + sr.MOM_SUFFIX}],
    "max_tokens": 1024, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).json()
for p in d["fusion"]["responses"]:
    print(f"\n== panel {p['model']}:\n{p['content'][-300:]}")
print(f"\n== judge {d['fusion']['judge_model']} (final):\n{d['choices'][0]['message']['content'][-300:]}")
""")

md(r"""
### Workflow: draft, then review

The 9B checks the 4B's draft before you see the answer. In our run the answer was right, at about five times the cost of Select.
""")
code(r"""
sr.show_recipe(mom, "flow")
sr.show_mode(q, "vllm-sr/flow")
""")

md(r"""
---
# Part 8: Which mode is best?

One question is not enough to compare the modes, so now each one answers 24: 12 easy facts and 12 school maths problems. We also run all 24 on the 2B alone and on the 9B alone, to have something to compare with.

In the table, look at **acc** (correct answers) and **cost** first. **left 2B** is how often a bigger model gave the final answer.

This takes about 2 minutes.
""")
code(r"""
t_mom = time.time()
modes = {"always 2B": sr.SMALL, "always 9B": sr.LARGE, "Select": "vllm-sr/auto",
         "Cascade": "vllm-sr/cascade", "Fusion": "vllm-sr/fusion", "Workflow": "vllm-sr/flow"}
results = {label: sr.run_mom(items, m) for label, m in modes.items()}
summary = sr.mom_table(results)
""")
code(r"""
final, attempts = sr.cascade_escalations(time.time() - t_mom)
print("cascade: final model ->", dict(final))
print("cascade: model calls per request ->", dict(sorted(attempts.items())))
""")
code(r"""
fig, ax = plt.subplots(figsize=(7, 4))
for label, s in summary.items():
    ax.scatter(s["cost"] * 1e3, s["accuracy"] * 100, s=80)
    ax.annotate(label, (s["cost"] * 1e3, s["accuracy"] * 100), textcoords="offset points", xytext=(6, 4))
ax.set_xlabel("notional cost for 24 requests (USD x 1000)")
ax.set_ylabel("correct (%)")
ax.set_title("Quality vs cost: four MoM modes and two baselines")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.show()
""")

md(r"""
### What the results show

- **Select** got all 24 right, like the 9B, and cost about a quarter less.
- **Cascade** was the cheapest mode but missed 2 or 3 each time. The smaller models were sure of those answers, so the 9B never saw the questions.
- **Fusion** and **Workflow** cost 2 to 3 times more than the 9B and were no more accurate. The 9B already gets everything right here. They may help on questions it gets wrong.

These are from our runs, and yours may differ by a question or two. Here is what Cascade got wrong:
""")
code(r"""
for r in results["Cascade"]:
    if not r["correct"]:
        print(f"[{r['kind']}] final={r['final_model']}  {r['q'][:70]}\n    ...{r['answer'][-90:]!r}")
""")

md(r"""
---
# Part 9: Design your own policy

**Goal:** get all 24 right for less than Select, which cost \$0.0047 in our run.

### Warm-up: change one number

Cascade kept a few wrong answers because the models were more than 0.95 sure. If we raise `gte` to 0.99, the router keeps fewer answers and asks the 9B more often. But every extra call costs money.

Before you run it, guess: will Cascade get more right, and will it still cost less than Select?

The cell saves the change in `configs/my-policy.yaml`, your own copy of the settings.

<details>
<summary>What happened in our run</summary>

Cascade got all 24 right, but it cost \$0.0095, twice as much as Select and more than the 9B alone. At 0.99 even the easy questions were passed on to a bigger model. Try a value between 0.95 and 0.99.

</details>
""")
code(r"""
GTE = 0.99
my = yaml.safe_load(open("configs/teamwork-modes.yaml"))
for rec in my["recipes"]:
    if rec["name"] == "cascade":
        rec["decisions"][0]["algorithm"]["escalate"]["accept"]["confidence"]["gte"] = GTE
yaml.safe_dump(my, open("configs/my-policy.yaml", "w"), sort_keys=False)
sr.apply_config("configs/my-policy.yaml")
time.sleep(3)
results[f"Cascade {GTE}"] = sr.run_mom(items, "vllm-sr/cascade")
_ = sr.mom_table(results)
""")

md(r"""
### Now your own idea

Edit `configs/my-policy.yaml`, save it, and run the next cell to score it. (The warm-up cell resets the file.) Try one of these:

1. Send some of the maths prompts to the 4B. How many can you move before accuracy drops?
2. Make the 4B the judge in Fusion. Is it still as accurate?
3. Send only `deep` questions to Fusion, and the rest to Select.
4. Use the real prices your team pays. Does the winner change?
""")
code(r"""
MY_MODEL = "vllm-sr/auto"      # or vllm-sr/cascade, vllm-sr/fusion, vllm-sr/flow, or your own entrypoint
sr.apply_config("configs/my-policy.yaml")
time.sleep(3)
results["my policy"] = sr.run_mom(items, MY_MODEL)
_ = sr.mom_table(results)
""")

code(r"""
# Put the original rules back when you are done.
sr.apply_config("configs/routing-rules.yaml")
""")

md(r"""
---
# Summary

- Your app uses one model name, `vllm-sr/auto`, and the router picks the model.
- **Signals** describe the question. **Decisions** are your rules.
- You can change the rules while the router is running, and test them with `route preview`.
- Routing cut the cost of 30 everyday prompts by about 42% in our run.
- Using more models per question cost more here and did not give better answers. Try it on your own questions before you decide.

### Clean up
""")
code(r"""
# Uncomment to stop everything this notebook started.
# print(sr.cli("stop").stdout[-300:])
# sr.stop_fleet()
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "vllm-sr-workshop", "display_name": "Python (vllm-sr workshop)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, "vllm_sr_workshop.ipynb")
import subprocess, sys
subprocess.run([sys.executable, "scripts/embed_notebook_images.py", "vllm_sr_workshop.ipynb"], check=True)
print("cells:", len(C))
