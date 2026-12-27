# Reproduce the log probability bugs

[Catalogue](../../docs/validation/parity-bugs.md) · [Results](../../docs/validation/parity.md) · [Stored captures](../../tests/parity_bugs) · [Replay test](../../tests/test_parity_bugs.py)

Each script runs upstream code from the commit before a fix and from the fix itself, with the same small harness around both. It writes one capture for each side. [`tests/parity_bugs`](../../tests/parity_bugs) stores the captures, so the checker can be tested without any of this.

## Run

Use Python 3.11 on Linux. The first run clones the upstream repositories into `work/` and needs network access. No GPU is used.

```bash
uv venv --python 3.11 .venv-bugs
uv pip install --python .venv-bugs/bin/python -r experiments/parity_bugs/requirements.txt
uv pip install --python .venv-bugs/bin/python --no-deps --target experiments/parity_bugs/work/extra nemo-automodel==0.7.0 megatron-core==0.15.0
```

Run a few cases, or leave out the names to run all of them. Each takes 5 to 35 seconds.

```bash
.venv-bugs/bin/python experiments/parity_bugs/run.py t05 f07
```

```text
t05  before same, after same
f07  before same, after same
2 of 2 cases reproduced to the last bit
```

On another processor or with other library versions, scores can differ in the last digits. The script then prints by how much.

## What is upstream and what is not

- **Upstream** is the code that had the bug and the code around it, imported or cut out with `ast` at the exact commit. The docstring of each script names the functions and the pull request.
- **Harness** is a tiny random model, the prompts, the sampling loop, the calls between upstream functions, and stand-ins for Ray, servers, CUDA and packages that are not installed. It also creates the situation that triggers the fault, such as an aborted request, a stop token or a weight update.
- No score was written by hand and no fault was planted. The size of a gap comes from a tiny model and says nothing about real runs.
- **Engine cases** run vLLM's and SGLang's own Python on a CPU. Kernels compiled for a GPU are replaced by the same formula in torch, and the size of a weight change was chosen so that it shows. `e18` starts from an older commit than the parent of its fix. The parent also has the fault of `e22`, which hides this one.

The scripts are kept as they ran when the captures were stored. Only their folder names were changed, so the formatter leaves them alone.
