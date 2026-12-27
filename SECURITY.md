# Security

## Reporting a vulnerability

Please keep sensitive details out of issues, pull requests and test logs. Use the private channel you share with the maintainer. If you need one, ask [@tomtommyyuan](https://github.com/tomtommyyuan) for a private way to follow up. Include only a request for contact in any public message.

Once you have a private channel, include the commit or package version, affected adapter, environment and the smallest synthetic example that demonstrates the impact. Omit real prompts, model weights, credentials and data from training runs.

For ordinary numerical discrepancies, use the [bug report form](https://github.com/tomtommyyuan/RewardCheck/issues/new?template=bug_report.yml) with synthetic inputs.

## Running checks safely

- Prefer the [array checks](docs/frameworks.md) if you only need to inspect stored values. Use data from a trusted source.
- The trainer adapters run your Python code, including model factories, environment wrappers, callbacks and reward functions. They can access files, credentials and the network with your process's permissions. Use a dedicated process with only the access the test needs.
- Use disposable simulations and model instances. Avoid live training jobs, shared environments and physical devices. The [stop guards](docs/how-it-works.md#stopping-and-interpretation) check optimizer behavior. They cannot undo side effects from user code.
- [Parity captures](docs/parity.md#share-a-case) of real jobs contain token IDs, which spell the text. Keep the directory of a run private and pass on a copy made by `rewardcheck parity share`, which leaves out token IDs and options. `trials.jsonl`, `recipe.patch` and `replay.json` list options, so look for keys in them first. RewardCheck reads these files as JSON, never unpickles one and starts no process. Load slime's dumps with `weights_only=True`.
- Review reports before sharing them. `REWARDCHECK_DEBUG=1` lets the original exception propagate, which can expose local paths or input data.
