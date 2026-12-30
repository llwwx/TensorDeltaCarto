<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a> · <a href="examples/">Examples</a> · <a href="tests/">Tests</a></p>

<p align="center"><img src="assets/banner.svg" alt="One raised cell marks the change at backbone.weight row 1, column 1." width="960"></p>

<h1 align="center">TensorDeltaCarto</h1>

<p align="center"><strong>Trace a checkpoint difference to its layer, row and column.</strong></p>

**One-minute checkpoint check** · With CPU PyTorch, NumPy and SafeTensors installed, run a head-only update that accidentally modifies a frozen weight. Ask for the two largest changes.

```bash
python tensordeltacarto.py --demo frozen-bug --top-changes 2 --summary
```

```text
REVIEW  tensors=2  changes=2  issues=2  peak=backbone.weight[1,1]  abs=0.5
```

Exit `1`. The weight at `[1, 1]` moved from `5.0` to `5.5`. The ranking covers fully measured floating tensors only.

<p align="center"><img src="assets/badges.svg" alt="Python 3.10+ · Dependencies 3 · Version 0.2.1 · Ruff 0.17.8 · License 0BSD" width="635"></p>

[Quick start](#quick-start) · [Integration](#integration) · [Data contract](#data-contract) · [CLI reference](#cli-reference) · [Scope and limits](#scope-and-limits) · [Development and verification](#development-and-verification)

## Why TensorDeltaCarto?

Both checkpoints have the same tensor names and dimensions. The negative control adds `0.5` to one of the 12 backbone values, while a permitted `0.25` update changes the head. The report separates the two changes.

- A supposedly frozen backbone changes by one element.
- A misspelled prefix protects no baseline tensor.
- A dtype change prevents a value-by-value comparison.

![The backbone moves from 5.0 to 5.5 and the head from 1.0 to 1.25.](assets/concept.svg)

## Quick start

From the repository root, use Python 3.10+ · `torch>=2.5`, `safetensors>=0.4`, `numpy>=1.24`.

On Linux and Windows, install the CPU build used by CI first. On macOS use `python -m pip install torch==2.5.1`.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
```

```bash
python -m pip install .
tensordeltacarto --demo good --summary
python -m tensordeltacarto --demo good --json
```

To exercise a deliberate failure directly from the checkout, run the next command. Exit `1` is expected. Omit `--summary` for the full JSON report.

```bash
python tensordeltacarto.py --demo frozen-bug --summary
```

![The third comparison adds a ranked coordinate to the review summary.](assets/demo.svg)

[Passing report](examples/safe-report.json) · [Failing report](examples/broken-report.json) · [Original plot](assets/demo.png). Both controls use synthetic data.

## Integration

Scan aligned floating tensors in blocks along axis 0. Count unequal elements, accumulate squared differences in float64 and report maximum absolute change, RMS and relative L2. Results are grouped by the part of each key before the first dot. Protection and allow-list rules are independent.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from safetensors.torch import save_file
from tensordeltacarto import compare

with TemporaryDirectory() as tmp:
    a, b = Path(tmp) / "a.safetensors", Path(tmp) / "b.safetensors"
    save_file({"head.w": torch.zeros(2)}, a)
    save_file({"head.w": torch.ones(2)}, b)
    result = compare(a, b, allow_change=["head."])
    assert result["pass"] and result["tensors"][0]["changed"] == 2
```

For your files run `tensordeltacarto before.safetensors after.safetensors --protect backbone. --allow-change head.`. Prefixes use literal string matching.

Run the built-in control after installation. For your own integration, assert the API result in a project test.

```yaml
- name: Check TensorDeltaCarto control
  run: python -m tensordeltacarto --demo good --summary
```

### Inspect a specific coordinate

Pass `top_changes=10` to `compare` or use `--top-changes 10`. JSON adds a global list sorted by decreasing absolute delta, then tensor name and row-major index. Each item includes `before`, `after` and the zero-based `index` (empty for a scalar). Summaries show just the largest change. Ties resolve identically across block sizes. A later invalid block discards that tensor’s earlier candidates. Weight values appear only when requested, so treat this output as model data.

## Data contract

| Field | Contract |
|---|---|
| `before, after` | Two local SafeTensors files. Added, missing and reshaped tensors produce issues. |
| `max_chunk` | API limit in elements, default 262144. An entire axis-0 row must fit. |
| `tensors` | F16, F32, F64 and BF16 are measured. A zero baseline norm gives null `relative_l2`. |
| `groups, issues` | Counts separate measured elements from unmeasured tensors. A missing policy prefix fails the audit. |

First `issues` record from the failing report

```json
{
  "tensor": "backbone.weight",
  "type": "protected_changed"
}
```

## CLI reference

| Argument | Behavior |
|---|---|
| `before after` | Provide the baseline and candidate paths together. |
| `--protect PREFIX` | Repeat for each prefix that must stay unchanged. |
| `--allow-change PREFIX` | When supplied, only matching names may change. Repeat for more prefixes. |
| `--demo` | Run `good` or `frozen-bug` without supplying files. |
| `--top-changes N` | Rank up to 100 changed elements. Zero disables coordinate output. |
| `--max-chunk ELEMENTS` | Set the positive block limit for real files. One complete row must fit. |
| `--summary` | Print a one-line verdict and counts. |
| `--json` | Print the full report. This is the default. |
| `--version` | Show the release version. |
| `-h, --help` | List options and usage. |

| Exit | Meaning |
|---|---|
| `0` | Control passed or the requested help or version was displayed. |
| `1` | A valid run produced findings. |
| `2` | Invalid arguments, data or input file. |

## Scope and limits

This compares local single-file checkpoints. It does not load model code, evaluate predictions or reconstruct sharded or quantized models. Unsupported dtypes, nonfinite values and overflow are reported explicitly.

[WeightDiff](https://github.com/kizuna-intelligence/weightdiff) · [SafeTensors](https://github.com/safetensors/safetensors)

## Development and verification

Use a fresh environment and a clean `dist/` directory. [CI](.github/workflows/ci.yml) covers Python 3.11 and 3.12 on Linux, Windows and macOS.

```bash
# Linux / Windows. See Quick start for macOS.
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m build
python tools/check_release.py --install
python -m unittest discover -s tests -v
```

The [release check](tools/check_release.py) runs the installed command from a temporary directory. To regenerate the original plot separately, install `matplotlib` and run `python assets/render_demo.py`. This writes `demo.png` and `fixture-chart.svg` under `assets/`.

[Changelog](CHANGELOG.md) · [GitHub Actions](https://github.com/llwwx/TensorDeltaCarto/actions/workflows/ci.yml)

## License

[0BSD](LICENSE)
