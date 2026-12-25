# TensorDeltaCarto

![Actual positive/negative fixture demo](assets/demo.png)

**Map exact checkpoint tensor changes and flag frozen-prefix violations.**

## Why
Fine-tuning a classifier or adapter should not unexpectedly modify the rest of a frozen model. Compare actual local SafeTensors values, not just parameter names and headers.

```sh
python tensordeltacarto.py --demo good
python tensordeltacarto.py --demo frozen-bug
python tensordeltacarto.py before.safetensors after.safetensors --protect backbone.
```
Compare local single-file SafeTensors on CPU using safe_open (no pickle). For shared same-shape/dtype floating tensors, measure changed elements, RMS delta, maximum absolute delta, relative L2. A protected prefix must exist in baseline and stay unchanged. Missing/added tensors, shape/dtype changes and nonfinite values are errors; unsupported non-floating tensors are flagged explicitly. Chunk along axis 0 with bounded row-size; this is a **local exact value audit**, not header-only or sampling. Does not evaluate model quality or support sharded/quantized encodings. Related [WeightDiff](https://github.com/kizuna-intelligence/weightdiff), [SafeTensors](https://github.com/safetensors/safetensors).

中文：比较两个权重文件中每个张量的真实数值变化，检查冻结 backbone 或其它指定前缀是否确实保持不变。无需 GPU、不载入模型架构、不执行 pickle。

## Development

Run `python -m unittest discover -s tests -v` from this directory. Install from this checkout with `python -m pip install .` to use `tensordeltacarto`. Not a published registry package. License: 0BSD.

## Release example

Actual CLI output is saved in `examples/safe-report.json` and `examples/broken-report.json`. The demos deliberately exercise positive and negative cases; these are synthetic fixtures, not performance benchmarks. Both exit codes are tested.

GitHub Actions builds the sdist and wheel on Linux, macOS and Windows (Python 3.11/3.12), installs the wheel and verifies the console entry point outside the source tree. Hosted CI has not run yet. For a local release check, use a fresh virtual environment: install `build`, run `python -m build`, then `python tools/check_release.py --install` and the tests from the repository root.

For CPU-only installations on Linux/Windows, install the official CPU PyTorch build first: `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch`, then install this checkout.

## v0.2.0 improvements

Adds strict optional --allow-change prefix whitelist and top-level per-group exact measured/changed counts, max delta and unmeasured tensor count. Unknown allowed prefixes fail closed. `python tensordeltacarto.py a.safetensors b.safetensors --allow-change head.`. 只允许声明模块发生变化，支持分组统计，不把未测量张量当作不变。

### Regenerate the demonstration graphic

`python -m pip install matplotlib` then `python assets/render_demo.py`. The included PNG and editable SVG come from the saved local fixture reports, not invented benchmarks.
