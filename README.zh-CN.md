<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong> · <a href="examples/">示例</a> · <a href="tests/">测试</a></p>

<p align="center"><img src="assets/banner.zh-CN.svg" alt="凸起的单元格标出主干权重坐标 (1, 1) 处的变化。" width="960"></p>

<h1 align="center">TensorDeltaCarto</h1>

<p align="center"><strong>把权重快照的差异定位到具体层、行和列。</strong></p>

**一分钟检查权重** · 装好 CPU PyTorch、NumPy 与 SafeTensors 后，复现一次误改冻结参数的分类头更新。下面的命令选取变化最大的两个坐标。

```bash
python tensordeltacarto.py --demo frozen-bug --top-changes 2 --summary
```

```text
REVIEW  tensors=2  changes=2  issues=2  peak=backbone.weight[1,1]  abs=0.5
```

退出码为 `1`。`[1, 1]` 位置的权重从 `5.0` 变为 `5.5`。排名只覆盖完成测量的浮点张量。

<p align="center"><img src="assets/badges.zh-CN.svg" alt="Python 3.10+ · 运行依赖 3 · 版本 0.2.1 · Ruff 0.17.8 · 许可 0BSD" width="531"></p>

[快速开始](#快速开始) · [集成方式](#集成方式) · [输入与输出](#输入与输出) · [命令行参考](#命令行参考) · [适用范围与限制](#适用范围与限制) · [开发与验证](#开发与验证)

## 为什么使用 TensorDeltaCarto

两个权重文件的张量名称和维度完全相同。反例给主干的 12 个值之一增加 `0.5`，分类头另有一次允许的 `0.25` 更新。报告分别列出这两处变化。

- 本应冻结的主干仍有一个元素发生变化。
- 保护前缀拼错，未覆盖任何基线张量。
- 数据类型变化，无法直接逐元素比较。

![主干权重从 5.0 变至 5.5，分类头权重从 1.0 变至 1.25。](assets/concept.zh-CN.svg)

## 快速开始

在仓库根目录运行，使用 Python 3.10+ · `torch>=2.5`, `safetensors>=0.4`, `numpy>=1.24`。

Linux 和 Windows 请先安装 CI 使用的 CPU 构建。macOS 使用 `python -m pip install torch==2.5.1`。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
```

```bash
python -m pip install .
tensordeltacarto --demo good --summary
python -m tensordeltacarto --demo good --json
```

下面直接运行源码中的反例，预期退出码为 `1`。去掉 `--summary` 即可获得完整 JSON 报告。

```bash
python tensordeltacarto.py --demo frozen-bug --summary
```

![第三次比对在复核摘要里显示了最大变化坐标。](assets/demo.zh-CN.svg)

[通过报告](examples/safe-report.json) · [失败报告](examples/broken-report.json) · [原始图表](assets/demo.png)。对照案例使用合成数据。

## 集成方式

沿第 0 轴分块扫描对齐的浮点张量，计数不相等的元素，以 float64 累积差值平方，报告最大绝对差、均方根差与相对 L2。按键名首个点前的部分分组，保护规则与允许规则独立生效。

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

检查自己的权重时运行 `tensordeltacarto before.safetensors after.safetensors --protect backbone. --allow-change head.`。前缀按字面匹配。

安装后运行内置对照。接入自己的业务时，请在项目测试里断言 API 返回结果。

```yaml
- name: Check TensorDeltaCarto control
  run: python -m tensordeltacarto --demo good --summary
```

### 查看具体坐标

给 `compare` 传入 `top_changes=10` 或使用 `--top-changes 10`。JSON 增加一份全局列表，先按绝对偏差从大到小排序，再按张量名和行优先坐标排序。每项包含 `before`、`after` 和从零开始的 `index`，标量的坐标为空列表。摘要只显示最大变化。分块大小不影响并列顺序。若后续块无效，整个张量此前的候选都会撤销。开启此选项后输出包含模型权重值，应按模型数据保管。

## 输入与输出

| 字段 | 约束与含义 |
|---|---|
| `before, after` | 两个本地 SafeTensors 文件。新增、缺失和形状改变的张量都会产生问题记录。 |
| `max_chunk` | API 按元素数设置上限，默认 262144。第 0 轴的一整行必须放得下。 |
| `tensors` | 测量 F16、F32、F64 和 BF16。基线范数为零时 `relative_l2` 为 null。 |
| `groups, issues` | 汇总分别记录已测元素和未测张量。策略前缀在基线中找不到匹配项也会失败。 |

失败报告中 `issues` 的第一项

```json
{
  "tensor": "backbone.weight",
  "type": "protected_changed"
}
```

## 命令行参考

| 参数 | 作用 |
|---|---|
| `before after` | 同时给出基线和候选文件路径。 |
| `--protect PREFIX` | 可重复指定必须保持不变的前缀。 |
| `--allow-change PREFIX` | 提供后仅允许匹配名称变化，可重复使用。 |
| `--demo` | 选择 `good` 或 `frozen-bug`，无需提供文件。 |
| `--top-changes N` | 列出变化最大的至多 100 个元素，设为零关闭。 |
| `--max-chunk ELEMENTS` | 指定实际文件分块的元素数上限，必须为正且能容纳完整一行。 |
| `--summary` | 输出一行结论和统计量。 |
| `--json` | 输出完整报告，默认采用此格式。 |
| `--version` | 显示版本号。 |
| `-h, --help` | 查看参数和用法。 |

| 退出码 | 含义 |
|---|---|
| `0` | 检查通过，或成功显示帮助、版本。 |
| `1` | 运行完成并发现问题。 |
| `2` | 参数、数据或输入文件无效。 |

## 适用范围与限制

适用于本地单文件权重。不加载模型代码、不评估预测，也不重组分片或量化模型。未支持的数据类型、非有限数和溢出会单独列出。

[WeightDiff](https://github.com/kizuna-intelligence/weightdiff) · [SafeTensors](https://github.com/safetensors/safetensors)

## 开发与验证

请在独立环境中运行，并确保 `dist/` 为空。[CI](.github/workflows/ci.yml) 覆盖 Linux、Windows 和 macOS 上的 Python 3.11、3.12。

```bash
# Linux / Windows，macOS 见快速开始。
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install build "ruff==0.17.8"
ruff check .
ruff format --check .
python -m build
python tools/check_release.py --install
python -m unittest discover -s tests -v
```

[发布检查](tools/check_release.py) 会在临时目录中调用安装后的命令。若要单独重新生成原始图表，安装 `matplotlib` 后运行 `python assets/render_demo.py`，结果为 `assets/` 下的 `demo.png` 与 `fixture-chart.svg`。

[变更记录](CHANGELOG.md) · [GitHub Actions](https://github.com/llwwx/TensorDeltaCarto/actions/workflows/ci.yml)

## 许可证

[0BSD](LICENSE)
