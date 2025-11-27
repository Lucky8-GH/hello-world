# 多分布拟合与 AD/P 值计算

本仓库提供了一个基于 `scipy.stats` 的多分布拟合工具，可对同一组数据一次性拟合多种常见分布，计算 Anderson–Darling (AD) 统计量以及对应的 p 值，方便对拟合效果进行对比。

## 功能特性

- ✅ 支持 14 种连续分布（正态、对数正态、指数、Weibull、极值、Gamma、Logistic、对数 Logistic 等），同时覆盖 2/3 参数变体。
- ✅ 统一的结果结构，每个分布都会输出：参数（名称自适配）、AD 值以及 p 值。
- ✅ 使用 `scipy.stats` 的 `fit` API 进行参数估计，不做手写推导。
- ✅ 通过 `scipy.stats.anderson_ksamp` 计算 AD 统计量及 p 值，直接利用库函数结果。
- ✅ 可选的 pandas DataFrame 输出，便于排序与展示（需要自行安装 `pandas`）。
- ✅ 内置 Weibull 概率图绘制辅助函数，便于可视化拟合效果（需要安装 `matplotlib`）。

## 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> 如果需要使用 `DistributionFitter.fit_as_dataframe` 或 `plot_weibull_probability`，请另外安装 `pandas` 和 `matplotlib`。

## 快速上手

```python
from multi_distribution_fit import DistributionFitter, plot_weibull_probability

sample = [12.3, 13.8, 11.6, 14.9, 12.8, 13.1, 12.0, 13.4, 12.9, 14.2]

fitter = DistributionFitter()
results = fitter.fit(sample, random_state=42)

for item in results:
    print(item.as_dict())

# 如需 DataFrame 格式（需安装 pandas）
df = fitter.fit_as_dataframe(sample)
print(df.head())

# 绘制 Weibull 概率图（需安装 matplotlib）
plot_weibull_probability(sample)
```

### 结果说明

- `distribution`：分布名称（中文描述）。
- `parameters`：每个分布专属的参数名称和值，例如：
  - 正态分布输出均值/标准差。
  - 指数分布输出尺度（及可选的位移）。
  - Weibull/Gamma/Logistic 等根据 2 参数或 3 参数版本输出形状/尺度/位置/阈值。
- `ad_statistic`：由 `anderson_ksamp` 返回的 AD 统计量。
- `p_value`：显著性水平对应的 p 值，范围在 0–1。
- `error`：可选字段，仅在某个分布拟合失败时出现，包含异常描述。

## 扩展配置

`DistributionFitter` 可接收自定义的 `DistributionConfig` 列表，从而扩展或精简分布集合；也可以通过 `synthetic_sample_multiplier` 参数控制 AD 检验时模拟样本的规模。

---

如需进一步扩展（新增分布、接入可视化报表等），只需按照现有 `DistributionConfig` 的模式新增配置即可。
