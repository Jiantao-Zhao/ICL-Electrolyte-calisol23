# 让一个推理大模型当电解质实验员：我们花一天踩了哪些坑、得到了哪些 Insight

> 一份关于"让 frozen LLM 通过 in-context learning 预测锂电池电解质离子电导率"的探索笔记。包含三个意外发现、一个 87× 的误差降幅、一个看起来很美但在更大样本上崩盘的"便宜 σ 代理"，以及一些不太成功的尝试。代码和数据都开源了：[GitHub](#) ｜ 数据集 [CALiSol-23](https://doi.org/10.1038/s41597-024-03575-8) ｜ 灵感论文 [BO-ICL (Ramos et al. 2026)](https://doi.org/10.1021/acscentsci.5c02418)。

---

## 一、为什么折腾这个

最近 White 实验室那篇 **"Bayesian Optimization of Catalysis with In-Context Learning"**（ACS Cent. Sci. 2026）很有意思——他们直接把催化剂筛选问题用自然语言写成 prompt，喂给 GPT-4o / Gemini，让 frozen LLM 当 surrogate 模型来跑 BO。**完全不训练**，只靠 in-context learning 拿不确定性，居然能和 GPR、KRR 这些经典方法打得有来有回。

我们手头正好有一个化学结构上更复杂的测试场景：**锂电池电解质的离子电导率预测**。CALiSol-23 数据集（Sci. Data 2024，CC BY）有 13,270 行清洗后的数据，每条记录一个配方（盐、溶剂、浓度、温度）和它的电导率 σ（mS/cm）。它有几个特点：

- **强混合体系**：73% 是双溶剂，10% 是三/四溶剂——比单溶剂催化剂复杂
- **温度跨度大**：194–477 K，跨 280 K
- **电导率跨 4 个数量级**：0.001–38 mS/cm

天然适合验证一个问题：**LLM 在做这种"多变量、跨数量级、非线性"的物理回归时，到底有几斤几两？**

模型选了 DeepSeek 家最新的 **deepseek-v4-flash**——一个 reasoning model，价格还很便宜。然后我们就开始踩坑了。

---

## 二、第一个坑：reasoning model 不是普通 LLM，token 预算少一个数量级直接炸

照着 BO-ICL 论文的 reference 代码写完第一版，跑了一下：**预测全部为空**。

排查后才反应过来——`deepseek-v4-flash` 是一个"会想"的模型，它在给出最终答案前会先生成一段隐式的 `reasoning_content`（思维链），**这段内容和最终答案共享同一个 `max_tokens` 预算**。我们逐档加大预算测试，发现要到 **32768 tokens 才能稳定达到 100% parse rate**：模型为了预测一个数字平均要写 5,000–18,000 个 completion token 在做物理推理（比如拿到 8 个邻居样本后自动写 Arrhenius 方程、拟合 Ea、外推到目标温度），budget 太小思维链就在中途被截断、吐空字符串。

**这是给所有用 reasoning model 做工程的人的提醒：默认 token 预算要按"几万"起步，不是几十几百。**

---

## 三、第一组结果：ICL 比 KNN 强 65%（在最佳设置下）

环境调好后，我们做了三组对照（同样 50 个 test point，n_shot=8，T=0）：

| 策略 | MAE (mS/cm) | RMSE | log-MAE | R² |
|---|---|---|---|---|
| KNN baseline (k=5) | 0.542 | 1.171 | 0.081 | 0.866 |
| **ICL + similarity selector** | **0.184** | **0.767** | **0.016** | **0.942** |
| ICL + random selector（消融）| 1.504 | 2.286 | 0.237 | 0.489 |

**第一行（KNN）和第二行（ICL similarity）的对比**：完全相同的 8 个邻居（用 KNN 选的），区别只在于把这 8 个邻居"喂给传统 KNN 取加权平均"，还是"喂给 LLM 让它自由发挥"。结果 LLM 把 MAE 干掉了 65%，R² 从 0.87 提到 0.95。

挑一个 trace 看 LLM 实际在干什么——这是一个温度外推的 case：

```
Query: 0.76 mol/kg LiBF4 at 243.2 K
邻居数据中有 (1.30 mol/kg, 253.2 K, σ=1.25) 和 (1.30, 263.1, σ=2.14)

模型的思维链:
"compute log10(σ) vs 1/T:
  T1=253.2, log σ=0.098
  T2=263.1, log σ=0.331
  Δlog σ / Δ(1/T) = 0.232 / (-0.000148) = -1576  (Arrhenius slope)
  At T=243.2 (1/T=0.004112): log σ = 0.098 + (-1576)*(0.004112-0.003949)
                                   = -0.159
  So σ ≈ 10^(-0.159) = 0.694 mS/cm"
预测: 0.694    真实: 0.726    误差: 4%
```

**这是 KNN 做不到的事情**——KNN 只能在邻居 σ 值之间做距离加权平均，不会做温度的物理外推。LLM 在 prompt 里**临时拟合了一个 Arrhenius 模型**再用。

---

## 四、把 selector 换成随机后，ICL 比 KNN 还烂

第三行 random ablation 才是真正有意思的——我们把"选 8 个最近邻"换成"从训练集里随机抽 8 个"，其它一切不变。

R² 从 **0.948 直接掉到 0.489**，比 KNN baseline 的 0.866 还低一截。

这说明什么？**LLM 在这个任务上的智商，很大一部分来自"被喂了相关数据"，而不是"它本身懂电化学"。** 把 retrieval 换成噪声，模型就崩了。

更细微一点的观察：

- **Random 也跑得更慢**：平均 191s/call vs similarity 的 87s（慢 2.2 倍）
- **Reasoning 长度暴涨 3 倍**（14-18k 字符 → 40-55k 字符）

所以模型在"挣扎"——它知道这些示例不够好，于是想得更久，但即便如此还是预测不准。

这把 ICL 这件事重新框定成了：

> **ICL = "检索 + 上下文回归"**
> 
> retrieval（KNN 选邻居）做的是"相似度分析"，本质就是聚类。
> inference（LLM 在邻居上现场拟合 Arrhenius/VTF/线性插值）做的是"on-the-fly 参数化回归"。

两个步骤都重要，但 retrieval 是更稀缺的资源——好的 retriever 是上限。

---

## 五、可解释性可以从思维链里挖出来

既然 reasoning_content 是模型免费送的，**为什么不把它当数据看？**

我们对 20 条 trace 做了模式频次统计（regex 抽取，简单粗暴）：

| 模式类型 | 出现率 | 平均提及次数/trace |
|---|---|---|
| 显式方程（= ..., 10^x, exp(...))| 85% | **149** |
| Arrhenius 拟合 | **80%** | **27** |
| Self-correction（"wait, actually"）| 95% | 19 |
| 线性插值 | 85% | 10 |
| Cross-check | 95% | 5 |
| **VTF (Arrhenius 的备选)** | 40% | 1.5 |
| 不确定性表态 | 40% | 0.6 |
| 离子配对物理 | 30% | 0.6 |

**中位 trace 里有 149 个方程、19 次自我纠错。** 这不是"模式匹配吐答案"，是认真在算。

更有趣的是把这些模式和**误差大小**做相关性分析：

| 模式 | 用了时误差 | 不用时误差 | Δ |
|---|---|---|---|
| 🟢 温度区间分析 | 0.085 | 0.216 | **−0.132** |
| 🟢 黏度物理 | 0.128 | 0.185 | −0.057 |
| 🔴 VTF 备选 | 0.304 | 0.081 | **+0.223** |
| 🔴 不确定性表态 | 0.330 | 0.064 | **+0.266** |
| 🔴 离子配对物理 | 0.393 | 0.075 | **+0.318** |

读出几个有意思的事：

- **"分温度区间讨论"和"想到黏度"是好信号**：模型做对的物理 → 预测更准
- **VTF / 离子配对 / 不确定语 是挣扎信号**：当 Arrhenius 不够用时模型才会搬这些出来，而搬出来的时候大概率已经走偏了
- **推理长度 > 33k 字符 时，平均误差暴涨 5–8 倍**：写得越长 ≠ 想得越好，反而是"啃硬骨头"的信号

这意味着**单次 LLM 调用就能给出一个"内置"的 uncertainty 信号**，理论上可以替代 BO-ICL 论文里"sample 10 次取 std"的昂贵做法。我们后面再说为什么这个想法部分破产。

---

## 六、一个 prompt 实验：误差 1.82 → 0.021，降了 87 倍

挑一个最差的 trace 看看模型怎么走偏的：

**Query**: LiBF4 in PC(70%)/DEC(30%), 0.76 mol/kg, 282.9 K  
**真实电导率**: 2.41 mS/cm  
**模型预测**: 0.595 mS/cm（错了 4 倍）

8 个邻居里有 6 个集中在 σ ≈ 2.4，但有 **2 个明显的离群点**（σ=0.37 和 σ=0.64）——很可能是测量错误。模型在思维链里**主动识别出了这一点**：

> "Could it be that the 0.77 measurement at 282.9 is actually a different temperature? **Or perhaps an experimental error?**"

但接下来它**还是用了离群点做线性插值**：

> "Slope from (0.68, 2.50) to (0.77, 0.37) = −23.7. At x=0.76: 0.61. I'll output 0.595."

**模型有诊断能力，但缺少授权来行动**。这是 prompt engineering 里很经典的 "permission unlock" 模式。

我们在 system prompt 里加了一句：

```
Some measurements may be experimental outliers inconsistent with the surrounding
cluster of values. If you identify such an outlier, you may exclude it from
your interpolation and base your prediction on the consistent points.
```

**结果**：

| | Header v1（原版） | Header v2（加了一句允许）| 变化 |
|---|---|---|---|
| 预测值 | 0.595 mS/cm | **2.435** mS/cm | |
| **abs_err** | **1.819** | **0.021** | **↓ 87×** |
| Reasoning 字符数 | 45,248 | 7,251 | ↓ 6× |
| Wall time | 150s | 36s | ↓ 4× |

修复后的 trace 是这样的：

> "the 0.3714 at 282.9 K is likely an outlier. Also the 0.6429 at 292.6 K... appears to be outliers."
> "So we should **exclude the outliers**. The consistent points are: (0.67, 2.4714), (0.68, 2.5049), (0.87, 2.3429), (0.88, 2.3839)."
> "Predicting 2.435."

**误差降 87 倍，token 成本同时降 6 倍**——这是我做实验以来见过 ROI 最离谱的 prompt 改动之一。Bonus：这个能力还可以反过来用作 dataset cleaning——让 LLM 自动标出哪些数据点可能是实验错误。

---

## 七、然后是失败的部分：σ-proxy 在 n=20 上 work，n=50 上崩

第六节那个发现给了我们信心：能不能把"模型自己的不确定性"做成一个便宜的数值代理 σ_proxy，用作 BO 里 UCB 采集函数的σ？

**第一次尝试 (n=20, similarity selector)**：用 6 个 trace 特征（doubt_data、monotone_check、arrhenius、outlier_word、has_uncertainty、exclude_data）做 rank-ensemble。

结果：**Spearman ρ = +0.603, p=0.005**。统计显著，能在 idx=9（最差样本）上把它排到 2/20。

兴冲冲扩到 **n=50** 重验。结果：

**Spearman ρ = +0.154, p=0.285**。

完全没意义。

诊断后明白了原因：**两个数据集的"最差样本"是完全不同的失败模式**。

| | n=20 worst | n=50 worst |
|---|---|---|
| true_k | 2.41 | 13.97 |
| pred_k | 0.595 | 8.71 |
| abs_err | 1.82 | **5.25** |
| 失败模式 | **outlier-induced**（邻居含离群点）| **extrapolation 不足**（高电导率被严重 under-predict）|

我们之前精心构造的 "data suspicion" 特征**专门抓 outlier 模式**——在 n=20 的 idx=9 上完美工作，但在 n=50 里那个"高电导率 under-prediction"上**完全无信号**。

更糟糕的是，n=50 数据里 49/50 样本的 abs_err < 1.2，**1 个 outlier 占了几乎全部信号**。proxy 没排上它，ρ 就崩。

**这是 small-n 实验最经典的陷阱**：n=20 的 ρ=0.603 多半是 6 个特征 × 20 个点的 fluke。**统计显著 ≠ 真信号**，尤其是当 sample size 很小、自由度很多时。

---

## 八、一些更老实的反思

跑完这一系列实验，沉淀几个不太成熟的想法：

### 1. Reasoning model 改变了 prompt engineering 的成本结构

传统 LLM 的成本几乎只在输入 prompt 上（10× cheaper to read than generate）。Reasoning model 把成本搬到了输出端——5-18k tokens of reasoning per call 是正常水平。这意味着：

- **Few-shot 数量可以慷慨**：8-shot 跟 16-shot 价格差很小
- **Prompt 长度反而成了次要因素**
- **预算都花在让模型"想"上**

如果你的产品/项目还在按"输入 token 数"做预算估算，需要改一下了。

### 2. "聪明的 LLM" 这个叙事被过度放大了

我们在做这个项目之前，总觉得 ICL 的核心魔法是 LLM 内部的某种推理能力。Random selector 的消融结果（R² 0.94 → 0.49）让我们重新认知：

> **绝大部分性能来自 retrieval。LLM 只是在被精挑细选的 8 个邻居上做一个上下文回归。**

如果你想优化 ICL 系统，**先去优化 retriever，别先去优化 prompt 或换更大的模型**。换更好的 selector 的边际收益往往远超换更聪明的模型。

### 3. "授权"是 prompt engineering 里被严重低估的工具

Header v2 的成功（误差降 87×）是因为模型本来就有判断离群点的能力，**只是它默认假设 in-context 数据全部可信**。一句话授权就解锁了。

类似的潜在 unlock 方向：
- "You may simplify the formula if not all features are relevant"
- "You may indicate when the data does not support a confident prediction"
- "You may use units other than mS/cm if more natural for the calculation"

这种"明确给模型某项行为的许可"的写法，比传统的"步骤式 prompt"信息密度高很多。

### 4. 思维链是数据，但是脆弱的数据

reasoning_content 当成可分析的"模型自我描述"非常诱人——免费、信号丰富。但脆弱性来自两点：

- **Regex 是非常初级的特征工程**：模型换个表达方式就抓不到
- **CoT 不一定忠实**：已有工作表明 chain-of-thought 可以是事后合理化而非真实计算路径（见参考文献 [3, 4]）

要用思维链当 quantitative 信号，**至少要做以下两件事**：换个便宜的 LLM 给每条 trace 自动打结构化标签（脱离 regex 脆弱性）；在大样本上验证（不是 n=20，而是 n>=100），避免小样本 fluke。

### 5. CALiSol-23 这个数据集对 BO 任务来说"太密"了

我们后面试搭了 BO 的 scaffolding。结果发现 **KNN 在标准 random holdout 上 AUDC = 1.0 满分**——因为 13k 行的训练数据 cover 得太密，holdout 里每个 candidate 都有几乎一模一样的近邻。这种情况下 ICL 没空间证明自己。

要让 BO 比较有意义，需要**人为构造难场景**（比如把最高 30% 电导率的样本全抽到 holdout 让 context 只有低中段数据），让任务真的变成 "extrapolation discovery" 而不是"interpolation lookup"。

---

## 九、留给后续的坑（开源在 [README](#)）

我们没做完的事，按值钱程度排：

1. **Cheap σ-proxy 的二次尝试**：加 neighbor-statistics 特征（邻居 k 值的方差、最远邻居距离等），可能能补上"extrapolation 不足"这个失败模式
2. **正经 BO virtual screening**：在 top-quantile holdout 设置下对比 BO-ICL vs BO-KNN，哪个更快找到高电导率配方
3. **改进 selector**：把 SMILES 通过 RDKit 或 ChemBERTa embed 进 retrieval 空间，看跨 solvent 类比能力能否提升
4. **Header v2 的全集验证**：那个 87× 改进只在一个 case 上验证，需要在全部 50 个样本上跑一遍看整体 R² 能否再推高

代码全部在 GitHub 上（链接见文末），包括：

- `icl_experiment.py` — 主实验脚本（含 reasoning trace 保存）
- `analyze_traces.py` — regex 模式挖掘器
- `fit_uncertainty_proxy.py` — σ-proxy 拟合 + LOO CV
- `bo_loop.py` — BO scaffolding（baselines 已就绪，ICL strategy 留作 stub）
- 所有 trace JSONL（约 1MB，含完整思维链）

如果你想复现，注意 deepseek-v4-flash 是 reasoning model，**`max_tokens` 至少 16k**，否则 parse rate 是 0。

---

## 写在最后

这个项目从想法到这篇文章，时间不到一天，主要动手的不是我而是 Claude Code（一个能写代码、跑实验、读结果、决定下一步的 agentic AI）——我大部分时间在跟它对话决定方向、看它跑实验、读它给我的结论、然后决定下一步。

**这种"和 AI 一起做研究"的工作流是真的能工作的**——尤其在涉及大量"重复结构化任务"（跑实验、解析 trace、写 boilerplate）的科研场景。我没有自己写过这套代码的任何一行，但每个设计决策（要不要加 max_tokens、要不要 patch failed samples、要不要做 ablation、要不要追 BO）都是我和它讨论后决定的。

**人的角色变成了"提问 + 判断"，AI 的角色是"执行 + 报告"。** 这个分工对科研工作的价值我还在体会。但 at least 这一天里，我们一起得到了几个我自己单独做不可能在一天内拿到的发现。

希望这篇文章对正在做 ICL / LLM-for-science / BO 的同行有一点参考价值。如果你也在踩类似的坑，欢迎留言交流。

---

**致谢**

代码部分由 Claude Code 协助完成；数据由 CALiSol-23 项目以 CC BY 4.0 授权公开；推理调用通过 DeepSeek API 完成（整个项目 API 花费 < 5 美元）。

**参考文献**

[1] Ramos, M. C.; Michtavy, S. S.; White, A. D.; Porosoff, M. D. *Bayesian Optimization of Catalysis with In-Context Learning*. ACS Central Science (2026). DOI: [10.1021/acscentsci.5c02418](https://doi.org/10.1021/acscentsci.5c02418). 代码: https://github.com/ur-whitelab/BO-ICL

[2] *CALiSol-23: Experimental electrolyte conductivity data for various Li-salts and solvent combinations*. Scientific Data (2024). DOI: [10.1038/s41597-024-03575-8](https://doi.org/10.1038/s41597-024-03575-8). License: CC BY 4.0.

[3] Lanham, T.; Chen, A.; Radhakrishnan, A.; et al. *Measuring Faithfulness in Chain-of-Thought Reasoning*. arXiv:2307.13702 (2023). https://arxiv.org/abs/2307.13702

[4] Turpin, M.; Michael, J.; Perez, E.; Bowman, S. R. *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting*. NeurIPS (2023). arXiv:2305.04388. https://arxiv.org/abs/2305.04388

**License**: 代码 MIT，数据 CC BY 4.0（沿用上游）。  
**仓库**: https://github.com/[your-username]/ICL-Electrolyte

----

*如果这篇文章对你有用，欢迎点赞 / 收藏 / 转发给在做类似方向的朋友。我会把后续的 BO 实验和 σ-proxy 第二次尝试的结果也发在这里。*
