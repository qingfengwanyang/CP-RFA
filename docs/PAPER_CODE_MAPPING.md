# 论文—代码映射（初稿，服务器路径待 P0 确认）

本表把论文模块/公式/表格对应到最终 K1+V3 实现的候选文件与脚本。候选路径来自
此前服务器工作记录，正式发布前必须在校园网服务器用 `find`/`sha256sum` 逐项
确认后锁定。凡标 `[待确认]` 的内容不得在未核实前写进 RELEASE_MANIFEST。

## 3.1 方法模块

| 论文 | 候选实现文件/模块 | 状态 |
|---|---|---|
| 身份编码器 E_id（ArcFace, ℓ2） | SimSwap ArcFace checkpoint + 编码封装 | [待确认服务器路径] |
| HKDF-SHA256（c / K_AEAD） | 协议 key-derivation 模块（cprfa-k1-control-v1 / cprfa-k1-token-v1） | [待确认] |
| HSIO（4 轮置换/符号翻转） | `experiments/cprfa_k1v3/` 下 rule/HSIO 实现 | [待确认] |
| 固定规则表（65536 入口 / 61286 互异） | 固定规则表二进制 + `TABLE_AUTHORITY.json` | [待确认] |
| Mapper M（528→256→512, LeakyReLU 0.2, α） | 部署 Mapper checkpoint | [待确认] |
| 共享生成器 G（HyperSwap ONNX） | `hyperswap_1a_256.onnx` + 配置 | [待确认] |
| AnonBind（AES-256-GCM） | token 构造/解析模块 | [待确认] |
| Ed25519 签名绑定记录 B | binding 构造/验签模块 | [待确认] |
| Sidecar（64×64 残差 + 颜色统计 + 浅层统计） | Sidecar 构造与补偿模块 | [待确认] |

## 3.2 / 3.3 公式对应

| 公式/概念 | 候选位置 |
|---|---|
| (1) z_orig = E_id(I) | 特征提取入口 |
| (2) HKDF-Extract/Expand, c/K_AEAD | 密钥派生函数 |
| (3) Q_c, HSIO(z_orig; c) | HSIO 前向 |
| (4) z_swap = Normalize(z_enc + α tanh(MLP(...))) | Mapper |
| (5) I_anon = G(I, z_swap) | HyperSwap 前向 |
| (6)/(19) HSIO^{-1} / z_dec | HSIO 逆 |
| (7)/(20) I_rec0 | 初步恢复 |
| (8)/(9) Sidecar 构造 | Sidecar 构造 |
| (10)/(11) 载荷与令牌 | AnonBind |
| (12)/(13)/(14) 摘要集/绑定记录 | 绑定模块 |
| (15)–(18) 三重验证 | 恢复校验入口 |
| (24)–(29) 五损失与总损失 | SimSwap 训练脚本 |

## 表格对应

| 论文 | 结果来源 | 候选文件 |
|---|---|---|
| Table 1 匿名对比 | 四数据集共同成功子集 | `EXTERNAL_COMMON_SUBSET_TABLE.tex` / `common_subset_metrics.csv` |
| Table 2 跨识别器 | LFW 400 张 | `CPRFA_FINAL_TABLES.tex` + P1 跨识别器结果 |
| Table 3 恢复对比 | 四数据集共同子集 | `EXTERNAL_COMMON_SUBSET_TABLE.tex` |
| Table 4 安全 | 凭证验证测试 | `N10_SECURITY_EVIDENCE_MATRIX.csv` + `FINAL_SECURITY_AUDIT.md` |
| Table 5 消融 | 80 张推理期消融 | `N11_SIGNIFICANCE_TESTS.csv` / `P1_ABLATIONS.csv` |
| Table 6 存储 | 24 KiB 预算 | `N03_*.csv` / `P1_STORAGE_FAIRNESS.csv` |
| Table 7 效率 | 模块延迟 | `N08_*.csv` |

## 图对应

| 图 | 文件 |
|---|---|
| Fig. 1 总览 | `fig1.pdf`（最终版，替换旧图） |
| Fig. 2 HSIO 原理 | `fig2.pdf` |
| Fig. 3 匿名对比 | `final_experiment_delivery/fig3.pdf` |
| Fig. 4 恢复对比 | `final_experiment_delivery/fig4.pdf` |
| Fig. 5 Sidecar 网格 | `final_experiment_delivery/fig5.pdf` |
| Fig. 6 匿名—恢复权衡 | `final_experiment_delivery/fig6.pdf` |

> 注意：Fig. 3/4 中 LFW 与 CelebA-HQ 为作者从质量筛选候选池选定的示例
> （LFW-09、CELEBA-10），CASIA/FFHQ 为近中位数 CP-RFA 恢复 PSNR 示例；
> 详见 `../final_experiment_delivery/FIGURE_FINAL_MANIFEST.md`。

## 待补

- 服务器上每个模块的最终真实路径与 SHA-256（P0 后填入）。
- 训练脚本实际文件（P4 后填入）。
- Demo/CLI 实际入口（P3 后填入）。
