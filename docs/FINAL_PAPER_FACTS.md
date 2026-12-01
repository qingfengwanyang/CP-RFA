# 最终论文定稿事实（供 README / 文档 / 映射使用）

来源：`CP_RFA_Multimedia_System (7).pdf`（2026-12-01），全文已提取到
`../FINAL_PAPER_TEXT.txt`。以下只记录定稿内容，不改写、不推断。

## 标题与作者

- 标题：**CP-RFA: Chaos-driven key-controlled reversible face anonymization**
  （不再使用 Password-controlled）
- 作者：Chen Yang, Rong Chen*, Shuyuan Lin, Gencheng Wang, Zhangyang Cong
- 通讯作者：Rong Chen，cr2008@xzmu.edu.cn
- 单位：西藏民族大学 网络空间安全学院；暨南大学
- 资助：西藏自治区科技计划 XZ202601ZR0013

## 摘要（定稿英文，可直接用于 README Abstract）

With the widespread use of social media, protecting facial privacy has become
increasingly important. Reversible face anonymization aims to conceal identity
in publicly released facial images while enabling authorized recovery. However,
existing methods still face challenges in suppressing residual identity
information, establishing secure binding between recovery credentials and
anonymized images, and balancing identity concealment with recovery fidelity.
To address these challenges, we propose CP-RFA, a chaos-driven key-controlled
framework for reversible face anonymization. Specifically, a hypersphere
signed-permutation identity operator (HSIO) employs rules derived from a
logistic chaotic map to perform norm-preserving and analytically reversible
transformations of facial identity features. A key-conditioned mapper further
adjusts the transformed features to guide anonymized face generation. During
authorized recovery, the mapper is bypassed, and the original identity features
are recovered up to quantization error through analytical inversion of HSIO. A
shared generator produces an initial reconstruction, which is further refined
using Sidecar residual information. Furthermore, AnonBind protects recovery
information through authenticated encryption, while an independent digitally
signed binding mechanism rejects mismatched image–token pairs before recovery.
Experiments on 400 facial images from 200 identities in LFW show that CP-RFA
achieves mean ArcFace cosine similarities of 0.1468 and 0.9522 for anonymization
and recovery, respectively, with a recovery PSNR of 39.25 dB and SSIM of 0.9751.

- Keywords：Reversible Face Anonymization, Chaotic Mapping, Hypersphere Signed
  Permutation, Authenticated Recovery

## 协议（定稿）

### 匿名化流程（5 步）

1. 身份特征提取：冻结身份编码器 E_id，`z_orig = E_id(I) ∈ S^511`，ℓ2 归一化。
2. 密钥派生与身份变换：每个注册生成 128-bit 随机 salt s；
   HKDF-SHA256 派生 16-bit 控制码 c 与独立 256-bit 认证加密密钥 K_AEAD。
   - context 标签：`cprfa-k1-control-v1`、`cprfa-k1-token-v1`。
   - c 仅作为变换规则索引，不是加密密钥。
3. 键控映射与生成：Mapper M（528→256→512，LeakyReLU 负斜率 0.2），
   输入 `[z_enc | p(c)]`，p(c)∈{−1,+1}^16；`z_swap = Normalize(z_enc + α tanh(MLP(...)))`；
   共享生成器 G 用原图作图像条件、z_swap 作身份条件生成 I_anon。
   - 部署生成器为预训练 HyperSwap（ONNX）。
4. 恢复令牌构造（AnonBind）：
   - 注册阶段用 HSIO 解析逆变换恢复 z_enc→z_orig，得到 I_rec0；
   - 残差 Δ=I−I_rec0 下采样到 64×64、量化为 int8；
   - Sidecar 包 Ω={Δ↓64, θ_rgb(I), Γ_feat(I)}（浅层 896 维统计仅序列化、恢复不使用）；
   - 身份特征 Q16 量化为 int16，D=Serialize(Q16(z_enc), Ω)；
   - AES-256-GCM（新鲜 nonce，AAD 含协议版本与凭证 ID）：
     `(C,τ)=GCM.Enc(K_AEAD, n, D, A)`；`T=Pack(s, n, A, C, τ)`。
5. 签名绑定记录构造：Ed25519 独立密钥对 (sk_B, pk_B)；
   注册匿名图像各版本 SHA-256 摘要集合 H_B，与凭证 ID、协议/有效期元数据
   一起序列化为 D_B 并签名 σ_B；`B=Pack(D_B, σ_B)`。
   - 私钥与主密钥都不进入 B。

### 恢复流程（3 步，三重验证）

1. 凭证验证与载荷释放（逻辑 AND，非强制顺序，不重复解密）：
   - Image binding：验签 + 元数据/有效期/撤销检查 + 匿名图像规范像素 SHA-256 ∈ H_B；
   - Token authentication：HKDF 复现 K_AEAD，AES-256-GCM 认证解密，D′=⊥ 判定；
   - Token ID matching：IDs(T) == IDs(D_B)。
   - 全部通过才释放 D′；任一失败在 HSIO 逆变换与生成器推理之前终止。
2. 身份反量化 + HSIO 解析逆变换：z_dec=Q_c^T ẑ_enc≈z_orig（绕过 Mapper）；
   G(I_anon, z_dec) 生成初始恢复 I_rec0。
3. Sidecar 补偿：残差反量化、双线性上采样、逐像素相加 + 自适应实例归一化
   颜色调整（blend 0.35），得到最终 I_rec。

## HSIO（定稿）

- 4 轮交替坐标置换 P 与符号翻转 S：`Q_c = S^(3) P^(2) S^(1) P^(0)`。
- 控制码 c 投影到 64 维种子 ξ_c，每轮 logistic map（μ=4）生成 1024 样本，
  分成交互置换序列 u 与符号序列 v；偶数轮置换、奇数轮符号翻转。
- 固定规则表覆盖全部 2^16 个控制码；实际得到 **61,286** 条互异复合规则，
  表为固定公开系统参数，约 **96 MiB** 共享存储（不计入单张凭证）。
- Q_c 正交，保范数，解析逆为转置。
- HSIO 是「控制相关可逆身份变换机制」，**不是密码学原语**；
  恢复信息的机密性/完整性由 AES-256-GCM 单独提供。

## 训练（定稿，SimSwap 可微主干）

- 主干：预训练 SimSwap 生成器 G_tr；优化 Mapper 与 G_tr 最后三个 bottleneck 块；
  身份编码器、HSIO 参数、其余生成器参数冻结。
- 训练控制向量从 {−0.5,+0.5}^16 采样；部署控制向量 {−1,+1}^16。
- 五项损失权重：λ_tow=4, λ_away=6, λ_div=8, λ_rec-id=6, λ_rec-l1=2；
  多样性 margin m=0.35。
- Adam (β1,β2)=(0.5,0.999)；batch size=4；Mapper LR=2e-4；生成器 LR=5e-5；
  3 个 epoch，每 epoch 至多 1500 步；梯度裁剪阈值 5。
- Mapper 偏置尺度 α 初始 0.15，部署 checkpoint 约 0.3283。
- 部署冻结 Mapper + HyperSwap；不迁移微调的 SimSwap 生成器权重到 HyperSwap。
- 历史训练种子投影与部署规则表无确切对应关系（论文已如实说明）。

## 实验与主结果（定稿）

- 数据：CASIA-WebFace 训练划分训练 Mapper；评测 CASIA/LFW/CelebA-HQ/FFHQ。
  LFW 400 张/200 身份（每人 2 张）；其余各 1000 张固定名单；
  80 张 LFW/40 身份子集用于消融、Sidecar 与存储比较。
- 完成数：CASIA 996 / LFW 400 / CelebA-HQ 916 / FFHQ 852；失败保留分母、不填 0。
- 共同成功子集：CASIA 921 / LFW 390 / CelebA-HQ 896 / FFHQ 838。

### LFW 主结果（身份级均值，200 身份）

- Anon ArcFace ID：0.1468
- Recovery ArcFace ID：0.9522
- Recovery PSNR：39.25 dB
- Recovery SSIM：0.9751
- 初始恢复 PSNR：29.06 dB；完整恢复相对初始的配对增益 10.18 dB（Holm 显著）
- 完整恢复 PSNR 身份级 95% bootstrap 区间 [39.03, 39.47]

### 跨识别器（Table 2，LFW 200 身份/400 张）

| 识别器 | Anon ID↓ | Rec ID↑ | Anon Rank-1↓ | Rec Rank-1↑ |
|---|---:|---:|---:|---:|
| ArcFace | 0.1468 | 0.9522 | 0.035 | 0.930 |
| FaceNet | 0.2378 | 0.9797 | 0.045 | 0.930 |
| AdaFace | 0.1118 | 0.9623 | 0.070 | 0.940 |

（跨照片 Rank-1 机会水平 0.005）

### 恢复（Table 3，共同子集）

- LFW：IDrec 0.954，LPIPS 0.037，PSNR 39.24，SSIM 0.975
- CASIA：IDrec 0.942，PSNR 37.91
- CelebA-HQ：IDrec 0.934，PSNR 34.18
- FFHQ：IDrec 0.930，PSNR 33.93

### 安全（Table 4）

- 有效同图复用 400/400 允许；错误图像、同身份另一张、错误密钥、错误令牌/
  绑定记录、篡改摘要/签名、篡改标签/截断、过期/撤销均 0 接受；
- 10,000 次错误密钥 0 接受（经验协议检查，非密码学证明）。

### 消融（Table 5，40 身份/80 张，推理期，不重训）

- 无 HSIO：Anon ID 0.437（相对 full 0.153，配对 +0.284，Holm 显著）
- 随机置换 0.156 / 键控均匀规则 0.167 / 无 Mapper 0.170 / 完整 0.153（Rec ID 0.945）

### Sidecar 网格（Fig. 5，80 张）

- No Sidecar 28.77 dB；64×64 38.81 dB @ 13.77 KiB；128×128 44.48 dB @ 49.77 KiB。
- 空间残差 38.83 dB；仅颜色 28.97 dB。

### 存储（Table 6，24 KiB 预算，80 张）

- CP-RFA T+B 平均 21,522 bytes；PSNR 38.81，Rec ID 0.945。
- 加密 JPEG 原图 15957 B / 47.79 dB；WebP 9878 B / 45.48 dB；匿名图残差 14148 B / 39.80 dB / 0.917。

### 效率（Table 7，LFW 400 张，中位数）

- 身份特征提取 30.92 ms；HSIO 0.121 ms（独立查表微基准 ~0.019 ms）；
  Mapper 0.526 ms；HyperSwap 匿名化 218.72 ms；注册初始恢复 221.92 ms；
  Sidecar 构造 5.21 ms；AES 0.301 ms；Ed25519 4.10 ms。
- 非加总、非受控端到端基准。

## 局限（定稿，README Limitations 必须保留）

- 3164/3400 完成；236 失败（234 检测失败 + 2 读图失败）；YuNet 复核救回 196 但不改正式完成率。
- 训练身份与评测集的逐身份近重复未在全部数据集完全确认。
- 残留身份关联、明文载荷泄露风险、仅支持已注册版本精确匹配（非任意图像编辑鲁棒）。
- 65536 控制码 → 61286 互异规则；HSIO 非密码学原语；历史训练种子投影不可得；
  训练/部署控制向量尺度不同且未隔离影响。
- 400 张 FID/KID 为补充估计，不作为图像质量领先依据。

## Code availability（定稿声明）

- 源码/配置/评测脚本：https://github.com/qingfengwanyang/CP-RFA

## 引用（不填未确定期刊/DOI）

建议 README Citation 仅给出标题与作者，不写期刊名/DOI/录用状态。
