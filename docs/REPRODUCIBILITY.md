# REPRODUCIBILITY（初稿）

> 目标：让读者用公开仓库复现定稿论文的匿名化、恢复、安全与主要评测结果。
> 服务器路径、依赖版本、权重哈希在 P0/P7 确认后补齐；未确认处标注 `[待确认]`。

## 环境（已锁定）

- Python 3.11.3
- PyTorch 2.0.1+cu117 / torchvision 0.15.2+cu117 / CUDA 11.7
- numpy 1.26.4, opencv-python 4.7.0.72, Pillow 9.5.0, tqdm 4.65.0
- insightface 2.1, cryptography 50.0.2, onnx 1.23.2, scipy 1.17.1
- onnxruntime 1.16.3（CPU provider；正式 HyperSwap ONNX 在 CPU 运行）
- CPU 安装用 `onnxruntime==1.16.3`；GPU 安装改用 `onnxruntime-gpu==1.16.3`，
  二者不得同时安装。

## 推理（Demo）

1. 生成 256-bit 主密钥 + 128-bit salt（安全随机，测试密钥与正式注册密钥隔离）。
2. 匿名化：对齐 → 特征提取 → HKDF → HSIO 查表 → Mapper → HyperSwap →
   Sidecar → AES-256-GCM 令牌 → Ed25519 绑定记录。
3. 恢复：独立进程读取 I_anon、T、B、K、可信公钥，三重验证通过后
   HSIO 逆 + 初步恢复 + Sidecar 补偿。

输出：`anon.png`、`recovery.token`、`binding record`；恢复不依赖原始图像与原始特征。

## 训练（P4）

- SimSwap 可微主干；冻结编码器/HSIO/其余生成器；优化 Mapper + 最后三个
  bottleneck 块；配置见 `FINAL_PAPER_FACTS.md` 训练节。
- 部署冻结 Mapper + HyperSwap，不迁移微调 SimSwap 权重。
- 历史训练种子投影与部署规则无确切对应（如实说明）。

## 评测（P6）

- 数据与划分：LFW 400 张/200 身份；CASIA/CelebA-HQ/FFHQ 各 1000 张固定名单；
  80 张/40 身份 LFW 子集用于消融/Sidecar/存储。
- 完成数 996/400/916/852；失败保留分母；共同子集 921/390/896/838。
- 指标：ArcFace/FaceNet/AdaFace ID，LPIPS/PSNR/SSIM，跨照片 Rank-1，
  姿态(6DRepNet)、表情(EmotiEffLib)、区域(BiSeNet)、FID/KID。
- 主 LFW 结果用身份级均值；其余与外部对比表用图像级均值。

## 表格—脚本对应

见 `PAPER_CODE_MAPPING.md`；正式结果文件见
`../final_experiment_delivery/` 与 `../external_results_package/paper_package/`。

## 未复现/未执行项（如实记录）

- FID/KID 小样本估计、端到端受控计时与 GPU 峰值、逐数据集身份级近重复检查、
  训练种子投影对应关系，均按定稿论文局限记录，不宣称已完整复现。

> 本文件为初稿；最终以 P0/P4/P6/P8 实际核验为准。
