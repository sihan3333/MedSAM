# 第五阶段计划：用 Kvasir-SEG 微调 MedSAM

设计依据：`docs/superpowers/specs/2026-11-11-medsam-annotation-platform-design.md` 的“导出与微调数据”“微调”两节。

## 要回答的问题

用平台导出的人工结果微调后，MedSAM 在没参与训练的留出图像上，轮廓有没有变好；尤其是原来低于 0.80 的那批差样本有没有变少。

## 已经定下的取舍

1. **数据集选 Kvasir-SEG，不选 BUSI。**
   - MedSAM 补充材料（Ma 等，Nature Communications 2024，Supplementary Information 第 3 页内镜数据表）里，Kvasir 标了 ∗，注释写明 ∗ 表示外部验证集，没参与训练。微调前的基线不会因为模型见过这些图而偏高。
   - 同一份补充材料第 2 页超声数据表里，“Breast Cancer [77]”共 647 张，参考文献 [77] 就是 BUSI（Al-Dhabyani 等，Data in Brief 2020），没有 ∗，属于模型开发数据。BUSI 上的高分有一部分可能来自见过原图，不适合拿来判断微调效果。
   - 第四阶段的数字也说明 Kvasir 改进空间更大：1000 张里 107 张低于 0.80；BUSI 647 张里只有 19 张。
2. **“人工结果”用金标准模拟。** 用户 2026-12-21 确认。每张图经平台上传接口进入一个项目，再用标注接口以 `edit` 动作写入金标准掩膜，标注员名记为 `gold-standard-simulated`。导出、划分、训练都走平台的正常路径。报告里必须写明：这些标注是用公开金标准模拟的标注员结果，不是真人修改。
3. **不先跑预测。** 模拟导入时不调用推理，所以导出记录里 `box`、`dice`、`model_version` 为空。训练时的框从掩膜外接矩形取，再按官方 `train_one_gpu.py` 加 0–20 像素随机外扩。
4. **三份数据不交叉。** 按 task id 先切出 20% 留出集，只在最后对比时用一次。剩下的再切 10% 作为验证集，用来挑轮次，避免拿留出集挑模型。
5. **训练参照官方，不搬官方流程。** 冻结提示编码器；训练图像编码器和掩膜解码器；损失为 Dice（squared_pred，与官方 monai 设置一致，这里自己实现，不新增 monai 依赖）加 BCE；AdamW，lr 1e-4，weight decay 0.01；batch 2。另跑一组只训练掩膜解码器作对照。
6. **模型版本。** 预测记录的版本串由权重文件名生成（`worker/jobs.py`：`{文件名}:medsam-vit-b`）。微调权重命名为 `medsam_vit_b-ft-kvasir-v1.pth`，换上后新预测自动带新版本，旧预测不动。

## 要改和新增的文件

- `platform/worker/jobs.py`：导出清单补 `image`、`mask` 两个字段（导出目录内的相对路径）。现在清单里没有掩膜文件名，训练脚本找不到对应文件。
- `platform/train/import_gold.py`：通过业务接口建项目、上传 Kvasir 图像、写入金标准掩膜、触发导出并等待完成。
- `platform/train/data.py`：读导出、划分、预处理（与推理服务同样的 1024 缩放和归一化）、随机外扩框。
- `platform/train/finetune.py`：训练循环，每轮在验证集上算 Dice，保存最好的一轮，写训练日志。
- `platform/train/evaluate_holdout.py`：同一批留出图像、同样的金标准外接框，分别用原权重和新权重推理，输出逐张 Dice、中位数、平均数、低于 0.80 张数，以及配对差值的自助法置信区间。
- `platform/tests/`：清单字段、数据划分、框外扩不出界、损失函数、汇总统计。

## 运行顺序

本机（CPU）：

1. 启动 Compose、业务服务和 worker。
2. `import_gold.py` 导入 Kvasir-SEG 1000 张并导出。
3. `finetune.py --device cpu --max-steps 2` 冒烟，只检查能前向、反向、保存，不作为结果。

AutoDL（4090）：

4. 拷贝导出目录和 `medsam_vit_b.pth`，安装 `platform/requirements.txt` 和 CUDA 版 torch。
5. 全量微调和只训解码器各跑一次。
6. `evaluate_holdout.py` 对比原权重和两份新权重。
7. 把结果拷回本机，写第五阶段报告。

## 本机已完成（2026-12-21）

- 导入：项目 `3ef9532f-c9df-4fd4-805c-57bc8f3b34dc`，1000 张全部经上传和标注接口写入，导出 `projects/3ef9532f-c9df-4fd4-805c-57bc8f3b34dc/exports/b8450859-cb0e-4e60-a59e-2304cf27355d`，1000 条，45 MB。
  - 先导入 5 张试跑，再用 `--project-id` 续上其余 995 张，续跑路径也走通了。
  - 检查：无缺失文件，文件名不重复；每隔 50 条抽 1 条共 20 张，掩膜与金标准逐像素一致。
- 划分：训练 720，验证 80，留出 200。按第四阶段的逐张结果，留出集原中位 Dice 0.971、平均 0.914、低于 0.80 的 24 张；训练集 75 张，验证集 8 张。
- CPU 冒烟（5 张的试导出，各 2 步）：只训解码器与全量训练都能前向、反向、保存；全量每步约 40 秒。留出对比脚本能读新权重并输出汇总。这些数字只证明能跑，不是效果。
- 一致性核对：冒烟里验证图 `cju0roawvklrq0799vmjorwfv.jpg` 微调前 Dice 0.189，推理服务算出 0.193，第四阶段记录也是 0.193，是原本的难样本，不是预处理不一致。其余 4 张推理服务的 Dice 与第四阶段一致。

## AutoDL 上的命令

租一张 RTX 4090（24 GB），选带 PyTorch 2.x 和 CUDA 的镜像。需要拷上去三样：仓库代码（这个分支）、导出目录、`work_dir/MedSAM/medsam_vit_b.pth`。不需要数据库和 Redis，训练和对比只读导出目录。

```bash
cd /root/autodl-tmp/MedSAM
pip install -r platform/train/requirements.txt
EXPORT=/root/autodl-tmp/export          # 拷上去的导出目录
BASE=work_dir/MedSAM/medsam_vit_b.pth

python platform/train/finetune.py --export $EXPORT --checkpoint $BASE \
  --output work_dir/MedSAM/medsam_vit_b-ft-kvasir-v1.pth \
  --train-part all --epochs 20 --batch-size 2 --amp --cache-dir /root/autodl-tmp/cache

python platform/train/finetune.py --export $EXPORT --checkpoint $BASE \
  --output work_dir/MedSAM/medsam_vit_b-ft-kvasir-decoder-v1.pth \
  --train-part decoder --epochs 20 --batch-size 2 --amp --cache-dir /root/autodl-tmp/cache

python platform/train/evaluate_holdout.py --export $EXPORT \
  --split work_dir/MedSAM/medsam_vit_b-ft-kvasir-v1.split.json \
  --baseline $BASE \
  --candidates work_dir/MedSAM/medsam_vit_b-ft-kvasir-v1.pth work_dir/MedSAM/medsam_vit_b-ft-kvasir-decoder-v1.pth \
  --device cuda --output work_dir/MedSAM/holdout_comparison.json
```

两次训练的划分规则相同，`.split.json` 内容一致，对比时用哪一份都行。

带回本机：两份 `.log.jsonl`、`.split.json`、`holdout_comparison.json`；权重按需要带回（各约 375 MB，和原权重一样大），不进 Git。

先跑 `--epochs 1` 看一轮用时和显存，再决定轮数。

## 不在这一版里做

- worker 的 `train` 任务类型。设计里写了 worker 处理 `train`；这一版先用命令行，跑通并有数字后再包成任务。
- 真人标注的微调数据。

## 证据标准

- 只写跑出来的数字。冒烟结果不写成训练效果。
- 留出集 Dice 仍是“框已给对时的轮廓质量”，不写成检出能力，也不写成临床可用。
- Kvasir 是单一来源的公开数据，换医院、换设备后的效果没有验证。
