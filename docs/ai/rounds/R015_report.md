状态：完成（全量训练与复验完成，Phase 3 正式验收未通过）

# R015 · Phase 3 三球级联全量训练

- 开始时 HEAD 为 `bca8f7388af63b30b57757a18c15af41a182ed77`，训练与复验代码为 `e7a6e95a2012d8cf5a547b5f0d280f5e0c17e27f`。使用干净工作树，主工作区未跟踪资料 `docs/resources/` 保留。
- 加载 R014 达标的 75 万新增步最佳检查点及配套归一化文件。来源累计 3,100,000 步，本轮新增 3,000,000 步，结束累计 6,100,000 步。Windows Python 3.13、CPU、8 并行环境、种子 42、OMP/MKL 单线程、1,500 个 rollout，日志耗时 4,383 s。
- 环境仍为 48 维观测和 6 维米制残差，各轴 ±0.05 m，奖励沿用 R014。Phase 3 的检查点优先比较无空中碰撞回合的平均连续级联步数，其次为平均达标跨手稳定接回数、较低掉球率、平均回报。达标跨手稳定接回要求对侧承托且峰值超过该阶段的 0.60 m 世界高度线。

## 预检

[已验证] 三阶段冒烟通过，覆盖实际空中球间碰撞。Phase 3 单局继承策略使用种子 100，两个预置在飞球到达掌心平面的预计时间分别为 0.269 s 和 0.437 s，开局持球在第 28 个控制步完成真实释放。双掌都选到各自来球，人工构造同掌双来球的夹具确认选择最早交点并应用解析 XY 预瞄。第 22 步观测到空中碰撞，第 43 步因实际触地终止。开局未误判终止。另用贴近地面且向下运动的球验证了地面终止。

## 十种子正式验收

固定种子 100–109，每局最多 500 控制步。各模型使用配套冻结归一化统计，逐局确定性推理。正式门槛为掉球率 ≤20%，且至少一局全程无空中球间碰撞、连续三球级联 ≥400 步。

| 策略 | 掉球率 | 最长无碰撞级联 | 达标跨手稳定接回 | 发生空中球间碰撞局数 | 跑满 500 步 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| 零残差 | 100% | 0 步 | 10 | 8/10 | 0/10 | FAIL |
| R014 权重直接迁入 | 100% | 0 步 | 3 | 2/10 | 0/10 | FAIL |
| R015 最佳，新增 350,000 步 | 100% | 0 步 | 11 | 10/10 | 0/10 | FAIL |
| R015 最终，新增 3,000,000 步 | 100% | 0 步 | 10 | 2/10 | 0/10 | FAIL |

[已验证] 60 次训练内定期评估均未通过。最佳和最终检查点在正式复验中均未进入三球级联计数，因此零步结果在允许碰撞的诊断统计中也一致。本轮完成批准的训练预算，未追加训练。

## 复跑与录屏

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& '.\.venv\Scripts\python.exe' -m src.train --phase 3 --resume-from results/g1_ppo_r014_phase2_final/best_model.zip --vec-normalize-path results/g1_ppo_r014_phase2_final/vec_normalize.pkl --total-timesteps 3000000 --n-envs 8 --n-steps 250 --batch-size 80 --seed 42 --eval-freq 50000 --output-dir results/g1_ppo_r015_phase3_full
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --model-path results/g1_ppo_r015_phase3_full/best_model.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --model-path results/g1_ppo_r015_phase3_full/ppo_phase3.zip --episodes 10
& '.\.venv\Scripts\python.exe' -m src.eval --phase 3 --model-path results/g1_ppo_r015_phase3_full/best_model.zip --render --episodes 3
```

训练复跑需使用新目录。播放使用原生 MuJoCo `obs_front` 机位，三局依次使用 100、101、102，和三局的训练前回放一致。由于这些回合发生掉球，实际播放会早于 30 秒结束。[逐种子对比表](../../../results/g1_ppo_r015_phase3_full/comparison.md) · [零残差基线](../../../results/g1_ppo_r015_phase3_full/baseline_zero.md) · [最佳模型评估](../../../results/g1_ppo_r015_phase3_full/acceptance_best.md) · [最终模型评估](../../../results/g1_ppo_r015_phase3_full/acceptance_final.md)。
