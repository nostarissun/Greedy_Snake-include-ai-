# 贪吃蛇 AI（DQN）

本科强化学习课程设计：15×15 网格贪吃蛇（Pygame），用 DQN 训练一个能自己玩的智能体。

## 文件说明

| 文件 | 作用 |
|---|---|
| `train_env.py` | 训练环境（网格世界 + 交互流程），训练入口在此 |
| `env.py` | 游戏本体与 Pygame 渲染（`Game` 类） |
| `human.py` | 真人试玩入口 |
| `agent.py` | 智能体：ε-greedy 决策、经验回放、目标网络同步 |
| `algorithm.py` | DQN 学习过程：TD 目标、MSE 损失、Adam 更新、梯度裁剪 |
| `model.py` | Q 网络（全连接 MLP） |
| `train.ipynb` | 训练调用脚本 |
| `show.ipynb` | 加载 `model.pth` 展示 AI 玩的效果 |
| `model.pth` / `target.pth` / `optimizer.pth` | 训练得到的权重 |
| `length.txt` / `max_reward.txt` / `loss.txt` / `reward.txt` | 训练日志（每回合一行） |

## 环境

```bash
pip install torch numpy pygame
```

## 运行

- 训练（在 Jupyter 中运行 `train.ipynb` 第一个 cell，等价于）：

  ```python
  import train_env
  #          episodes save show epsilon guide_num
  frame = train_env.ENV(4000, 100, 1000000, 0.2, -1)
  frame.main(False)
  ```

- 展示训练好的 AI：

  ```python
  import env
  frame = env.Game(False, True)
  frame.run_game()
  ```

- 真人试玩：`python human.py`

## 方法

- **状态**：15×15 网格（蛇头=1，蛇身=2，食物=3），展平后作为网络输入
- **动作**：3 个相对动作 —— 左转 / 右转 / 直行，避免直接反向撞自己
- **网络**：4 层全连接 MLP（225 → 120 → 30 → 15 → 3），ReLU
- **训练**：经验回放容量 400、batch 20、γ = 0.8、Adam lr = 1e-4、梯度裁剪 1.0、目标网络每 50 回合同步、ε-greedy（ε = 0.2）
- **奖励**：吃到食物 `+1 + 0.2 × (length - 1)`；可选的距离引导项（前 `guide_num` 回合，`+0.02 × 曼哈顿距离减少量`）

## 结果与局限

仓库里的训练日志记录的是 4000 回合（`episodes = 4000`，`guide_num = -1` 未启用距离引导）的一次运行：

- 单局最长 4 格，最后 100 局平均长度约 1.1，奖励 1.2

也就是说这次超参数与网络配置下 DQN 还没有稳定学会吃食物（仅在随机游走偶尔吃到）。代码保留了当时训练、日志和展示的完整流程，这也是我接触强化学习的起点。

## 后续改进方向

- 更大的网络 / CNN 编码网格，或改用 Double DQN、Dueling DQN
- batch 训练替代逐条更新，增大回放池与 batch size
- 更好的奖励塑形（如启用距离引导）与更长的训练
- 动作掩码：禁止直接撞墙/撞身体的动作
