# Tips for developing with IsaacLab

Isaac Lab中的强化学习训练是多环境（multi-env）并行的，这意味着在任何时候你都在同时处理多个环境实例的状态、动作和奖励等信息。因此，在编写代码时，所有的数学计算应当考虑到环境的批量化（batching）。不要使用 Python 循环（for loops）来迭代环境 ID 或者个体环境实例进行计算。相反，应该使用 PyTorch 的张量操作来同时处理所有环境的状态、动作和奖励等信息。这种“batch-first”向量化方法不仅更高效，还能充分利用 GPU 加速。

机器人设置相关的内容在`/home/xiaobaige/isaaclab/v2.3.2/IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/unitree.py`，包含关节的kp、kd，默认位置等信息。它属于isaaclab源码的一部分，不可以修改。