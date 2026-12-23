"""第四阶段第 6 步：网络机器人。拿第 5 步训练好的打法网络坐上第一阶段的真牌桌。

和表格 AI（holdem/agent.py 的 BlueprintBot）是同一套办法，共用 TreeBot：

    1. 找位置       把这手牌的公开动作对应到下注树上（对手的加注按“加了底池几成”换算成最接近的尺寸）
    2. 要概率       这一步不同，见下
    3. 变回筹码     满池、全下按真实的底池算，夹在合法范围里
    对不上时        走出了下注树，就用保守的简单规则（免费就过牌，牌力够才跟注）

第 2 步的区别：

    表格 AI   翻牌后先现算牌力（1～3 毫秒），查是第几档，再去表里查；表里没有这个决策点就答不上来。
    网络      把看得到的牌原样写进决策点（"AsKd7h6h2c:pc/xp"），问网络；不用算牌力，什么牌都答得上来。

随代码带一份模型（data/policy.pt，p/3，第 5 步练了 16 分钟的那份），所以不用自己训练也能打：

    uv run --group ml deep arena                 # 网络 对 三种规则机器人和表格 AI，各 2 万手牌（每手打两遍）
    uv run --group ml deep arena --vs random     # 换对手；--hero net:p3-deep 用自己训练的 data/models/p3-deep/
    uv run --group ml deep play                  # 你自己和它单挑（就是 poker --bots n）
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..agent import TreeBot
from ..betting import Node
from ..game import View
from .hunl import NetPlayer, raw_cards
from .train import load_policy, tag

SHIPPED = Path(__file__).parents[1] / "data" / "policy.pt"   # 随代码带的一份（p/3，训练 16 分钟）
_LOADED: dict = {}                                            # 每个进程里模型文件只读一次


def policy_path(name: str | None = None) -> Path:
    """找模型文件：没给名字用随代码带的那份；给了名字就找自己训练的 data/models/<名字>/policy.pt。"""
    if name:
        from .strength import default_dir as models
        return models() / name / "policy.pt"
    return SHIPPED


class NetBot(TreeBot):
    def __init__(self, player: NetPlayer, seed: int | None = None):
        encoder = player.encoder
        super().__init__(encoder.rules, seed, tree=encoder.tree)
        self.player = player
        self.name = tag(encoder.rules)

    @classmethod
    def load(cls, path: Path | str | None = None, seed: int | None = None) -> "NetBot":
        path = Path(path) if path else SHIPPED
        if path not in _LOADED:
            if not path.exists():
                raise FileNotFoundError(f"没有模型文件：{path}。先训练：deep train 分钟数")
            torch.set_num_threads(1)   # 网络小，一次只问一个决策点：多线程反而慢，多进程对打时还会互相抢
            _LOADED[path] = load_policy(path)[1]
        return cls(_LOADED[path], seed)

    def key(self, view: View, node: Node) -> str:
        return raw_cards(view.hole, view.board) + ":" + node.history

    def probs(self, view: View, node: Node) -> dict:
        return self.player.ask(self.key(view, node), self.tree.expand(node).actions)
