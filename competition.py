import torch
import numpy
import random    
from blackjack import BlackJack
import Solutions #这个是你自己写的文件，写在同目录olution文件夹（自己创建一下）中，里面包含了8个玩家的策略
import alive_progress
import os

def set_seed():
    seed = int.from_bytes(os.urandom(4), byteorder='big')
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

"""
Solutions.Agent1,
Solutions.Agent2,
Solutions.Agent3,
Solutions.Agent4,
Solutions.Agent5,
Solutions.Agent6,
Solutions.Agent7,
Solutions.Agent8, 作为玩家参与比赛，每个玩家的编号从0到7。比赛将进行50轮，每轮结束后会更新每个玩家的排名。最终输出每个玩家在所有轮次中的平均排名。
"""
players = [
Solutions.Agent1(0),
Solutions.Agent2(1),
Solutions.Agent3(2),
Solutions.Agent4(3),
Solutions.Agent5(4),
Solutions.Agent6(5),
Solutions.Agent7(6),
Solutions.Agent8(7),
           ]
game = BlackJack(players, 6, 60, 100, 1000)#这个参数与正式比赛一致
set_seed()

rank = numpy.zeros((len(players),), dtype=numpy.float64)
rounds=50
with alive_progress.alive_bar(rounds) as bar:
    for _ in range(rounds):
        rank += game.run()
        bar()
print(rank/rounds)