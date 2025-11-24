import numpy as np
import datetime
from typing import Union, Optional

import torch
import torch.optim as optim
import torch.nn as nn
import torch.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.utils.tensorboard import SummaryWriter

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

plt.style.use("fivethirtyeight")
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']


class StepByStep(object):
    def __init__(self, model: nn.Module, loss_fn: nn.Module, optimizer: optim.Optimizer) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.device: Union[str, torch.device] = "cpu"
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"

        self.model.to(self.device)

        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None
        self.writer: Optional[SummaryWriter] = None

        self.losses: list[float] = []
        self.val_losses: list[float] = []
        self.total_epochs: int = 0

    def to(self, device: Union[str, torch.device]) -> None:
        self.device = device
        self.model.to(self.device)

    def set_loader(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> None:
        self.train_loader = train_loader
        self.val_loader = val_loader

    def set_tensorboard(self, name: str, folder: str = 'runs') -> None:
        # 此方法允许用户创建一个SummaryWriter以与TensorBoard交互
        suffix = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        self.writer = SummaryWriter(f"{folder}/{name}_{suffix}")

    def perform_train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        # 设置模型为训练模式
        self.model.train()

        # 第一步：计算模型的预测输出 -- 前向传递
        yhat = self.model(x)
        # 第二步：计算损失
        loss = self.loss_fn(yhat, y)
        # 第3步：计算参数梯度
        loss.backward()
        # 第4步:使用梯度和学习率更新参数
        self.optimizer.step()
        self.optimizer.zero_grad()

        return loss.item()

    def perform_val_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        # 设置评估模式
        self.model.eval()

        # 第1步：计算模型的预测输出 -- 前向传递
        yhat = self.model(x)
        # 第2步：计算损失
        loss = self.loss_fn(yhat, y)
        return loss.item()

    def _mini_batch(self, validation: bool = False) -> Optional[float]:
        # 小批量可以与两个加载器一起使用
        # 参数validation定义了使用哪个加载器
        # 和相应地将要被使用的步骤函数
        if validation:
            data_loader = self.val_loader
            step = self.perform_val_step
        else:
            data_loader = self.train_loader
            step = self.perform_train_step

        if data_loader is None:
            return None

        mini_batch_losses = []
        for x_batch, y_batch in data_loader:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            loss = step(x_batch, y_batch)
            mini_batch_losses.append(loss)

        loss = float(np.mean(mini_batch_losses))
        return loss

    def set_seed(self, seed: int = 42) -> None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(seed=seed)
        np.random.seed(seed)

    def train(self, n_epoches: int, seed: int = 42) -> None:
        # --- 1. 验证必须的依赖 ---
        # 如果 train_loader 是 None，继续运行毫无意义，直接报错
        if self.train_loader is None:
            raise RuntimeError(
                "Train loader is not set. Please call 'set_loader(train_loader, ...)' before training.")

        # 确保训练过程的可重复性
        self.set_seed(seed=seed)

        for epoch in range(n_epoches):
            # 通过更新相应的属性来跟踪周期数
            self.total_epochs += 1

            # 内循环
            # 使用小批量执行训练
            loss = self._mini_batch(validation=False)
            if loss is None:
                continue

            self.losses.append(loss)

            # 评估 - 在评估期间不再需要梯度
            with torch.no_grad():
                # 使用小批量执行评估
                val_loss = self._mini_batch(validation=True)
                if val_loss is not None:
                    self.val_losses.append(val_loss)

            # 如果设置了SummaryWriter
            if self.writer is not None:
                scalars = {'trainning': loss}
                if val_loss is not None:
                    scalars.update({'validation': val_loss})
                # 在主标签loss下记录每个周期的损失
                self.writer.add_scalars(
                    main_tag='loss', tag_scalar_dict=scalars, global_step=epoch)

        if self.writer is not None:
            self.writer.flush()

    def save_checkpoint(self, filename: str) -> None:
        checkpoint = {
            'epoch': self.total_epochs,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'losses': self.losses,
            'val_losses': self.val_losses,
            'total_epochs': self.total_epochs,
        }

        torch.save(checkpoint, filename)

    def load_checkpoint(self, filename: str) -> None:
        # 加载字典
        checkpoint = torch.load(filename)

        # 恢复模型和优化器的状态
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.total_epochs = checkpoint['total_epochs']
        self.losses = checkpoint['losses']
        self.val_losses = checkpoint['val_losses']

        # always use TRAIN for resuming training
        self.model.train()

    def predict(self, x: np.ndarray) -> np.ndarray:
        # 设置为预测评估模式
        self.model.eval()

        # 获取Numpy输入并使其成为一个浮点张量
        x_tensor = torch.as_tensor(x).float()
        y_hat_tensor = self.model(x_tensor.to(self.device))
        # 将其设置回训练模式
        self.model.train()
        return y_hat_tensor.detach().cpu().numpy()

    def plot_losses(self) -> Figure:
        fig = plt.figure(figsize=(10, 4))
        plt.plot(self.losses, label='Training Loss', c='b')
        if self.val_loader:
            plt.plot(self.val_losses, label="Validation Loss", c='r')
        plt.yscale('log')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.tight_layout()
        return fig

    def add_graph(self):
        if self.train_loader and self.writer:
            x_dummy, y_dummy = next(iter(self.train_loader))
            self.writer.add_graph(self.model, x_dummy.to(self.device))
