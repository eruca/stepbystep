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
from tqdm.auto import tqdm  # 引入 tqdm 显示进度条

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

        self.scheduler = None
        self.is_batch_lr_scheduler = False # 用于标记是否是 OneCycleLR 等需要每一步更新的调度器

        self.losses: list[float] = []
        self.val_losses: list[float] = []
        self.learning_rates: list[float] = []  # 新增：记录学习率变化
        self.total_epochs: int = 0

    def to(self, device: Union[str, torch.device]) -> None:
        self.device = device
        self.model.to(self.device)

    def set_loader(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> None:
        self.train_loader = train_loader
        self.val_loader = val_loader

    def set_lr_scheduler(self, scheduler: optim.lr_scheduler._LRScheduler):
        """新增：设置学习率调度器"""
        self.scheduler = scheduler

        # 检查是否是需要每个 batch 更新的调度器 (如 OneCycleLR)
        # 这也是流行做法之一，为了代码健壮性可以加上
        if isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
            self.is_batch_lr_scheduler = True
        else:
            self.is_batch_lr_scheduler = False
    
    def set_default_scheduler(self):
        """
        [新增] 设置默认的调度器：ReduceLROnPlateau
        流行做法配置：
        - mode='min': 监测指标越小越好 (如 loss)
        - factor=0.5: 每次触发减少一半学习率
        - patience=5: 如果 5 个 epoch 都没有改进，才触发
        """
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, 
            patience=5, 
        )
        self.is_batch_lr_scheduler = False

    def set_tensorboard(self, name: str, folder: str = 'runs') -> None:
        # 此方法允许用户创建一个SummaryWriter以与TensorBoard交互
        suffix = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        self.writer = SummaryWriter(f"{folder}/{name}_{suffix}")

    def perform_train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        # 设置模型为训练模式
        self.model.train()

        self.optimizer.zero_grad(set_to_none=True)

        # 第一步：计算模型的预测输出 -- 前向传递
        yhat = self.model(x)
        # 第二步：计算损失
        loss = self.loss_fn(yhat, y)

        # 第3步：计算参数梯度
        loss.backward()
        # 第4步:使用梯度和学习率更新参数
        self.optimizer.step()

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

        # 如果有 CUDA，也需要设置
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train(self, n_epoches: int, seed: Optional[int] = None) -> None:
        # --- 1. 验证必须的依赖 ---
        # 如果 train_loader 是 None，继续运行毫无意义，直接报错
        if self.train_loader is None:
            raise RuntimeError(
                "Train loader is not set. Please call 'set_loader(train_loader, ...)' before training.")

        # 确保训练过程的可重复性
        if seed is not None:
            self.set_seed(seed=seed)

        # 使用 tqdm 创建进度条
        progress_bar = tqdm(range(n_epoches), desc="Training")

        for epoch in progress_bar:
            # 通过更新相应的属性来跟踪周期数
            self.total_epochs += 1

            # 内循环
            # 使用小批量执行训练
            loss = self._mini_batch(validation=False)
            if loss is None:
                continue
            self.losses.append(loss)

            # 评估 - 在评估期间不再需要梯度
            with torch.inference_mode():
                # 使用小批量执行评估
                val_loss = self._mini_batch(validation=True)
                if val_loss is not None:
                    self.val_losses.append(val_loss)

            # 3. Learning Rate Scheduler Step
            # 记录当前 LR
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)

            if self.scheduler:
                # 根据 scheduler 类型决定是否传参 (如 ReduceLROnPlateau 需要 val_loss)
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    if val_loss is not None:
                        self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # 如果设置了SummaryWriter
            if self.writer is not None:
                scalars = {'trainning': loss}
                if val_loss is not None:
                    scalars.update({'validation': val_loss})

                # 在主标签loss下记录每个周期的损失
                self.writer.add_scalars(
                    main_tag='loss', tag_scalar_dict=scalars, global_step=self.total_epochs)
                self.writer.add_scalar(
                    'learning_rate', current_lr, global_step=self.total_epochs)

            # 更新进度条描述
            desc = f"Epoch {self.total_epochs}/{self.total_epochs + (n_epoches - epoch - 1)} - Train Loss: {loss:.4f}"
            if val_loss is not None:
                desc += f" - Val Loss: {val_loss:.4f}"
            progress_bar.set_description(desc)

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
        # 如果有 scheduler，也要保存状态
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        torch.save(checkpoint, filename)

    def load_checkpoint(self, filename: str) -> None:
        # 加载字典
        checkpoint = torch.load(filename)

        # 恢复模型和优化器的状态
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # 如果当前实例有 scheduler 且 checkpoint 也有，加载它
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.total_epochs = checkpoint['total_epochs']
        self.losses = checkpoint['losses']
        self.val_losses = checkpoint['val_losses']

        # always use TRAIN for resuming training
        self.model.train()

    def predict(self, x: Union[np.ndarray, list], batch_size: int = 1024) -> np.ndarray:
        """
        执行预测。
        :param x: 输入数据，可以是 numpy 数组或列表。
        :param batch_size: 批处理大小。防止一次性输入过大数据导致显存溢出 (OOM)。
        :return: 预测结果 (Numpy Array)
        """
        # 1. 确保输入是 Numpy 数组
        x_array = np.asarray(x)

        # 2. 维度检查与自动处理
        # 记录是否进行了自动升维，以便稍后决定是否需要降维（取决于你的具体需求，通常保持Batch维度更安全）
        is_single_sample = False
        if x_array.ndim == 1:
            # 如果是 1D 数组 (N_features,)，视作单个样本，扩展为 (1, N_features)
            x_array = x_array[np.newaxis, :]
            is_single_sample = True

        # 设置为预测评估模式
        self.model.eval()

        # 3. 分批处理 (Batch Processing) 防止 OOM
        num_samples = x_array.shape[0]
        predictions = []

        # 获取Numpy输入并使其成为一个浮点张量

        with torch.inference_mode():
            for i in range (0, num_samples, batch_size):
                start = i
                end = min(i+batch_size, num_samples)
                x_batch = x_array[start:end]

                x_tensor = torch.as_tensor(x_batch).float().to(self.device)
                y_hat_tensor = self.model(x_tensor)

                # 立即移回 CPU 并转为 numpy，释放 GPU 显存
                predictions.append(y_hat_tensor.cpu().numpy())
        
        # 4. 拼接结果
        # axis=0 表示沿着样本维拼接
        results = np.concatenate(predictions, axis=0)

        # 将其设置回训练模式
        self.model.train()

        # 5. 【修复点】根据输入维度还原输出维度
        if is_single_sample:
            # 如果输入时为了兼容强制升维了，输出时这里把它降回去
            # 例如：结果从 (1, 10) 变为 (10,)
            return results.squeeze(0)

        return results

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
