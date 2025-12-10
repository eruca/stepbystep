## 使用示例:

方式 1：傻瓜式（使用默认流行配置）
```python
helper = StepByStep(model, loss_fn, optimizer)
helper.set_loader(train_loader, val_loader)

# 只要加这一行，自动启用“如果不改进就减半”的策略
helper.set_default_scheduler() 

helper.train(n_epoches=20)
```
方式 2：专家式（自定义其他流行策略，如 Cosine）

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

helper = StepByStep(model, loss_fn, optimizer)

# 专家想用 CosineAnnealing
scheduler = CosineAnnealingLR(optimizer, T_max=20)
helper.set_lr_scheduler(scheduler)

helper.train(n_epoches=20)
```