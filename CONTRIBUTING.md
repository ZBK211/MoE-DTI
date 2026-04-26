# Contributing Guide

感谢你关注 DTI-MoE。

## Development Setup

1. Fork 或 clone 仓库
2. 安装依赖：

```bash
pip install -r requirements.txt
```

3. 建议先执行快速检查：

```bash
python run_moe.py --mode quick_test
```

## Branch Naming

建议格式：

- `feat/<short-description>`
- `fix/<short-description>`
- `docs/<short-description>`
- `refactor/<short-description>`

## Commit Convention

建议使用语义化提交信息：

- `feat:` 新功能
- `fix:` 缺陷修复
- `docs:` 文档更新
- `refactor:` 重构
- `test:` 测试相关
- `chore:` 工程维护

## Pull Request Checklist

- 改动目的和背景清晰
- 与任务无关的文件未混入
- 对关键功能做了最小可复现验证
- 文档已同步更新（如适用）

## Issues

提交 issue 时请尽量提供：

- 运行环境（OS, Python, PyTorch, CUDA）
- 复现步骤
- 报错日志
- 预期行为与实际行为

这会显著提升定位效率。
