# 发布说明

项目根目录是 GitHub 源码仓库，默认分支为 `main`。量化模型的 Hugging Face 上传目录为 `models/LLaDA3.0-Live-MLX-8bit/`。两个目录可分别发布，源码仓库已忽略权重、下载缓存、虚拟环境和本机输出。

## GitHub

在自己的 GitHub 账号或组织下准备空仓库。将下方的 `OWNER` 替换为仓库所有者。已有远端时先用 `git remote -v` 核对目标地址。

```sh
git remote add origin git@github.com:OWNER/llada3-live-mlx.git
git push -u origin main
```

## Hugging Face

[原始仓库](https://github.com/inclusionAI/LLaDA3.0-Live#%EF%B8%8F-license)明确将 Apache 2.0 用于源代码。发布模型前请确认原权重、分词器与语音相关资产的再分发许可。模型卡没有为权重声明授权。目标仓库应为自己有权限使用的独立仓库。

```sh
source .venv/bin/activate
model=models/LLaDA3.0-Live-MLX-8bit
(cd "$model" && shasum -a 256 -c SHA256SUMS)
hf auth login
hf upload OWNER/LLaDA3.0-Live-MLX-8bit "$model" . --repo-type model --private
```

`--private` 仅用于新建仓库，已有仓库沿用当前可见性。上传前检查目标仓库。只上传上述模型目录。若修改了运行代码或说明，先运行 `python scripts/prepare_hf.py` 更新运行包与校验文件。改过权重时还应同步模型卡中的体积、精度和验证结果。

Hugging Face 包自带 `runtime/`，可以独立安装。完整下载后在模型目录中执行以下命令即可测试。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./runtime
llada-live --model . tts '你好，很高兴见到你。' -o hello.wav
```
