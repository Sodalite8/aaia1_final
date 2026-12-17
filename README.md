# aaia1_final
人工知能応用特論Ⅰ 最終レポートのリポジトリ

## Getting Started
VSCodeでこのディレクトリを開き、
Devcontainerを通してVSCode上でコンテナを開く。
PyTorchのプラットフォームごとに別々の実行環境を用意しているため、
希望の実行環境を選択して入る。
用意している実行環境は次の3つである。

- CPU（torch+cpu）
- CUDA 12.6（torch+cu126）
- CUDA 13.0（torch+cu130）

コンテナに入るとuv sync --extra $TORCH_PLATFORM（$TORCH_PLATFORMには対象のコンテナのPyTorchのプラットフォーム名が入る、e.g. cpu, cu130）が走り、
uvによって仮想環境が構築される。
仮想環境の構築が終わると自動的に仮想環境に入り、
プログラムを実行できるようになる。
