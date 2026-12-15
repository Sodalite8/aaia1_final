# aaia1_final
人工知能応用特論Ⅰ 最終レポートのレポジトリ

## Getting Started
VSCodeでこのディレクトリを開き、
Devcontainerからコンテナを開く。
PyTorchのプラットフォームごとに別々のコンテナを用意しているため、
希望のコンテナを選択して入る。

- cpu（CPU）
- cu126（CUDA 12.6）
- cu130（CUDA 13.0）

コンテナに入るとuv sync --extra $TORCH_PLATFORMが走り、
uvによって仮想環境が構築される。
仮想環境の構築が終わると自動的に仮想環境に入り、プログラムを実行できるようになる。
