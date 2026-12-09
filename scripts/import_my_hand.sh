#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "用法: $0 <从 Colab 下载的 *_profile.tar.gz 路径>" >&2
  exit 1
fi

ARCHIVE="$1"
if [ ! -f "$ARCHIVE" ]; then
  echo "找不到压缩包: $ARCHIVE" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="$REPO_ROOT/data/p3"
mkdir -p "$TARGET_DIR"

# 安全检查：拒绝绝对路径或路径穿越
if tar -tzf "$ARCHIVE" | grep -qE '(^/|^\.\./|/\.\./)'; then
  echo "错误：压缩包内包含不安全路径。" >&2
  exit 1
fi

NAME="$(tar -tzf "$ARCHIVE" | head -n 1 | cut -d/ -f1)"
if [ -z "$NAME" ]; then
  echo "错误：无法识别压缩包内的档案名。" >&2
  exit 1
fi

tar -xzf "$ARCHIVE" -C "$TARGET_DIR"
echo "已导入字迹档案 '$NAME' 到 $TARGET_DIR/$NAME"

export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$HOME/.local/bin:$PATH"
echo ""
holograph hands
echo ""
echo "现在可以在本地纯 CPU 使用你的字迹渲染作业："
echo "  holograph render hw/confidence_interval.md --hand $NAME --paper ruled_medium --look pdf photo --desk wood --out out/my_hw_test"
