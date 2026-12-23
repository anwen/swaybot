#!/bin/zsh
cd "$(dirname "$0")"
PY=/opt/homebrew/Caskroom/miniforge/base/envs/py312/bin/python
export PYTHONUNBUFFERED=1 SWAYBOT_MAX_STEPS=100
# airline 前 17 题已完成，补 18 19 20（0-indexed ids 17,18,19）
$PY run_dev.py --domain airline --retrieval none --label v100-airline --tasks 17 18 19 >> run-v100-crossdomain.log 2>&1
$PY run_dev.py --domain retail --retrieval none --label v100-retail --limit 20 >> run-v100-crossdomain.log 2>&1
echo DONE >> run-v100-crossdomain.log
