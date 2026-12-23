import json, os
# airline 已完成集合
done_a = {json.loads(l)["task"] for l in open("results-v100-airline.jsonl")} if os.path.exists("results-v100-airline.jsonl") else set()
done_r = {json.loads(l)["task"] for l in open("results-v100-retail.jsonl")} if os.path.exists("results-v100-retail.jsonl") else set()
import sys
sys.path.insert(0, "../..")
os.environ["TAU2_DATA_DIR"] = os.path.expanduser("~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master")
from tau2.run import get_tasks
air = sorted(t.id for t in get_tasks("airline"))[:20]
ret = sorted(t.id for t in get_tasks("retail"))[:20]
open("ids-rest-airline.txt","w").write("\n".join(t for t in air if t not in done_a)+"\n")
open("ids-rest-retail.txt","w").write("\n".join(t for t in ret if t not in done_r)+"\n")
print("airline remaining:", len(air)-len(done_a), "| retail remaining:", len(ret)-len(done_r))
