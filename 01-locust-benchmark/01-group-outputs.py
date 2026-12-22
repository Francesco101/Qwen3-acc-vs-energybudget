import sys
import json
import glob

# usage: >>python 01-group-outputs.py "model-name" "output-dir"

model_name = sys.argv[1]
OUTP_PATH = sys.argv[2]

grouped_file = lambda x: OUTP_PATH + f"/llm_grouped_stats_{x}.csv"

filenames = glob.glob(f"logs/llm_stats_{model_name}_*.csv")
print(filenames)
with open(grouped_file(model_name), "w", encoding="utf-8") as out_f:
    for idx, fn in enumerate(filenames):
        with open(fn, "r", encoding="utf-8") as in_f:
            if idx > 0:
                next(in_f, None)
            for riga in in_f:
                out_f.write(riga)
