tokens=(
664
949
1393
1994
2881
4179
6016
8708
12571
18207
)

model=Qwen3-8B
mkdir $model

for toks in $tokens; do
  echo running with token limit $toks
  mkdir $model/outp_$toks
  python3.11 run_benchmark.py temp-bench.json $model/outp_$toks results $toks
done
