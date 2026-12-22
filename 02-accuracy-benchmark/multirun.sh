
tokens=(
  600
  1200
  3600
  10000
  40000
)

for toks in $tokens; do
  echo running with token limit $toks
  mkdir night-bench/outp_$toks
  python3.11 run_benchmark.py temp-bench.json night-bench/outp_$toks results $toks
done
