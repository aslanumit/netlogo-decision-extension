#!/usr/bin/env bash
# Readout spike: compares the raw (R) and bias (B) label-probability readouts of llama-server.
# Usage: spike/readout.sh [port]   (server must already be running; see spike/REPORT.md)
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-8089}"
URL="http://127.0.0.1:$PORT"

tokid() { # $1 = text -> prints "id1 id2 ..."
  jq -n --arg c "$1" '{content:$c, add_special:false, parse_special:false}' |
    http -b POST "$URL/tokenize" | jq -r '.tokens | map(tostring) | join(" ")'
}

echo "== Step 4: tokenization"
for t in " A" " B" " C" " D" " E" " left" " right" " turn-left"; do
  ids=$(tokid "$t")
  printf '%-12s ids=[%s] count=%s\n' "\"$t\"" "$ids" "$(wc -w <<<"$ids" | tr -d ' ')"
done

label_ids() { # $1 = n labels -> JSON array of token ids
  local out=() l
  for l in A B C D E; do out+=("$(tokid " $l")"); done
  printf '%s\n' "${out[@]:0:$1}" | jq -s 'map(tonumber)'
}

# raw readout: prints JSON array of renormalized probs
raw() { # $1 = prompt file, $2 = ids json
  jq -n --rawfile p "$1" '{prompt:$p, n_predict:1, n_probs:50, post_sampling_probs:false, cache_prompt:false}' |
    http -b POST "$URL/completion" |
    jq -c --argjson ids "$2" '
      .completion_probabilities[0].top_logprobs as $t
      | [ $ids[] as $i | ($t[] | select(.id == $i) | .logprob | exp) ] as $p
      | if ($p | length) != ($ids | length) then error("label missing from raw top 50") else . end
      | ($p | add) as $s | $p | map(. / $s)'
}

# bias readout: prints JSON array of renormalized probs
bias() { # $1 = prompt file, $2 = ids json, $3 = cache_prompt (false/true)
  jq -n --rawfile p "$1" --argjson ids "$2" --argjson cp "${3:-false}" '
    {prompt:$p, n_predict:1, n_probs:($ids|length), post_sampling_probs:true,
     samplers:["temperature"], temperature:1.0, top_k:0, top_p:1.0, min_p:0.0,
     logit_bias:[$ids[] | [., 100.0]], cache_prompt:$cp}' |
    http -b POST "$URL/completion" |
    jq -c --argjson ids "$2" '
      .completion_probabilities[0].top_probs as $t
      | [ $ids[] as $i | ($t[] | select(.id == $i) | .prob) ] as $p
      | if ($p | length) != ($ids | length) then error("label missing from bias list") else . end
      | ($p | add) as $s | $p | map(. / $s)'
}

ms() { jq -n 'now * 1000 | floor'; }

echo "== Step 5/6: readouts"
maxd=0
for f in prompts/*.txt; do
  case "$f" in *sheep*) n=3 ;; *) n=5 ;; esac
  ids=$(label_ids "$n")
  r=$(raw "$f" "$ids")
  b=$(bias "$f" "$ids" false)
  d=$(jq -n --argjson r "$r" --argjson b "$b" '[range(0; $r|length) | ($r[.] - $b[.]) | fabs] | max')
  am=$(jq -n --argjson r "$r" --argjson b "$b" '(($r | index(max)) == ($b | index(max)))')
  maxd=$(jq -n --argjson a "$maxd" --argjson d "$d" '[$a,$d]|max')
  echo "$f ids=$ids"
  echo "  R=$r"
  echo "  B=$b"
  echo "  max|dp|=$d argmax_agree=$am"
  uniq=$(for _ in 1 2 3 4 5; do bias "$f" "$ids" false; done | sort -u | wc -l | tr -d ' ')
  echo "  B x5 (cache_prompt=false): distinct outputs=$uniq"
  bc=$(for _ in 1 2 3; do bias "$f" "$ids" true; done | sort -u)
  echo "  B x3 (cache_prompt=true): distinct=$(wc -l <<<"$bc" | tr -d ' ') equal_to_false=$([ "$bc" = "$b" ] && echo yes || echo no)"
  ts=()
  for _ in 1 2 3 4 5; do
    t0=$(ms); bias "$f" "$ids" false >/dev/null; t1=$(ms); ts+=($((t1 - t0)))
  done
  med=$(printf '%s\n' "${ts[@]}" | sort -n | sed -n 3p)
  echo "  median ms per B call (5 runs, includes httpie/jq startup)=$med; prompt bytes=$(wc -c <"$f" | tr -d ' ')"
done
echo "OVERALL max|dp|=$maxd"
