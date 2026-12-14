#!/usr/bin/env bash
# Stream orcarouter/Qwen4-35B-A3B-abliterated (BF16, 113.7 GB) from HF to telesto NAS.
# Token stays on ronin28 (FDE) — authenticated curl here, bytes piped over ssh.
# Resumable: skips files already at expected size; retries partials via .part files.
set -u
REPO="orcarouter/Qwen4-35B-A3B-abliterated"
DEST_DIR="/NAS/models-telesto/orcarouter/Qwen4-35B-A3B-abliterated"
SIZES="/tmp/orca_sizes.txt"
LOG="/tmp/orca_dl.log"

TOK=$(pass show hf/ronin48llc-api-token 2>/dev/null || pass show hf/api-key)
[ -n "$TOK" ] || { echo "FATAL: no HF token in pass"; exit 1; }
curl_auth() { curl -sfL --retry 3 --config <(printf 'header = "Authorization: Bearer %s"\n' "$TOK") "$@"; }

echo "$(date -Is) waiting for gate to open on $REPO (polling every 60s)"
until curl_auth -o /dev/null -w '%{http_code}' "https://huggingface.co/$REPO/resolve/main/config.json" 2>/dev/null | grep -q 200; do
  sleep 60
done
echo "$(date -Is) GATE OPEN — starting download"

ssh -n telesto "mkdir -p '$DEST_DIR'"
fail=0
while IFS=$'\t' read -r exp f; do
  [ -z "$f" ] && continue
  ssh -n telesto "mkdir -p '$DEST_DIR/$(dirname "$f")'"
  cur=$(ssh -n telesto "stat -c %s '$DEST_DIR/$f'" 2>/dev/null || echo -1)
  if [ "$cur" = "$exp" ] && [ "$exp" != "0" ]; then
    echo "$(date -Is) SKIP $f (complete)"
    continue
  fi
  echo "$(date -Is) GET  $f ($exp bytes)"
  ok=0
  for attempt in 1 2 3 4 5; do
    if curl_auth "https://huggingface.co/$REPO/resolve/main/$f" \
        | ssh telesto "cat > '$DEST_DIR/$f.part'"; then
      got=$(ssh -n telesto "stat -c %s '$DEST_DIR/$f.part'" 2>/dev/null || echo -1)
      if [ "$got" = "$exp" ]; then
        ssh -n telesto "mv '$DEST_DIR/$f.part' '$DEST_DIR/$f'"
        ok=1; break
      else
        echo "$(date -Is)   size mismatch ($got != $exp), retry $attempt"
      fi
    else
      echo "$(date -Is)   curl failed, retry $attempt"
    fi
    sleep 10
  done
  [ "$ok" = 1 ] || { echo "$(date -Is) FAILED $f"; fail=1; }
done < "$SIZES"

if [ "$fail" = 0 ]; then
  echo "$(date -Is) all files complete — computing SHA256SUMS on telesto"
  ssh -n telesto "cd '$DEST_DIR' && find . -type f ! -name 'SHA256SUMS' ! -name 'dl.py' ! -name 'dl.log' ! -name '*.part' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS && du -sh . && ls -l | head -8"
  echo "$(date -Is) ALLDONE"
else
  echo "$(date -Is) DONE WITH FAILURES — rerun this script to resume"
fi
