#!/usr/bin/env bash
# LDA-1B 실행용 가중치. 이 노드에서는 curl / python-ssl 이 막혀 있어 wget 을 쓴다.
# 한 파일이 실패해도 전체가 죽지 않고, 이어받기와 크기 검증을 한다.
DEST="${DEST:-/home/khj20343/TTT_world/pretrained}"  # 대용량은 /home
TOKEN_FILE="${TOKEN_FILE:-$HOME/.cache/huggingface/token}"
AUTH=()
[ -s "$TOKEN_FILE" ] && AUTH=(--header="Authorization: Bearer $(tr -d '\n' < "$TOKEN_FILE")")

fail=0

dl_repo () {                      # $1=repo  $2=하위 디렉터리
  local repo="$1" out="$DEST/$2"
  mkdir -p "$out"
  echo "[*] $repo -> $out"

  local manifest
  manifest=$(wget -qO- "${AUTH[@]}" "https://huggingface.co/api/models/${repo}?blobs=true") || {
    echo "    !! 매니페스트 조회 실패"; fail=1; return; }

  echo "$manifest" | python3 -c "
import json,sys
for f in json.load(sys.stdin).get('siblings',[]):
    if f['rfilename'] != '.gitattributes':
        print(f['rfilename'], f.get('size') or 0)
" | while read -r name size; do
        local_path="$out/$name"
        if [ -f "$local_path" ] && [ "$size" -gt 0 ] && [ "$(stat -c%s "$local_path")" -eq "$size" ]; then
          echo "    ok   $name"
          continue
        fi
        mkdir -p "$(dirname "$local_path")"
        echo "    get  $name ($((size/1000000)) MB)"
        wget -q --continue --tries=5 --timeout=60 "${AUTH[@]}" \
             -O "$local_path" "https://huggingface.co/${repo}/resolve/main/${name}" \
          || echo "    !! 실패: $name"
        # 0바이트로 남은 실패 파일은 지운다 (다음 실행에서 재시도되도록)
        [ -s "$local_path" ] || rm -f "$local_path"
      done
}

for spec in "$@"; do
  dl_repo "${spec%%:*}" "${spec##*:}"
done

echo "완료. 용량:"; du -sh "$DEST"/* 2>/dev/null
exit $fail
