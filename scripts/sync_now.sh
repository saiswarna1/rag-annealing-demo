#!/usr/bin/env bash
# Sync now: ask the RUNNING app to check data/raw/ immediately, wait until it
# has finished, then show every document and its status.
#
#   ./scripts/sync_now.sh          sync, then show the list
#   ./scripts/sync_now.sh --wait   also wait until every PDF/image has been OCR'd
#
# Syncing only ever happens inside the app. If the app is not running, this
# script does nothing and says so. Files that failed before are retried.
set -u

API="${RAG_API:-http://localhost:8000}"
WAIT_OCR=false
[ "${1:-}" = "--wait" ] && WAIT_OCR=true
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT

json() {  # json <python expression on "d"> - evaluated on the last API answer
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$TMP" "$1"
}

fetch_status() {
  if ! curl -s -f -o "$TMP" --max-time 5 "$API/api/knowledge"; then
    echo; echo "The app stopped. Start it again with: docker compose up -d"
    exit 1
  fi
}

code=$(curl -s -o "$TMP" -w '%{http_code}' --max-time 5 -X POST "$API/api/knowledge/sync")
if [ "$code" = "000" ]; then
  echo "The app is not running - nothing was synced."
  echo "Start it with:  docker compose up -d"
  exit 1
fi
if [ "$code" != "202" ]; then
  echo "The app did not start a sync (HTTP $code):"
  cat "$TMP"; echo
  exit 1
fi

target=$(json 'd["done_when_completed_runs"]')
printf "Syncing data/raw/ "
for _ in $(seq 1 1800); do  # wait up to 30 minutes
  fetch_status
  [ "$(json 'd["completed_runs"] >= '"$target")" = "True" ] && break
  printf "."
  sleep 1
done
echo " done"

if $WAIT_OCR; then
  last=""
  for _ in $(seq 1 7200); do  # up to 2 hours
    fetch_status
    left=$(json 'sum(f["status"] in ("waiting_ocr", "ocr_running", "processing") for f in d["files"])')
    [ "$left" = "0" ] && break
    now=$(json '(lambda c: "OCR: %s%s (%s, %s s)" % (c["name"], " " + c["pages"] if c.get("pages") else "", c["state"], c["seconds"]) if c else "OCR: starting")(d["ocr"]["current"])')
    line="$now - $left document(s) left"
    if [ "$line" != "$last" ]; then printf "\r%-100s" "$line"; last="$line"; fi
    sleep 2
  done
  [ -n "$last" ] && printf "\r%-100s\r" "" && echo "OCR finished."
fi

python3 - "$TMP" <<'EOF'
import json, sys

status = json.load(open(sys.argv[1]))
run = status.get("last_run") or {}
ocr_part = f", {run['ocr']} in OCR" if run.get("ocr") else ""
print(f"\nLast sync: {run.get('indexed', 0)} indexed, {run.get('unchanged', 0)} unchanged, "
      f"{run.get('removed', 0)} removed, {run.get('failed', 0)} failed, "
      f"{run.get('waiting', 0)} still copying{ocr_part} ({run.get('seconds', 0):.1f} s)")
if run.get("stopped"):
    print(f"Stopped early: {run['stopped']}")

files = status["files"]
if not files:
    ocr = status.get("ocr", {}).get("enabled")
    print("\ndata/raw/ is empty - copy .txt .md .docx or .pdf files into it"
          + (" (images too: OCR is on)." if ocr else "."))
    sys.exit(0)

print(f"\n{'STATUS':<12} {'CHUNKS':>6}  FILE")
for f in files:
    chunks = f["chunks"] if f["status"] == "ready" else "-"
    print(f"{f['status']:<12} {chunks:>6}  {f['name']}")
    if f.get("error"):
        print(f"{'':21}-> {f['error']}")

t = status["totals"]
in_ocr = t.get("waiting_ocr", 0) + t.get("ocr_running", 0)
print(f"\nTotal: {t['files']} files, {t.get('ready', 0)} ready, {t.get('failed', 0)} failed, "
      + (f"{in_ocr} in OCR, " if in_ocr else "") + f"{t['chunks']} chunks searchable")
if in_ocr:
    print("Documents in OCR become searchable by themselves when it finishes.\n"
          "To watch until then:  ./scripts/sync_now.sh --wait")
EOF
