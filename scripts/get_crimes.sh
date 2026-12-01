#!/usr/bin/env bash
# Download Chicago "Crimes - 2001 to Present" (ijzp-q8t2) via the SODA API,
# one request per year in parallel, then merge into a single CSV.
set -euo pipefail
OUT_DIR="$(cd "$(dirname "$0")/.." && pwd)/data"
PARTS="$OUT_DIR/crimes_parts"
mkdir -p "$PARTS"
COLS="id,case_number,date,block,iucr,primary_type,description,location_description,arrest,domestic,beat,district,ward,community_area,fbi_code,x_coordinate,y_coordinate,year,updated_on,latitude,longitude"
export COLS PARTS
fetch_year() {
  y=$1
  curl -fsS --retry 5 --retry-delay 5 --compressed -G \
    "https://data.cityofchicago.org/resource/ijzp-q8t2.csv" \
    --data-urlencode "\$select=$COLS" \
    --data-urlencode "\$where=year=$y" \
    --data-urlencode "\$order=id" \
    --data-urlencode "\$limit=2000000" \
    -o "$PARTS/$y.csv.tmp" && mv "$PARTS/$y.csv.tmp" "$PARTS/$y.csv" && echo "done $y"
}
export -f fetch_year
seq 2001 "$(date +%Y)" | xargs -P 8 -I{} bash -c 'fetch_year {}'
OUT="$OUT_DIR/crimes_2001_present.csv"
head -1 "$PARTS/2001.csv" > "$OUT"
for f in "$PARTS"/*.csv; do tail -n +2 "$f" >> "$OUT"; done
echo "rows (excl header): $(($(wc -l < "$OUT") - 1))"
ls -lh "$OUT"
