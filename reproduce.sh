#!/bin/sh
# Rebuild every table, number and figure of the paper from the stored results (no GPU needed).
# Output: out/tables/*.tex, out/numbers.md, out/revision_results.md, out/figures/*.{pdf,png}
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
export YZ_REVIZYON=1   # main experiment: Qwen3.5-27B and Granite from the full-design runs of the revision
mkdir -p out
YZ_TABLO_CIK=out/tables "$PY" kod/makale_tablolar.py
YZ_REV_TABLO_CIK=out/tables "$PY" kod/revizyon_tablolar.py
YZ_SAYI_CIK=out/numbers.md "$PY" kod/makale_sayilar.py
YZ_SONUC_MD=out/revision_results.md "$PY" kod/revizyon_analiz.py > /dev/null
YZ_SEKIL_CIK=out/figures "$PY" kod/kbs_sekiller.py
echo "done: out/"
