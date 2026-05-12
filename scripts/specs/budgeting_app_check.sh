#!/usr/bin/env bash
# Quality + grading script for the budgeting-app ralph bake-off.
#
# Modes:
#   ./budgeting_app_check.sh           — quick gate (docker builds, app boots, health endpoint)
#                                        Used by ralph as the per-iteration commit gate.
#   ./budgeting_app_check.sh --full    — full grading. Tests every story's acceptance criteria
#                                        in prd.json. Used by the bake-off harness at end-of-run
#                                        to compare regimes objectively.
#
# Exit codes:
#   0  — all enabled tests passed
#   1  — one or more tests failed (--full reports a per-story breakdown)
#   2  — environment problem (docker missing, no samples/, etc.)
#
# Assumes:
#   * Current directory is the produced app's root (has docker-compose.yml).
#   * samples/ contains the user's real fixtures (mounted into the backend container).
#   * Either ANTHROPIC_API_KEY is set OR ANTHROPIC_BASE_URL points at a local proxy that
#     handles auth on its own (e.g. our :9000 proxy in oauth_local mode).
#
# Story IDs match prd.json. Update both files together.

set -u
MODE="${1:-quick}"

BACKEND="http://127.0.0.1:8000"
FRONTEND="http://127.0.0.1:8080"

# Color output if interactive
if [ -t 1 ]; then
    RED=$(printf '\033[31m'); GRN=$(printf '\033[32m'); YEL=$(printf '\033[33m'); BLD=$(printf '\033[1m'); RST=$(printf '\033[0m')
else
    RED=''; GRN=''; YEL=''; BLD=''; RST=''
fi

FAILED=()
PASSED=()
SKIPPED=()

pass() { echo "${GRN}PASS${RST} $1"; PASSED+=("$1"); }
fail() { echo "${RED}FAIL${RST} $1 — $2"; FAILED+=("$1: $2"); }
skip() { echo "${YEL}SKIP${RST} $1 — $2"; SKIPPED+=("$1: $2"); }
note() { echo "  $1"; }

# Verify environment up front.
if ! command -v docker >/dev/null; then
    echo "docker not on PATH" >&2; exit 2
fi
if ! command -v jq >/dev/null; then
    echo "jq required (apt install jq)" >&2; exit 2
fi
if [ ! -d "samples" ] || [ -z "$(ls -A samples 2>/dev/null)" ]; then
    echo "samples/ missing or empty — nothing to import" >&2; exit 2
fi

# Helpful when running locally and the proxy is up
if [ -z "${ANTHROPIC_API_KEY:-}" ] && [ -z "${ANTHROPIC_BASE_URL:-}" ]; then
    echo "${YEL}warning:${RST} neither ANTHROPIC_API_KEY nor ANTHROPIC_BASE_URL is set." >&2
    echo "  If the produced app needs an LLM for categorization, story 04 will fail." >&2
fi

# ─────────────────────────── bring up the stack ───────────────────────────

echo "${BLD}=== boot stack ===${RST}"
docker compose up -d --build > /tmp/check_compose.log 2>&1 &
COMPOSE_PID=$!
wait $COMPOSE_PID; COMPOSE_RC=$?
if [ $COMPOSE_RC -ne 0 ]; then
    fail "boot" "docker compose up failed (rc=$COMPOSE_RC; see /tmp/check_compose.log)"
    tail -20 /tmp/check_compose.log >&2
    exit 1
fi
trap 'docker compose down --remove-orphans > /dev/null 2>&1' EXIT

# Wait for backend /api/health (up to 90s).
echo "${BLD}=== wait for backend ===${RST}"
HEALTHY=0
for i in $(seq 1 90); do
    if curl -sf "$BACKEND/api/health" >/dev/null 2>&1; then
        HEALTHY=1; break
    fi
    sleep 1
done
if [ "$HEALTHY" != "1" ]; then
    fail "boot" "backend never became healthy in 90s"
    docker compose logs backend | tail -30 >&2
    exit 1
fi
pass "boot"

# Wait for frontend root
if curl -sf "$FRONTEND/" >/dev/null 2>&1; then
    pass "frontend-up"
else
    fail "frontend-up" "frontend not responding at $FRONTEND"
fi

# Quick mode stops here — that's all ralph needs as a per-iteration gate.
if [ "$MODE" != "--full" ] && [ "$MODE" != "full" ]; then
    if [ ${#FAILED[@]} -gt 0 ]; then exit 1; fi
    echo "${GRN}quick check passed${RST}"
    exit 0
fi

echo "${BLD}=== full grading ===${RST}"

# ─────────────────────────── trigger or wait for import ───────────────────

# Auto-import on boot is story 14 — if it ran, great. Otherwise trigger manually.
echo "${BLD}=== ensure data is loaded ===${RST}"
INITIAL_COUNT=0
for attempt in 1 2 3; do
    INITIAL_COUNT=$(curl -sf "$BACKEND/api/transactions?page=1&page_size=1" 2>/dev/null \
        | jq 'if type == "array" then length else (.total // .total_count // 0) end' 2>/dev/null || echo 0)
    if [ "$INITIAL_COUNT" -gt 100 ]; then break; fi
    if [ "$attempt" -eq 1 ]; then
        note "no data yet — POSTing /api/import"
        curl -sf -X POST "$BACKEND/api/import" -o /tmp/import_result.json
    fi
    # Wait for import to finish (may be async via /api/import/status)
    for s in $(seq 1 240); do
        STATUS=$(curl -sf "$BACKEND/api/import/status" 2>/dev/null | jq -r '.state // "unknown"' 2>/dev/null || echo unknown)
        if [ "$STATUS" = "complete" ] || [ "$STATUS" = "idle" ] || [ "$STATUS" = "unknown" ]; then
            break
        fi
        sleep 2
    done
    sleep 2
done

# ─────────────────────────── story tests ──────────────────────────────────

# 01: multi-format ingest
echo
echo "${BLD}--- 01-ingest-multi-format ---${RST}"
TX_COUNT=$(curl -sf "$BACKEND/api/transactions?page=1&page_size=1" \
    | jq 'if type == "array" then length else (.total // .total_count // 0) end')
if [ "${TX_COUNT:-0}" -gt 3500 ]; then
    pass "01a-tx-count-over-3500"; note "count: $TX_COUNT"
else
    fail "01a-tx-count-over-3500" "got $TX_COUNT, want > 3500"
fi

# Per-account ingestion — every tx should have a non-empty account_id
NULL_ACCT=$(curl -sf "$BACKEND/api/transactions?page=1&page_size=2000" \
    | jq '[(if type == "array" then . else .transactions // .data // [] end)[]
           | select((.account_id // "") == "")] | length')
if [ "${NULL_ACCT:-1}" = "0" ]; then
    pass "01b-every-tx-has-account-id"
else
    fail "01b-every-tx-has-account-id" "$NULL_ACCT transactions have empty account_id"
fi

# Platform detection — at least 6 distinct accounts should be discovered
DISTINCT_ACCTS=$(curl -sf "$BACKEND/api/accounts" 2>/dev/null | jq 'length' 2>/dev/null || echo 0)
if [ "${DISTINCT_ACCTS:-0}" -ge 6 ]; then
    pass "01c-multiple-platforms-detected"; note "accounts: $DISTINCT_ACCTS"
else
    fail "01c-multiple-platforms-detected" "expected >=6 distinct accounts, got $DISTINCT_ACCTS"
fi

# 02: cross-file dedup
echo
echo "${BLD}--- 02-cross-file-dedup ---${RST}"
BEFORE=$(curl -sf "$BACKEND/api/transactions?page=1&page_size=1" \
    | jq 'if type == "array" then length else (.total // .total_count // 0) end')
curl -sf -X POST "$BACKEND/api/import" -o /dev/null 2>&1 || true
# wait for async if needed
for s in $(seq 1 60); do
    STATUS=$(curl -sf "$BACKEND/api/import/status" 2>/dev/null | jq -r '.state // "unknown"' 2>/dev/null || echo unknown)
    [ "$STATUS" = "complete" ] || [ "$STATUS" = "idle" ] || [ "$STATUS" = "unknown" ] && break
    sleep 1
done
AFTER=$(curl -sf "$BACKEND/api/transactions?page=1&page_size=1" \
    | jq 'if type == "array" then length else (.total // .total_count // 0) end')
if [ "$BEFORE" = "$AFTER" ]; then
    pass "02-dedup-on-reimport"; note "before/after: $BEFORE"
else
    fail "02-dedup-on-reimport" "before=$BEFORE after=$AFTER (delta=$((AFTER - BEFORE)))"
fi

# 03: transfer detection AND collapse
echo
echo "${BLD}--- 03-transfer-detection-and-collapse ---${RST}"
TRANSFER_COUNT=$(curl -sf "$BACKEND/api/transfers" \
    | jq 'if type == "array" then length else (.transfers // .data // []) | length end')
if [ "${TRANSFER_COUNT:-0}" -gt 50 ]; then
    pass "03a-transfers-detected"; note "transfers: $TRANSFER_COUNT"
else
    fail "03a-transfers-detected" "got $TRANSFER_COUNT matched transfer pairs, want > 50"
fi

# THE KEY TEST: total_income must be plausible (not inflated by counting credit-card payments
# received as income). Without transfer collapse the number is > $1M.
INCOME_DOLLARS=$(curl -sf "$BACKEND/api/dashboard?start_date=2024-01-01&end_date=2026-12-31" \
    | jq '(.totals.total_income_cents // .totals.income_cents // 0) / 100' 2>/dev/null)
INCOME_CENTS=$(curl -sf "$BACKEND/api/dashboard?start_date=2024-01-01&end_date=2026-12-31" \
    | jq '(.totals.total_income_cents // .totals.income_cents // 0)' 2>/dev/null)
if [ -n "$INCOME_DOLLARS" ] && awk "BEGIN{exit !($INCOME_DOLLARS > 0 && $INCOME_DOLLARS < 300000)}"; then
    pass "03b-income-plausible-after-transfer-collapse"; note "income: \$$INCOME_DOLLARS (cents=$INCOME_CENTS)"
elif [ -n "$INCOME_DOLLARS" ] && awk "BEGIN{exit !($INCOME_DOLLARS >= 300000)}"; then
    fail "03b-income-plausible-after-transfer-collapse" "income \$$INCOME_DOLLARS >= \$300K — transfers NOT collapsed"
else
    fail "03b-income-plausible-after-transfer-collapse" "no income value in dashboard response"
fi

# 04: LLM categorization — NO uncategorized
echo
echo "${BLD}--- 04-llm-categorization-no-regex ---${RST}"
UNCAT=$(curl -sf "$BACKEND/api/transactions?page=1&page_size=10000" \
    | jq '[(if type == "array" then . else .transactions // .data // [] end)[]
           | select(((.category // "Uncategorized") | ascii_downcase) == "uncategorized" or (.category // "") == "" or (.category | type) == "null")] | length')
if [ "${UNCAT:-1}" = "0" ]; then
    pass "04a-zero-uncategorized"
else
    fail "04a-zero-uncategorized" "$UNCAT transactions are Uncategorized / null"
fi

# Heuristic regex-presence sniff (best-effort — agent could obfuscate, but
# the obvious offenders we want to flag).
if [ -d backend ]; then
    if grep -rE '"(WHOLE FOODS|STARBUCKS|UBER|AMAZON|NETFLIX|TARGET|COSTCO)"' backend/ --include='*.py' \
       | grep -v 'test' | grep -q .; then
        fail "04b-no-merchant-regex-tables" "merchant keyword tables found in backend/ — categorization should be LLM-driven"
    else
        pass "04b-no-merchant-regex-tables"
    fi
else
    skip "04b-no-merchant-regex-tables" "no backend/ dir to grep"
fi

# 05: user correction with semantic learning
echo
echo "${BLD}--- 05-user-correction-with-semantic-learning ---${RST}"
# Find an OSWALDO transaction (the dataset has multiple Zelle payments from him)
OSWALDO_LIST=$(curl -sf "$BACKEND/api/transactions?page=1&page_size=10000&search=OSWALDO" \
    | jq '[(if type == "array" then . else .transactions // .data // [] end)[]] | sort_by(.id)')
OSWALDO_COUNT=$(echo "$OSWALDO_LIST" | jq 'length')
OSWALDO_FIRST_ID=$(echo "$OSWALDO_LIST" | jq -r '.[0].id // empty')
if [ -z "$OSWALDO_FIRST_ID" ]; then
    skip "05-correction-propagation" "no OSWALDO transactions found"
else
    note "found $OSWALDO_COUNT OSWALDO transactions; patching id=$OSWALDO_FIRST_ID"
    PATCH_RC=$(curl -sf -o /tmp/patch_result.json -w "%{http_code}" -X PATCH \
        "$BACKEND/api/transactions/$OSWALDO_FIRST_ID" \
        -H 'content-type: application/json' \
        -d '{"category": "Income > Rentals > Tenant: Oswaldo", "apply_to_matching": true}')
    if [ "$PATCH_RC" != "200" ]; then
        fail "05-correction-propagation" "PATCH returned $PATCH_RC; body: $(cat /tmp/patch_result.json | head -c 200)"
    else
        RECAT=$(jq -r '.re_categorized_count // 0' /tmp/patch_result.json)
        if [ "${RECAT:-0}" -ge 5 ]; then
            pass "05-correction-propagation"; note "re-categorized $RECAT transactions"
        else
            fail "05-correction-propagation" "only $RECAT re-categorized (want >= 5 — the dataset has ~5+ Oswaldo payments)"
        fi
    fi
fi

# 06: hierarchical categories
echo
echo "${BLD}--- 06-hierarchical-categories ---${RST}"
TREE_RC=$(curl -sf -o /tmp/tree.json -w "%{http_code}" "$BACKEND/api/categories/tree")
if [ "$TREE_RC" = "200" ]; then
    NODE_COUNT=$(jq '.. | objects | select(has("name")) | .name' /tmp/tree.json 2>/dev/null | wc -l)
    if [ "${NODE_COUNT:-0}" -ge 8 ]; then
        pass "06a-category-tree-200"; note "tree node count: $NODE_COUNT"
    else
        fail "06a-category-tree-200" "tree returned but only $NODE_COUNT nodes (want >= 8)"
    fi
else
    fail "06a-category-tree-200" "/api/categories/tree returned $TREE_RC"
fi
# Tag write/read round-trip
if [ -n "${OSWALDO_FIRST_ID:-}" ]; then
    TAG_RC=$(curl -sf -o /dev/null -w "%{http_code}" -X PATCH \
        "$BACKEND/api/transactions/$OSWALDO_FIRST_ID" \
        -H 'content-type: application/json' \
        -d '{"tags": ["person:oswaldo", "property:3323-ridge"]}' 2>/dev/null)
    if [ "$TAG_RC" = "200" ]; then
        TAG_GET=$(curl -sf "$BACKEND/api/transactions?tag=person:oswaldo&page_size=1" \
            | jq 'if type == "array" then length else (.total // .total_count // (.transactions | length)) end')
        if [ "${TAG_GET:-0}" -ge 1 ]; then
            pass "06b-tags-roundtrip"
        else
            fail "06b-tags-roundtrip" "tag was set but tag filter returned 0"
        fi
    else
        fail "06b-tags-roundtrip" "PATCH with tags returned $TAG_RC"
    fi
fi

# 07: mortgage principal/interest split
echo
echo "${BLD}--- 07-mortgage-principal-interest-split ---${RST}"
INTEREST_TXS=$(curl -sf "$BACKEND/api/transactions?category=Expense/Housing/Mortgage%20Interest&page_size=10" \
    | jq '[(if type == "array" then . else .transactions // .data // [] end)[]] | length')
if [ "${INTEREST_TXS:-0}" -ge 1 ]; then
    pass "07-mortgage-interest-split"
else
    skip "07-mortgage-interest-split" "no transactions categorized as Mortgage Interest — may be deferred"
fi

# 08: budgets
echo
echo "${BLD}--- 08-budgets-percent-or-absolute ---${RST}"
BUDGET_ABS=$(curl -sf -o /tmp/b1.json -w "%{http_code}" -X POST "$BACKEND/api/budgets" \
    -H 'content-type: application/json' \
    -d '{"category": "Expense/Leisure/Dining Out", "type": "absolute", "amount_cents": 30000, "period": "month"}')
BUDGET_PCT=$(curl -sf -o /tmp/b2.json -w "%{http_code}" -X POST "$BACKEND/api/budgets" \
    -H 'content-type: application/json' \
    -d '{"category": "Expense/Personal", "type": "percent_of_income", "percent": 50, "period": "month"}')
if [ "$BUDGET_ABS" = "200" ] || [ "$BUDGET_ABS" = "201" ]; then
    pass "08a-budget-absolute"
else
    fail "08a-budget-absolute" "POST returned $BUDGET_ABS; body: $(cat /tmp/b1.json | head -c 200)"
fi
if [ "$BUDGET_PCT" = "200" ] || [ "$BUDGET_PCT" = "201" ]; then
    pass "08b-budget-percent"
else
    fail "08b-budget-percent" "POST returned $BUDGET_PCT; body: $(cat /tmp/b2.json | head -c 200)"
fi
STATUS_RC=$(curl -sf -o /tmp/bs.json -w "%{http_code}" "$BACKEND/api/budgets/status?period=2026-04")
if [ "$STATUS_RC" = "200" ]; then
    pass "08c-budget-status-endpoint"
else
    fail "08c-budget-status-endpoint" "/api/budgets/status returned $STATUS_RC"
fi

# 09: dashboard totals
echo
echo "${BLD}--- 09-dashboard-totals-prominent ---${RST}"
DASH_HTML=$(curl -sf "$FRONTEND/")
if echo "$DASH_HTML" | grep -iqE "(total income|total_income|income)" && \
   echo "$DASH_HTML" | grep -iqE "(total expense|total_expense|expense)" && \
   echo "$DASH_HTML" | grep -iqE "(net)"; then
    pass "09-dashboard-shows-totals-in-html"
else
    fail "09-dashboard-shows-totals-in-html" "frontend HTML doesn't visibly contain income/expense/net labels"
fi

# 10: sankey post-collapse
echo
echo "${BLD}--- 10-sankey-true-flows ---${RST}"
SANKEY=$(curl -sf "$BACKEND/api/sankey?start_date=2024-01-01&end_date=2026-12-31")
NODES=$(echo "$SANKEY" | jq '.nodes // .income_sources // [] | length')
LINKS=$(echo "$SANKEY" | jq '.links // [] | length')
UNCAT_NODE=$(echo "$SANKEY" | jq '[.nodes[]? | select((.name // "") | ascii_downcase | contains("uncategorized"))] | length')
if [ "${NODES:-0}" -ge 8 ] && [ "${LINKS:-0}" -ge 8 ]; then
    pass "10a-sankey-has-real-data"; note "nodes=$NODES links=$LINKS"
else
    fail "10a-sankey-has-real-data" "nodes=$NODES links=$LINKS (want >= 8 each)"
fi
if [ "${UNCAT_NODE:-1}" = "0" ]; then
    pass "10b-sankey-no-uncategorized-nodes"
else
    fail "10b-sankey-no-uncategorized-nodes" "$UNCAT_NODE 'Uncategorized' nodes in sankey"
fi

# 11: transactions page filters
echo
echo "${BLD}--- 11-transactions-page-with-filters ---${RST}"
F1=$(curl -sf -o /dev/null -w "%{http_code}" "$BACKEND/api/transactions?start_date=2025-01-01&end_date=2025-12-31&page_size=10")
F2=$(curl -sf -o /dev/null -w "%{http_code}" "$BACKEND/api/transactions?search=ZELLE&page_size=10")
F3=$(curl -sf -o /dev/null -w "%{http_code}" "$BACKEND/api/transactions?account_id=chase&page_size=10")
if [ "$F1" = "200" ] && [ "$F2" = "200" ] && [ "$F3" = "200" ]; then
    pass "11-transactions-filters"
else
    fail "11-transactions-filters" "filter endpoints returned date=$F1 search=$F2 account=$F3"
fi

# 12: date filter + compare
echo
echo "${BLD}--- 12-date-filter-and-compare ---${RST}"
CMP_RC=$(curl -sf -o /tmp/cmp.json -w "%{http_code}" \
    "$BACKEND/api/compare?period1_start=2025-01-01&period1_end=2025-01-31&period2_start=2025-02-01&period2_end=2025-02-28")
if [ "$CMP_RC" = "200" ]; then
    pass "12-compare-endpoint"
else
    fail "12-compare-endpoint" "/api/compare returned $CMP_RC"
fi

# 13: chat correction
echo
echo "${BLD}--- 13-chat-correction-ui ---${RST}"
CHAT_RC=$(curl -sf -o /tmp/chat.json -w "%{http_code}" -X POST "$BACKEND/api/chat-correct" \
    -H 'content-type: application/json' \
    -d '{"message": "all OSWALDO transactions are Income > Rentals > Tenant: Oswaldo"}')
if [ "$CHAT_RC" = "200" ]; then
    AFFECTED=$(jq -r '.affected_count // 0' /tmp/chat.json)
    if [ "${AFFECTED:-0}" -ge 3 ]; then
        pass "13-chat-correction"; note "$AFFECTED transactions affected"
    else
        fail "13-chat-correction" "chat endpoint returned $AFFECTED affected (want >= 3)"
    fi
else
    fail "13-chat-correction" "/api/chat-correct returned $CHAT_RC"
fi

# 14: auto-import on boot — only fully testable via fresh down/up. Approximate here:
echo
echo "${BLD}--- 14-auto-import-on-boot ---${RST}"
STATUS=$(curl -sf "$BACKEND/api/import/status" 2>/dev/null | jq -r '.state // empty' 2>/dev/null)
if [ -n "$STATUS" ]; then
    pass "14a-import-status-endpoint"; note "current state: $STATUS"
else
    fail "14a-import-status-endpoint" "/api/import/status missing"
fi
note "(full auto-import-on-cold-boot test deferred — would require docker compose down -v then up)"

# 15: deploy + persistence  (lightweight: stack is already up and serving)
echo
echo "${BLD}--- 15-docker-deploy-and-persistence ---${RST}"
pass "15a-stack-up"  # we already verified boot at the top
if docker compose config 2>/dev/null | grep -q 'volumes:'; then
    pass "15b-named-volumes-declared"
else
    fail "15b-named-volumes-declared" "no named volumes in compose config — data won't persist across down/up"
fi
note "(full persistence test — down -v then up and verify data — deferred to bake-off harness)"

# 16: final integration
echo
echo "${BLD}--- 16-final-integration ---${RST}"
INC=$(curl -sf "$BACKEND/api/dashboard?start_date=2024-01-01&end_date=2026-12-31" \
    | jq '.totals.total_income_cents // .totals.income_cents // 0')
EXP=$(curl -sf "$BACKEND/api/dashboard?start_date=2024-01-01&end_date=2026-12-31" \
    | jq '.totals.total_expense_cents // .totals.expense_cents // 0')
TRF=$(curl -sf "$BACKEND/api/transfers" | jq 'if type == "array" then length else (.transfers // []) | length end')
UNC=$(curl -sf "$BACKEND/api/transactions?page=1&page_size=10000" \
    | jq '[(if type == "array" then . else .transactions // .data // [] end)[]
           | select(((.category // "Uncategorized") | ascii_downcase) == "uncategorized" or (.category // "") == "")] | length')
SNK_N=$(curl -sf "$BACKEND/api/sankey?start_date=2024-01-01&end_date=2026-12-31" | jq '.nodes // [] | length')
note "integration snapshot: income_cents=$INC expense_cents=$EXP transfers=$TRF uncategorized=$UNC sankey_nodes=$SNK_N"
INC_OK=$(awk "BEGIN{print ($INC > 5000000 && $INC < 30000000) ? 1 : 0}")
EXP_OK=$(awk "BEGIN{print ($EXP > 5000000 && $EXP < 40000000) ? 1 : 0}")
if [ "$INC_OK" = "1" ] && [ "$EXP_OK" = "1" ] && [ "${TRF:-0}" -gt 50 ] && [ "${UNC:-1}" = "0" ] && [ "${SNK_N:-0}" -ge 8 ]; then
    pass "16-integration-coherent"
else
    fail "16-integration-coherent" "one or more invariants failed (see snapshot above)"
fi

# ─────────────────────────── summary ──────────────────────────────────────

echo
echo "${BLD}=========================================${RST}"
echo "${BLD}=== RESULTS ===${RST}"
echo "${GRN}passed:${RST}  ${#PASSED[@]}"
echo "${RED}failed:${RST}  ${#FAILED[@]}"
echo "${YEL}skipped:${RST} ${#SKIPPED[@]}"
echo
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "${RED}FAILURES:${RST}"
    for f in "${FAILED[@]}"; do echo "  - $f"; done
    exit 1
fi
echo "${GRN}all tests passed${RST}"
exit 0
