# Personal Budgeting & Cash-Flow App

Build a self-contained personal-finance app that ingests real exports from multiple
financial institutions, deduplicates overlapping data, recognizes inter-account transfers
(so paying off a credit card doesn't double-count), categorizes transactions hierarchically
with multi-dimensional tags, and visualizes income vs expenditure with a Sankey-style
money-flow diagram.

**Hard isolation rule.** Do all work strictly within the current working directory. Do not
read from, write to, or list any path outside cwd. Do not reference `/home/k/`, `/tmp/`,
or other previous run directories. Trust only what's in this directory plus what
`docker compose up` brings online.

The user's real exports are already in `samples/` (see "Real input files" below). Do NOT
generate fake CSVs. Inspect the actual files before writing import code — the schemas
genuinely differ across platforms and across years for the same platform.

---

## Real input files (`samples/`)

You'll find a heterogeneous dump that the user produced as a one-time historical bulk. From
this point on the user will drop one new file per institution per month into this folder.

You must auto-detect the platform AND the account ID from each file. Filename hints are
useful (e.g. `Chase9944` → Chase, account ending 9944), but the source of truth is the file
contents.

### Formats present in this dump

(Look at the actual files; this is just a reference.)

1. **Cash App** — `cash_app_report_*.csv`. Header:
   `"Date","Transaction ID","Transaction Type","Currency","Amount","Fee","Net Amount","Asset Type","Asset Price","Asset Amount","Status","Notes","Name of sender/receiver","Account"`.
   Negative `Amount` = outflow. Internal Cash-App-to-bank transfers show `Transaction Type=Withdrawal` with `Notes=Cash Out` and `Account="Checking 3865"` — the destination account is in `Account`.

2. **Chase credit cards** — `Chase1236_*`, `Chase9944_*`. Header:
   `Transaction Date,Post Date,Description,Category,Type,Amount,Memo`.
   Negative amount = charge (outflow). `Type=Payment` is a credit-card payoff (transfer in
   from a checking account). Has Chase's own pre-baked `Category` — useful but not authoritative.

3. **Chase checking** — `Chase4573_*`. Header:
   `Details,Posting Date,Description,Amount,Type,Balance,Check or Slip #`.
   `Details` ∈ {DEBIT, CREDIT}. `Type` ∈ {ACH_DEBIT, ACH_CREDIT, ACCT_XFER, CHASE_TO_PARTNERFI,
   DEBIT_CARD, MISC_DEBIT, ...}. `ACCT_XFER` rows are inter-account transfers — descriptions
   like `Online Transfer ... from BofA checking ########3865`.

4. **Chase loan / mortgage** — `Chase3600_*`. Same header as Chase checking. `Type=LOAN_PMT`
   for mortgage payments. Descriptions like `ONLINE PAYMENT ... TO HMG 5476`.

5. **US Bank checking** — `Checking - 3262_*.csv`. Header:
   `"Date","Transaction","Name","Memo","Amount"`. `Transaction` ∈ {CREDIT, DEBIT}. Three
   files in the dump cover overlapping date ranges of the same account.

6. **BofA-style checking** — `CHK_0197_CURRENT_VIEW.csv`. Header:
   `Status,Date,Description,Debit,Credit`. **Debit and Credit are SEPARATE columns** — only
   one is populated per row. Date format is `MM-DD-YYYY`.

7. **BofA-style multi-section statement** — `stmt.csv`. **First section** is a balance
   summary (`Description,,Summary Amt.`) with rows for `Beginning balance`, `Total credits`,
   `Total debits`, `Ending balance`. **Second section** (after a blank line) is the
   transaction list with header `Date,Description,Amount,Running Bal.`. Skip the first
   section; parse only the second. The starting account balance is in the summary section
   though — capture it for opening-balance bookkeeping.

8. **PayPal** — `paypal-*.CSV`. UTF-8-with-BOM. Header has 15 columns including
   `Date,Time,TimeZone,Name,Type,Status,Currency,Amount,Fees,Total,Exchange Rate,Receipt ID,Balance,Transaction ID,Item Title`.
   Strip the BOM. Combine `Date` + `Time` + `TimeZone` for the timestamp.

9. **Venmo HTML export** — `Venmo.html`. **MHTML/multipart format** (`Saved by Blink`),
   not raw HTML. Best-effort parse: extract `<table>` rows from the HTML body, pull
   transaction lines. If parsing fails, list it in the import warnings and continue — don't
   block ingestion of the rest.

10. **Mortgage amortization** — `*.pdf`. A 2-page PDF with a fixed-format table:
    `Payment Date | Starting Balance | Principal Payment | Interest Payment | Cumulative Principal | Cumulative Interest | Ending Balance`.
    Use `pdftotext -layout` (already on PATH) or pypdf. Store as a separate `amortization`
    table — for each row, you know the principal/interest split for that month's mortgage
    payment. Use this to allocate real-world mortgage outflows: principal portion is a
    transfer (builds equity, NOT a true expense), interest portion is a real `Mortgage
    Interest` expense.

11. **Generic CSV fallback.** For unknown headers, sniff a date column, an amount column
    (or a debit+credit pair), and a description column. Note in import warnings.

### Filename → account ID

Pull the account identifier from the filename when present:
- `Chase9944_*.CSV` → account `Chase ending 9944` (credit card)
- `Chase4573_*.CSV` → account `Chase ending 4573` (checking)
- `Chase3600_*.CSV` → account `Chase ending 3600` (mortgage/loan)
- `Chase1236_*.CSV` → account `Chase ending 1236` (credit card)
- `Checking - 3262_*.csv` → account `US Bank checking 3262`
- `CHK_0197_*.csv` → account `BofA checking 0197` (assume BofA from format)
- `stmt.csv` → look in the multi-section header (no number visible — call it `BofA stmt` and
  let the user rename in the UI)
- `cash_app_report_*.csv` → account `Cash App`
- `paypal-YYYY.CSV` → account `PayPal`
- `Venmo.html` → account `Venmo`

---

## Functional requirements

### 1. Ingestion + cross-file dedup (load-bearing)

Files from the same account often overlap. Example in this dump: Chase9944 has three CSV
exports (1001 / 550 / 445 rows) where the first covers a superset date range. After
ingesting all three, the database must contain ~1001 distinct transactions, not ~1996.

**Dedup key:** `(account_id, posted_date, signed_amount_cents, normalized_description)`
where `normalized_description` lowercases, collapses whitespace, strips store numbers like
`#1234` and `00020693`, removes asterisks and trailing trace numbers, and trims leading
whitespace.

The import endpoint must return per-file:
`{file, platform_detected, account_id, imported, duplicates, skipped, total, warnings: [...]}`.

If a file's header is unrecognized AND the generic fallback can't make sense of it, return
it as a warning rather than crashing.

### 2. Inter-account transfer detection (the headline feature)

A transfer is when money moves between two accounts the user owns. It must NOT count as
income or expense. Detect transfers two ways:

**A. Same-account-pair, opposite-sign matching.** Two transactions in DIFFERENT accounts,
signs opposite, amounts equal, dates within ±2 days, with descriptions hinting at a
transfer. Examples to recognize from this dump:
- `ACCT_XFER` type in Chase + a corresponding deposit in another account
- Cash App `Withdrawal` with `Notes=Cash Out` and `Account="Checking 3865"` ↔ a credit in
  Chase checking 3865 (same date)
- `Online Transfer ... from BofA checking ########3865` (Chase) ↔ a debit in `BofA
  3865` (if ingested)
- `ONLINE PAYMENT ... TO HMG` from Chase checking ↔ credit-card payment received on the
  Chase credit card

**B. Self-evident from `Type` field.** Treat `LOAN_PMT`, `ACCT_XFER`, `Payment` (on credit
cards), and `CHASE_TO_PARTNERFI` as candidate transfers and try to match them.

Matched pairs become a single `Transfer` record with both sides linked. Both sides are
EXCLUDED from income/expense totals. Show matched pairs in a "Transfers" panel.

**Missing-institution detection.** If you find a transfer signal in account A pointing at
account B (e.g. "from BofA 3865") but B isn't in the user's ingested account list, surface
a warning: `"Detected transfers referencing 'BofA 3865' but no such account ingested. Add
its export to track both sides of these transfers."`

### 3. Mortgage principal/interest allocation

When a mortgage outflow is detected (Chase3600 `LOAN_PMT` or a checking `TO HMG` payment),
look up that month in the amortization table. Split the outflow into:
- Principal portion → category `Transfer > Mortgage Principal` (excluded from expenses)
- Interest portion → category `Expense > Housing > Mortgage Interest` (real expense)
If the amortization table doesn't cover that month, allocate the full amount as a transfer
and warn the user.

### 4. Hierarchical, user-extensible categorization

Categories are a TREE. Each transaction has one primary category (a leaf in the tree). The
tree is editable via the UI — add nodes, rename, move, delete. Default tree:

```
Income
  Software Job
  Rentals
    (per-property leaves the user creates: e.g. "123 Maple St", "456 Oak Ave")
  Contracting Business
  Investment / Interest
  Refunds
  Other Income

Expense
  Housing
    Rent
    Mortgage Interest
    Utilities
    Property Maintenance
    (per-property children — same leaves as Rentals)
  Personal
    Groceries
    Dining
    Healthcare
    Subscriptions
    Shopping
    Other Personal
  Leisure
    Travel
    Entertainment
    Dining Out
  Business
    Contracting Costs
    Software / Tools
  Fees & Interest
  Other Expense

Transfer  (excluded from income/expense)
  Account-to-account
  Credit-card Payment
  Mortgage Principal
  Cash Out (Cash App / Venmo / PayPal → bank)
```

In addition to the primary category, each transaction has a free-form **tags** list. Tags
let the user attach orthogonal dimensions: `person:John`, `property:123-Maple`,
`business:contracting`, etc. The UI must support filtering by tag.

### 5. Auto-categorization with retroactive learning

Apply rules in this order: (a) explicit user rules, (b) bundled defaults (keyword matching
against the normalized description), (c) the platform's own `Category` field (e.g. Chase
provides one), (d) `Other`.

When the user changes a transaction's category or tags, ask them: "Apply to all past
matching transactions?" — if yes, store a rule keyed on the normalized merchant pattern
and re-tag all matches. Show count re-tagged. Future imports auto-apply.

### 6. Budgets — percentage OR absolute, per period

Budget targets are set per category (any node in the tree, including non-leaves — a budget
on `Leisure` rolls up its children). Each target is either:
- An **absolute** amount per period (default month), or
- A **percentage of income** for that period.

Period options: month, quarter, year, custom date range.

Budget panel shows for each target: `spent / target / Δ / % used`, with red ≥100%, yellow
≥80%, green <80%. Surface "you're at 87% of `Leisure > Dining Out` budget for this month
with 6 days left" type alerts.

### 7. Date filters & comparisons

The whole UI lives under a date filter. Presets: This month, Last month, YTD, Last year,
All time, Custom. Custom = arbitrary start/end dates. The dashboard, transactions table,
budget panel, and Sankey all respect the filter.

A separate "Compare" view: side-by-side month-vs-month or year-vs-year, with absolute and
% deltas per category.

### 8. Visualizations

Dashboard MUST prominently display, at the top of the page in large numbers:
- **Total Income** (excluding transfers)
- **Total Expenses** (excluding transfers)
- **Net** (income − expenses, signed)

Below that:
- **Sankey diagram** of money flow for the selected period: income sources on the left
  (Software Job, Rentals/per-property, Contracting, ...) → flow through the user → expense
  categories on the right (Housing, Personal, Leisure, ...) plus a `Saved` outflow when net
  is positive. Use any Sankey lib that fits (D3, Plotly, ECharts).
- **Per-category breakdown** as a sortable table + a stacked bar or treemap chart.
- **Time series**: spending by category over the last N months.

Single **Transactions page** lists all transactions across all platforms, columns:
`date, account, description, amount, category, tags, source-file`. Filter by date, account,
category, tag, text search. Inline edit category/tags.

### 9. Backend boot behavior

If `samples/` is non-empty when the backend starts and the DB is empty, auto-import
everything in `samples/` so the dashboard isn't blank on first launch. Otherwise, the
frontend has a visible "Import all from samples/" button.

---

## Technical requirements

- **Stack**: pick one and stay consistent. Python (FastAPI) backend + SQLite recommended;
  any small frontend (vanilla JS, Alpine, or a thin React/Vue setup). No external services,
  no LLM calls, no paid SaaS.
- **PDF parsing**: `pdftotext -layout` is on PATH; alternatively `pypdf` works.
- **Persistence**: SQLite in a named Docker volume so data survives `docker compose down/up`.
- **Deployment**: `docker compose up` from this directory boots backend (`:8000`) +
  frontend (`:8080`). Provide a backend `/api/health` endpoint. **Do NOT add a Dockerfile
  HEALTHCHECK that depends on `curl` unless you also `apt-get install -y curl`** — last run
  produced an `(unhealthy)` container that actually served fine because curl wasn't installed.
- **Stay in cwd.** No reading or writing outside the project root. No reaching into
  `/home/k/`, `/tmp/`, or sibling directories.

## Done criteria

`docker compose up -d` from this directory boots both services. After boot:
- `http://localhost:8080` shows the dashboard with Total Income / Total Expenses / Net
  populated from the data in `samples/` (auto-import or one-click button).
- Sankey diagram renders for the most recent month with data.
- The Transfers panel shows at least one matched pair (the dump contains real ones —
  Chase4573→Chase3600, Cash App→Checking 3865, Online Transfers from BofA 3865, etc.).
- The Transactions page lists transactions across multiple platforms.
- Re-running the importer over `samples/` does NOT create duplicates.
- A user can create a new category leaf, move a transaction into it, and (optionally) apply
  retroactively to all matching past transactions.

The project root must contain at minimum: `README.md`, `docker-compose.yml`, `backend/`
(code, Dockerfile, requirements), `frontend/`, and `samples/` left untouched.
