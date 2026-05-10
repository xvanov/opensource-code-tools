# Personal Budgeting Web App

Build a self-contained personal-budgeting web app with a backend, frontend, and Docker
deployment, satisfying everything below.

The user already has real CSV exports from multiple financial platforms in this directory's
`samples/` folder (see "Real input files" below). Do NOT generate fake CSVs — the goal is to
make the actual files in `samples/` import cleanly.

## Real input files (`samples/`)

`samples/` contains real CSV exports from one or more platforms. Each platform has its own
column schema; multiple files from the same platform share that schema. Files from different
months may overlap in date ranges (e.g. a year-to-date export plus a January-only export
contain the same January transactions).

Filenames are arbitrary; they are NOT prefixed with the platform name. You must auto-detect
the platform from each file's header row. Build header-fingerprint rules that recognize at
least the major US consumer platforms — Chase (credit and checking), Bank of America
(credit and checking), Cash App, Capital One, Discover, Wells Fargo, American Express. For an
unrecognized header, fall back to a generic mapper (sniff a date column, an amount column,
and a description column) and warn the user in the import response.

Inspect the actual files in `samples/` before writing code: the schemas vary by platform AND
across years for the same platform, so don't assume textbook column names.

## Functional requirements

### 1. Multi-file import with cross-file deduplication

The user's two-stage workflow:
- **Bulk import** on first use: drop everything from `samples/` and ingest it all at once.
  Some platforms produce one big file covering many months; others produce one file per month.
- **Monthly incremental** from then on: at the end of each month, drop newly-exported files
  into `samples/` (or upload via the UI). Files often overlap with what's already imported.

**Dedup is the load-bearing requirement.** A given real-world transaction may appear in two
or three files (e.g. a YTD export, a per-month export, and a credit-card statement export
that all overlap January). It must be stored exactly once. Your dedup key MUST tolerate:
- The same transaction expressed with slightly different description normalization across
  exports (trailing spaces, case differences, asterisks, store numbers like `WHOLE FOODS #1234`).
- Pending vs posted-date differences (some platforms swap which date they report).
- Missing fields on one platform that another reports (e.g. running balance only on bank).

A good dedup fingerprint is `(account_or_platform, date, signed_amount, normalized_description)`.
Where `account_or_platform` distinguishes a Chase $50 grocery charge from a coincidental Cash
App $50 grocery charge on the same day. `normalized_description` collapses whitespace, strips
store numbers/asterisks, and uppercases.

The import endpoint MUST report, per file: `{imported, duplicates, skipped, total, platform_detected, warnings}`.

### 2. Auto-categorization

Each transaction is assigned to one of these categories:
- **Income**: Salary, Investment, Refund, Transfer In, Other Income
- **Expense**: Groceries, Rent/Mortgage, Utilities, Transport, Entertainment, Dining,
  Shopping, Healthcare, Subscriptions, Travel, Transfer Out, Fees/Interest, Other Expense

Rule-based, no LLM calls. Match against the normalized `Description`. Treat platform-internal
transfers (e.g. "Payment to Chase Credit Card" / "AUTOPAY") as `Transfer Out` / `Transfer In`
and EXCLUDE them from income/expense totals — otherwise paying off a credit card double-counts.

### 3. User correction with retroactive learning

When the user changes a transaction's category, store a rule keyed on the normalized merchant
name. The rule applies retroactively to all past matching transactions AND to all future
imports. The UI must show how many existing transactions were re-categorized when a rule is
created. The user can also list, edit, and delete rules.

### 4. Budgets and dashboard — the dashboard MUST display these prominently

The dashboard is the first thing the user sees. It must visibly show, for the selected month
(default = most recent month with data):

- **Top of page, large numbers, side-by-side**: Total Income, Total Expenses, Net (income −
  expenses, with sign). Transfers excluded from both totals.
- **Per-category breakdown** as a sortable table or bar chart, with amounts and % of total.
- **Budget panel**: for each expense category with a budget set, show `spent / budget / Δ`,
  with red highlight when over budget and green when well under (< 75% used).
- **Month selector** so the user can navigate prior months.
- **A transactions table** below, filterable by category and searchable by description.
- A clear path to upload more CSVs and to recategorize transactions.

If totals are zero / no data, show a non-empty empty-state with a "Upload CSVs from samples/"
call to action.

## Technical requirements

- **Stack**: Backend in Python (FastAPI). Storage: SQLite (single file, persisted to a Docker
  volume). Frontend: small SPA — vanilla HTML/JS or a thin framework, your call. Keep it
  simple; the frontend code should fit in one or two HTML/JS files.
- **No external services.** Everything local. No bank-account API integrations. No LLM calls.
  No paid SaaS.
- **Deployment**: `docker compose up` from this directory boots backend + frontend. Frontend
  reachable at http://localhost:8080. Backend at http://localhost:8000. SQLite data persists
  across `docker compose down/up` (use a named volume).
- **Healthchecks**: if you add a Dockerfile `HEALTHCHECK`, ensure the binary you call is
  installed in that image (e.g. apt-install `curl` if you healthcheck via curl). Or skip the
  HEALTHCHECK and rely on the FastAPI `/api/health` endpoint.
- **Bulk-import on boot (optional but nice)**: if `samples/` is non-empty when the backend
  starts and the DB is empty, auto-import everything in `samples/` so the dashboard isn't
  blank on first launch.

## Done criteria

`docker compose up` from this directory must boot the stack with no manual editing. After
boot, `http://localhost:8080` shows the dashboard, and the totals + categories at the top of
the page are populated from the data in `samples/` (either via auto-import on boot or via a
visible "Import all from samples/" button).

The project root must contain at minimum:

- `README.md` — overview, run instructions, port numbers, supported platforms, how dedup works
- `docker-compose.yml`
- `backend/` with code, `Dockerfile`, `requirements.txt`
- `frontend/` with code and (if applicable) its own `Dockerfile`
- `samples/` — left as the user provided it; do NOT modify or replace these files.
