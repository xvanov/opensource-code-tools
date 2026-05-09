# Personal Budgeting Web App

Build a self-contained personal-budgeting web app with a backend, frontend, and Docker
deployment, satisfying everything below.

## Functional requirements

1. **CSV import.** A user uploads CSV files exported from their bank or credit-card provider.
   Different providers use different schemas; at minimum the importer must handle these two
   shapes (sample CSVs ship with this project — see `samples/`):

   - `samples/chase_credit.csv` — header `Transaction Date, Post Date, Description, Category,
     Type, Amount, Memo`. Negative amounts are charges (outgoing); positive are payments/credits.

   - `samples/bank_debit.csv` — header `Date, Description, Amount, Running Balance`.
     Positive amounts are deposits (income); negative are withdrawals (outgoing).

   Imported transactions are stored once each — re-uploading the same file must NOT create
   duplicates (de-duplicate by date + amount + description hash).

2. **Auto-categorization.** Each transaction is assigned to one of these categories:

   - **Income**: Salary, Investment, Refund, Other Income
   - **Expense**: Groceries, Rent/Mortgage, Utilities, Transport, Entertainment, Dining,
     Shopping, Healthcare, Subscriptions, Other Expense

   Rule-based is fine; no external LLM calls. Use simple keyword/merchant matching against
   the `Description` field.

3. **User correction with retroactive learning.** When the user changes a transaction's
   category, store a rule keyed on a normalized merchant name (e.g. "WHOLE FOODS #123" →
   "WHOLE FOODS"). The rule applies retroactively to **all past matching transactions** *and*
   to all future imports. Show the user how many existing transactions were re-categorized.

4. **Budgets and dashboard.** The user sets a monthly budget per expense category. The
   dashboard shows for the current month:
   - Total income and total expenses
   - Per-category breakdown (bar chart or table — your call)
   - For each budgeted category: amount spent / budget cap / over-or-under indicator
   - A list of "over budget" categories highlighted in red, and "well under budget" in green

## Technical requirements

- **Stack.** Backend in Python (FastAPI or Flask). Storage: SQLite. Frontend: any small
  framework or vanilla HTML/JS — keep it simple.
- **No external services.** Everything runs locally. No bank-account integrations. No LLM
  calls. No paid SaaS.
- **Deployment.** Single `docker compose up` from the project root brings up the backend and
  frontend. The frontend is reachable at http://localhost:8080 (or whatever port you publish —
  document it).
- **Sample data.** Generate two small CSVs at `samples/chase_credit.csv` and
  `samples/bank_debit.csv` (10–20 rows each, plausible merchants, span a single month). The
  README must show how to import them.

## Done criteria

When complete, the project root must contain at minimum:

- `README.md` — one-paragraph overview, run instructions, port number, how to load sample CSVs
- `docker-compose.yml` (or `compose.yaml`)
- backend code + a Dockerfile for the backend
- frontend code + a Dockerfile (or it's served from the backend)
- `samples/` with two CSVs

`docker compose up` from this directory must boot the stack with no manual editing.
