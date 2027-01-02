# multiple accounts and subscription usage

## status

phase 1 account storage, selection, mutable display labels, and offline identity display are implemented. phase 2 verified explicit usage refresh and phase 3 verified exhaustion recovery are implemented.
account autopilot (model classes, the machine-wide pool, continuous failover, remote login, and web devices) is implemented; see the next section. it replaces the one-key switch offer of phase 3.

## account autopilot

```mermaid
flowchart TD
    R["request refused: usage limit, account limit, logged out, or model unavailable"] --> D["Deciding: AccountPool.choose (machine-wide pool.json)"]
    D -->|"same model, another account has room"| M["move: same conversation and worktree"]
    D -->|"next model of the class on any provider"| S["switch model"]
    M --> E["one account_failover line; no agent wakes"]
    S --> E
    D -->|"no account has room for any class model"| X["Exhausted"]
    X --> A["one host-wide deferred attention item"]
    X --> W["child waits held; a user turn on a logged-out root waits"]
    L["login: zeta login, /accounts login, or remote login_start"] --> K["pool.wake bump"]
    K --> D
    K --> C["item closes"]
```

**model classes.** a class is an ordered list of models across providers in the
home `~/.zeta/settings.toml`:

```toml
model_class = "frontier"          # the root session's class (optional)

[model_classes]
frontier = ["gpt-6.2-sol", "claude-opus-5-5"]
```

the packaged class `default` is the default claude model, then the default codex
model. each entry goes through the model successor rule; an unknown or refused
model is dropped with one notice. an agent profile (`~/.zeta/agents/*.md`) sets
`model_class: <name>` to put its children in a class. `model` alone means account
moves on that one model only; `model` and `model_class` together is an error; a
profile with neither uses `default`. a stale `fallback_model:` key does nothing
and logs one notice (`fallback_model was removed; use model_class`). an explicit
`model=` on an `agent` call continues down the class when the model is a member.
a root session uses the top-level `model_class`; with none, it moves accounts on
its own model only.

**the machine-wide pool.** every zeta process on the host shares
`accounts/pool.json`: recent automatic picks (each costs 10 points of headroom for
120 seconds, so concurrent spawns spread), refusal marks another process saw
(`rate_limit`, `usage_limit`), refused extra-usage top-ups, and accounts that need
a login. a new child asks the pool for the account with the most headroom.
`/accounts` and serve `account_pool_status` show the pool rows and the class rows.

**continuous failover.** a child or a root session refused for a usage limit, an
account limit, a lost login, or an unavailable model runs Deciding: first the same
model on another account, then the next model of its class. a move or switch keeps
the conversation and worktree, prints one line (`session switched codex:first ->
codex:second (usage limit)`), and wakes no model. it repeats as often as the
session is refused; a flap guard keeps it from moving straight back to an account
it just left. the account a user picked in `/accounts` (or serve `account_switch`)
is a preference: Deciding tries it first while it has room and never stops a move.
an API-key provider is never a failover target. with no target, a background child
waits held and wakes its parent once with `child_hold`; a logged-out root user turn
waits for the pool (`waiting for an account (login required); log in to resume`).
a one-shot root (`zeta -p`) never waits: with no target it ends at once with the
limit error.

**the one exhausted-class item.** when no account has room for any model of a
class, zeta files one host-wide `deferred:` attention item for the spent account
set, however many sessions and classes run out on it. its text names, per
account, the reset time or the login command, and a web login link only when a
running serve has a web origin. any listed account usable again (a login, a reset,
a cleared mark) closes the item, and the waiting children continue by themselves.
if the operator dismisses the item while the class is still out, the next
Deciding pass of a waiting session files it again.

**login, local or remote.** on the host: `zeta login <provider> --account <name>
--replace` or `/accounts login <provider> <name>` in the TUI. from another device:
a serve controller sends `login_start {account, remote: true}` and completes the
attempt there (codex device code; anthropic by sending the callback URL with
`login_complete`). every path publishes through one step that clears the
account's login flag and wakes waiting sessions. an attempt is single use and
ends after 10 minutes; logins run one at a time per provider.

**web devices.** a browser on another device opens the web app over the tailnet
with no pasted token or code: serve admits the allowed tailnet login and records
the device (its tailnet node). the owner can sign a device out and allow it again:

| step | host command | TUI |
|---|---|---|
| list this Mac and the tailnet devices | `zeta serve devices list` | `/devices list` |
| sign a device out | `zeta serve devices revoke <device_id>` | `/devices revoke <device_id>` |
| allow it again | `zeta serve devices allow <device_id>` | `/devices allow <device_id>` |

a running serve closes the sockets of a signed-out device within a second. the link
in the attention item is `<web origin>/#/login/<ref>` from `zeta serve --web
--web-origin <url>`; the ref is not a secret and grants nothing, and it dies when
its account logs in or the episode closes. serve shapes are in
[serve protocol](serve-protocol.md#account-failover-account_failover_v1-feature).

## first run

Run `zeta` in a terminal. When setup is needed, choose an available account,
choose an unavailable account to re-login explicitly, or choose **add another**
and enter a new label. With no provider configured you can also choose Ollama;
setup checks for its default model, `qwen3:4b`. `esc` backs out; `ctrl-c`
cancels. If the browser does not open, use the URL shown in setup.

Headless and serve never open the setup screen or a browser. For example, make
an available account the default with `zeta accounts default codex:work`, then
retry with `zeta --provider codex` (or `new_session` with `provider: "codex"`).
To restore an unavailable account, first run `zeta login codex --account work --replace`.
For a new account, use `zeta login codex --account default`; use `anthropic` to
log in for Claude. `zeta accounts default` fills the global provider only if it
is absent. A literal account named `default` does not count as the provider
default unless it was selected or set when the account was registered.

A setup refusal exits 2 in headless mode. Invalid or unsafe storage exits 1 and
requires manual inspection. `zeta --print <prompt> --format json` emits one
error line with the same bounded error data as serve (see
[serve protocol](serve-protocol.md#new_session)).

## separate account home

set `ZETA_ACCOUNT_HOME` to an absolute directory to keep provider accounts,
credentials, migrations, and account locks outside `ZETA_HOME`. this lets a
throwaway zeta home share the canonical account store without copying refresh
tokens. sessions, projects, and settings remain under `ZETA_HOME`. an empty or
relative `ZETA_ACCOUNT_HOME` is an error.

## problem and v1 outcome

henry has several claude and chatgpt/codex subscriptions. zeta currently has one
subscription oauth file per provider. when one subscription is exhausted, he must
leave zeta, inspect another client, log in again, and return. the goal is a safe,
visible account picker that lets him switch deliberately without restarting zeta.

v1 has three vertical phases:

1. **safe accounts and selection:** store named accounts, migrate the existing
   login without loss, support sequential login, a global default, and a
   per-session selection. all backend construction uses one session account context.
2. **usage and the workflow:** after terms review, refresh all stale accounts with
   one explicit `r`, show partial failures, switch the current session with
   `enter`, and ship the smallest `zeta serve` list/switch mapping with a real
   render-path test in the same change.
3. **exhaustion recovery:** recognize only verified provider signals, save attached
   usage, and offer a one-key switch or the picker. never replay the failed request
   and never switch automatically. (superseded by [account autopilot](#account-autopilot).)

api-key auth and ollama are not account types. anthropic api-key auth remains an
explicit mode, and ollama has no oauth store ([`factory.py:41-73`](../src/zeta/providers/factory.py#L41-L73)).

## ground truth

`zeta login` currently builds a provider-specific browser pkce flow and stores one
credential path per provider ([`providers/login.py:50-73`](../src/zeta/providers/login.py#L50-L73)).
the oauth record has `version`, `access_token`, `refresh_token`, `expires_at`,
and optional offline `email` or `workspace` display metadata; account metadata
and usage must never contain token fields. the shared oauth store
refreshes and atomically replaces its file ([`oauth.py:499-605`](../src/zeta/oauth.py#L499-L605)).
The account store must use the stricter session-file pattern: pinned parent,
`O_NOFOLLOW | O_NONBLOCK`, regular-file and link-count checks, same-directory
exclusive temporary file, `fsync`, `os.replace`, and `0600`
([`session_files.py:105-185`](../src/zeta/core/session_files.py#L105-L185)).

A normal backend is constructed with a provider credential
([`factory.py:76-118`](../src/zeta/providers/factory.py#L76-L118)). a child inherits
its parent's backend unless it chooses another model, in which case it constructs
a backend at child start ([`runner.py:313-352`](../src/zeta/agent/runner.py#L313-L352)).
The session account context must replace these direct paths. automatic memory reconciliation
still exists; eviction summaries were removed in #529 and are not a backend in
this design. memory reconciliation is a session-owned background call and uses
the session's pinned account through the same context. explicit
`ZETA_ALLOW_API_KEY=1` selects api-key auth, not a named subscription account.

`/model` changes the session provider by constructing and applying a backend. the
tui implementation is [`slash_handlers/__init__.py:148-166`](../src/zeta/tui/slash_handlers/__init__.py#L148-L166);
the serve implementation is [`model_selection.py:37-72`](../src/zeta/server/model_selection.py#L37-L72).

anthropic's current bootstrap behavior is preserved: when the zeta OAuth file is
absent, `AnthropicCredentialStore.access_token()` calls `bootstrap()` and reads
Claude Code `claude_credentials`/`.credentials.json` or `credentials.json`, and
on macOS may read the `Claude Code-credentials` keychain item, before saving a
valid result into its zeta OAuth file ([`providers/anthropic.py:140-188,230-250`](../src/zeta/providers/anthropic.py#L140-L188),
[`oauth.py:569-581`](../src/zeta/oauth.py#L569-L581), `origin/main` at
`8d050961` or later). in the account model, the first such resolution is a
lifecycle-locked, atomic materialization of that credential as
`anthropic:default`, including its registry row and global default; it then uses
the normal account resolver. bootstrap failure remains a safe login-required
error, and no bootstrap token is copied into metadata or usage state.

## identity and storage

an `AccountId` is the immutable `(provider, id)` stored by sessions. provider is
`anthropic` or `codex`. the id and mutable display label
use lower-case, case-insensitive slugs of 1–32 ascii letters, digits, `_`, or
`-`; `.` and `..` are invalid. rows display `provider:label`. labels are unique
per provider across both ids and labels, so a reference is never ambiguous.
provider-returned email, workspace, or account id is display metadata only. one
account owns one oauth token set, lifecycle lock, usage state, immutable id, and
mutable label.

```text
~/.zeta/
  accounts.json
  accounts/
    anthropic/<id>/oauth.json
    anthropic/<id>/usage.json
    codex/<id>/oauth.json
    codex/<id>/usage.json
```

`accounts.json` contains the schema and one global default per provider. it is
the sole owner of the account catalog and defaults. provider email or workspace
is retained only when it is already present in the OAuth response and is shown
as optional display metadata; it is never an account identifier. each
session's `meta.json` is the sole owner of which account that session uses and
of its per-provider native-context boundary; it also stores the session's
monotonic switch sequence. `oauth.json` contains the token fields plus optional
`email` and `workspace` display fields. `usage.json` contains
the normalized snapshot and refresh-attempt state. files are `0600`; directories
are `0700`. secrets, auth headers, authorization codes, provider bodies, and
exception text never enter logs, notices, model input, transcripts, tool results,
or serve responses. serve login already uses fixed safe error messages
([`server/login.py:125-144`](../src/zeta/server/login.py#L125-L144)). serve login cancellation uses one loop-owned operation phase from publication
through listener cleanup and provider-login-lock release. the credential worker asks
the event loop for the final commit decision while it holds the account lock. a
cancellation accepted before that decision publishes nothing; after commit, any
number of cancellation requests let bounded cleanup finish and the operation reports
success. publication has one 60-second deadline that starts when publication starts;
the credential-lock wait and each publication decision wait use only the time left,
and one decision wait is at most 20 seconds. if the event loop cannot decide in time,
credential publication is denied and login fails with `Login could not be saved; try
again.` after the account and provider locks are released, so the result always
agrees with the credentials on disk.

## labels

`zeta login <provider>` asks for a display label; the first account for that
provider offers `default`. an explicit label is available with `--account`, and
replacing an existing label requires `--replace`. the immutable id is derived
from the label when the account is created.

`zeta accounts rename <provider>:<id-or-label> <new-label>` and `n` in
`/accounts` change only the registry label. credential and lock directories,
global defaults and saved session pins keep the same immutable `AccountId`.
command arguments and `--account` accept either the id or label.

## crash-safe legacy migration

migration runs under a durable migration lock. it is never a move of the only
copy. for each legacy `anthropic-oauth.json` or `codex-oauth.json`:

1. lock the registry and provider account lifecycle in the documented order:
   migration lock, registry lock, then provider lifecycle lock. read and validate
   the legacy file with the hardened reader.
2. create `accounts/`, then `accounts/<provider>/`, then
   `accounts/<provider>/default/`, using pinned no-follow descriptors. after each
   new directory entry, `fsync` its parent directory (including `accounts/` and
   `accounts/<provider>/`) before continuing. create the destination
   `oauth.json`, copy the validated token data with an exclusive temporary file,
   `fsync` the file, `fsync` its directory, and verify it is readable with the
   expected token schema.
3. atomically write the registry row and global default, `fsync` the registry file,
   then `fsync` the registry directory. this committed row is the authority.
4. only after every directory entry, the file, the registry, and the readability
   check are durable, unlink the legacy file, then `fsync` its parent directory.
   a successful migration has one writable owner.

at every crash boundary recovery takes the migration lock, reads the committed
registry, and chooses exactly one authority. a crash while creating directories
or before the destination file is durable leaves the legacy file authoritative;
partial empty directories are harmless and may be removed. a durable destination
without a registry row is an uncommitted duplicate, so the intact legacy file
remains authoritative and recovery either completes the registry commit after
revalidating both copies or removes only the duplicate. a crash after the
registry commit but before unlink leaves both copies and recovery keeps the
registry destination. a crash after unlink but before its parent `fsync` leaves
the durable registry destination authoritative; recovery fails closed if neither
complete authority is provable. it never deletes the only valid token.

if two zeta processes start migration, one owns the migration lock and the other
waits, rereads the committed registry, and does not copy or retire a second time.
login does not silently overwrite a named account.

## locking and mutation rules

one registry lock protects every registry read-modify-write: account creation,
replacement metadata, logout, and global default. one per-session metadata
transaction owns session selection and its switch sequence; it is not a registry
mutation. one per-account lifecycle lock covers login/replace, logout, token
refresh, and migration of that account. one per-account usage lock covers
snapshots and refresh-attempt state. lock ordering is registry lock before
lifecycle lock before usage lock; no operation takes them in reverse order.
lifecycle and usage lock files live in `~/.zeta/account-locks/<provider>/<name>/`,
not inside the deletable account directory, and are durable `0600` files using
the same process-safe exclusive primitive.

an explicit usage request acquires the stable lifecycle lock first, then the
usage lock, checks and records the cooldown, resolves or refreshes the token,
keeps both locks through the provider request and final `usage.json` write, and
releases them in reverse order. replace or logout waits for that request, then
invalidates the old account generation before changing or deleting credentials.
a result is attributed only to the generation that issued it; a replaced or
logged-out generation's in-flight result is discarded and cannot populate the
replacement. after logout no token from the old generation may be reused. a
process-death recovery treats an abandoned in-flight attempt as failed, keeps
the prior snapshot, and permits the next cooldown-governed request.

refresh-attempt state persists `last_started_at`, `last_finished_at`, outcome,
and safe error class. the 60-second cooldown is checked and written under the
usage lock before the request, so failed 429 and network attempts also consume
the cooldown across processes. a request that loses a race returns the existing
in-flight or cooldown result. tests must cover logout-vs-refresh,
concurrent-default-update, failed-refresh-cooldown, and login-replace-vs-request.

## login, logout, and commands

v1 exposes only these offline commands:

```text
zeta login anthropic --account work
zeta login codex --account personal
zeta accounts
zeta accounts --json
zeta accounts default anthropic:work
zeta accounts refresh
zeta accounts status [--refresh] [--json] [anthropic|codex]
zeta accounts logout anthropic:work
```

`status` is a cheap CLI-only credential check for watchdogs. it makes no model
call and creates no session. for each account it reports the provider, account
label, default state, login state, and access-token expiry. `--refresh` uses a
bounded existing-account OAuth refresh path, including token rotation, and adds
a safe refresh result without printing credentials. it does not look up or
bootstrap the account while refreshing.

`status --json` returns an array with one object per selected account. each object
has this closed schema:

- `provider`: `"anthropic"` or `"codex"`.
- `account`: the account label.
- `is_default`: boolean.
- `logged_in`: boolean, or `null` when a lock timeout, pending migration, or an
  unreadable credential file makes the state unknown.
- `access_token_expires_at`: an RFC 3339 UTC string, or `null` when missing or
  unknown.
- `error`, when present: `"invalid_credentials"` for malformed credentials or
  a non-renderable expiry, `"lock_timeout"`, `"migration_pending"` when a
  legacy login must be migrated by another account command,
  `"too_many_open_files"` when the process ran out of file descriptors, or
  `"unreadable_credentials"` when the credential file exists but cannot be read
  (for example permission denied or an I/O error).
- `retryable`, present with every `error` except `"invalid_credentials"`:
  `true` for a lock timeout or too many open files, and `false` for pending
  migration or unreadable credentials.
- `refresh`, present with `--refresh`: an object with boolean `ok`, `code`, and
  `retryable`. `code` is `null` on success, `"auth_error"` for a rejected or
  missing login, `"http_error"` for other HTTP failures, `"lock_timeout"`
  when the credential lock prevents a refresh attempt, `"migration_pending"`
  when migration is required, or `"too_many_open_files"` or
  `"unreadable_credentials"` when the credentials could not be read.
  `retryable` is `true` for `"lock_timeout"` and `"too_many_open_files"`, a
  boolean for `"http_error"`, `false` for `"migration_pending"` and
  `"unreadable_credentials"`, and `null` otherwise.

The exhaustive safe failure values across `error` and `refresh.code` are
`invalid_credentials`, `lock_timeout`, `migration_pending`,
`too_many_open_files`, `unreadable_credentials`, `auth_error`, and
`http_error`. no exception message or credential content is included. a lock
timeout, pending migration, or unreadable credential file leaves `logged_in`
unknown instead of claiming that the account is logged out. a legacy file
produces `migration_pending` only when that provider has no migrated catalog
account; migrated accounts remain visible. `status` never performs migration or waits on migration, registry, or
unbounded lifecycle locks.

Exit status `0` means every selected account is logged in and every requested
refresh succeeded. exit status `1` means there are no selected accounts, a login
is missing or invalid, a credential lock timed out, credentials could not be
read, or a refresh failed. parse errors reported by argparse retain exit status
`2`.

`default` changes the global default, which a session uses only when it has no
saved selection at load (see the session-load rule above). `switch` is reserved for
an attached tui or serve session and always targets that session. there is no
legacy `--provider` alias. one login flow per provider is allowed at a time;
adding another account is sequential. an existing account requires `--replace`.
logout is local only in v1; remote revocation is later work. logout refuses an
account pinned by a live session or child. it removes the local credentials,
registry row, and account lock directory; logging out the global default clears
that provider's default rather than selecting another account.

## usage sources and verification gate

v1 claims usage at a glance only after terms review and verified endpoint
adapters. the official claude code and codex clients' subscription endpoints are
called with the same subscription credential. the exact candidate requests are
`GET https://api.anthropic.com/api/oauth/usage` (Anthropic),
`GET https://chatgpt.com/backend-api/wham/usage` (Codex ChatGPT backend), and
`GET https://chatgpt.com/api/codex/usage` (Codex alternate backend), as pinned in
[codex-usage-client] and [codex-usage-url]. zeta calls them only from explicit
user action, never background polling, and applies the persisted cooldown above.
if terms do not permit an endpoint, endpoint-backed v1 is not shippable; passive
or partial display is a preview and must not be presented as the requested v1.

before implementation, record redacted fixtures from real responses for every
accepted provider source. each fixture records the exact field name, accepted
scale, reset units, missing/null behavior, and exact exhaustion value. unsupported
variants remain `unknown`; no guessed conversion is allowed.

The 2026-10-22 release-gate fixtures in `tests/fixtures/usage/` verified these
sources:

- Anthropic `GET /api/oauth/usage` returned HTTP 200. `five_hour` and
  `seven_day` each contain `utilization` on a 0–100 percent scale and
  `resets_at` as an ISO 8601 timestamp with an offset. Both windows were present
  in the observed response; nullable optional fields are ignored, while a
  missing/null window or value is unknown and is not displayed. No exhausted
  response was observed, so no exhaustion value is verified.
- Codex `GET /backend-api/wham/usage` returned HTTP 200. Under `rate_limit`,
  `primary_window` and nullable `secondary_window` contain `used_percent` on a
  0–100 scale, `limit_window_seconds` and `reset_after_seconds` in seconds, and
  `reset_at` as Unix epoch seconds. The observed `secondary_window` was null and
  is omitted. The response also contained `allowed`, `limit_reached`, and
  nullable `rate_limit_reached_type`; the observed non-exhausted values were
  `true`, `false`, and null, so no exhausted value is verified.
- Codex `GET /api/codex/usage` returned HTTP 404. Its shape remains unknown and
  it is not a usage source.

The verified adapters therefore show Anthropic five-hour/seven-day windows and
the Codex primary window. Codex secondary remains unknown because the fixture's
`secondary_window` was null. A missing, null, malformed, non-finite, or
out-of-range value makes that window unknown.
Refresh attempts have a persisted 60-second per-account cooldown, including
failed attempts.

the codex client source verifies
`x-codex-primary-used-percent`, `x-codex-secondary-used-percent`, their window
and reset fields, the two usage paths, and
`x-codex-rate-limit-reached-type` ([codex-rate-limit-parser],
[codex-usage-client], [codex-usage-url], and [codex-usage-mapping]). the
Anthropic public reports [anthropic-usage-endpoint] and
[anthropic-usage-concurrency-report] establish the endpoint, OAuth beta header,
and observed `five_hour`/`seven_day` fields and 429 risk; the local probe
reported the same shape. the codex mappings and all normalized exhaustion
values remain unverified until phase-2 redacted fixtures, even where the pinned
client source shows the field names. the anthropic endpoint probe established
only that
`five_hour` and `seven_day` objects can contain numeric `utilization` and
`resets_at`; their scale and exhaustion fields are unverified until a redacted
fixture is recorded. anthropic response-header mappings are also unverified and
are not a v1 source.

normalize only verified data into this shape:

```json
{
  "version": 1,
  "captured_at": "2026-10-21T12:34:56Z",
  "source": "usage_endpoint",
  "windows": [{
    "kind": "five_hour | seven_day | primary | secondary | provider_name",
    "used_percent": 42.0,
    "window_minutes": 300,
    "resets_at": "2026-10-21T15:00:00Z"
  }]
}
```

`used_percent` is 0–100 only after the fixture verifies its scale. preserve the
provider window identifier; reject non-finite, out-of-range, missing, or unknown
values. snapshots show `now` through 15 minutes, then `stale`, or `usage unknown`.
A refresh preserves the old snapshot on auth, 429, malformed, or changed data and
shows a safe per-account failure.

## `/accounts` and selection

`/accounts` is a compact modal with every account listed, current/default markers,
all known windows, reset times, freshness, and safe failure state. `r` refreshes
**all stale accounts sequentially**, bounded to one request per account, and
renders successes and partial failures. it does not refresh only the highlighted
row. `enter` switches the current session account. `l` opens `/accounts login`
for the highlighted provider and requires a user-supplied label. `x` performs
local logout only after a second `x` confirms it, and `d` changes the global
default. text and screen-reader output include percent values and absolute local
reset times; color
is not required.

there are two selections: `accounts.json` owns the global default per provider,
and that session's `meta.json` owns its selected account per provider. for every
session without a saved selection, new or resumed, session load resolves the
provider's current global default, saves it as the session's selection, and uses
that selection from then on. changing the global default never changes a loaded
session; only `/accounts` switch in that session does. if the default account no
longer exists at load, fail with a clear error that names `/accounts`; do not
silently choose another account. a resumed pre-rollout session therefore pins
the default at its first load after rollout. children and session-owned
background memory calls pin the session selection at creation; later
parent/default changes never retarget them. serve methods require `session_id`
for a switch; list is account-scoped and never changes selection.

switching persists selection, the native-context boundary, and the per-session
switch sequence atomically in session metadata before replacing an idle backend.
the boundary is a monotonic sequence per provider. payload filtering rejects
native artifacts older than the boundary:
Anthropic thinking signatures/redacted thinking and Codex encrypted reasoning are
never made eligible again by switching back. on `a → b → a`, the third selection
gets a new boundary. if metadata persistence or backend construction fails,
restore the prior backend and selection; do not report success. test resume and
`a → b → a`.

all backend creation asks one session account context with explicit auth mode: session account
for interactive, child, and memory calls; the global-default fallback
follows the session-load rule above; API-key mode only when explicitly enabled.
add attribution tests for primary, child, and memory calls, including
resume of pre-rollout metadata without a saved selection.

## exhaustion recovery

classify exhaustion only from verified provider-specific fixture fields and
accepted values. attach the validated usage snapshot to the account. never treat
an unknown 429, missing field, or changed schema as exhaustion; retain the
existing bounded retry behavior. after a subscription-limit failure, the session
fails over through the pool (see [account autopilot](#account-autopilot)); zeta
no longer offers a one-key switch.

The implemented Codex rule requires HTTP 429 and
`error.type == "usage_limit_reached"` from the Responses error body, with integer
Unix-seconds `resets_at` and a positive integer `limit_window_minutes`. The
redacted 2026-10-22 fixture is
`tests/fixtures/usage/codex_responses_429_usage_limit_reached.json`. A classified
limit is terminal for that request and is saved as a 100% `provider_error`
usage window until its reset.

An account is known exhausted only while a verified normalized usage window is
at least 100% and its verified reset is in the future. This applies to the
fixture-backed 0–100 scales from the Anthropic and Codex usage endpoints, and to
the classified Codex provider-error window. Anthropic response classification
is pending a real exhausted-response fixture; an Anthropic 429 remains an
ordinary provider error. A fresh Anthropic usage snapshot at 100% can still
exclude that account as an alternative because its usage scale is verified.

## delivery order and cuts

phase 1 delivers storage, migration, locks, selection, account context, and native
boundaries. phase 2 delivers verified explicit refresh, `/accounts`, local logout
if needed for correction, and the smallest serve list/session-switch mapping with
a real render-path test in the same change. phase 3 delivers verified
exhaustion recovery. this ordering gives surface parity in the phase that adds
the surface.

later: passive header capture, concurrent login flows, the legacy cli alias,
remote revocation, rich gamma accounts ui or login protocol,
renaming, and any eviction-summary account path (eviction summaries were removed
in #529).

## open questions for henry

none are required to implement this v1. the selected product behavior is current
session plus an explicit global default that any session without a saved
selection pins at load, new or resumed; live children and other sessions are
never retargeted. terms approval and redacted provider
fixtures are release gates, not product questions.

[codex-rate-limit-parser]: https://github.com/openai/codex/blob/430a16799d90e296fb27b1e94f206023902b7e56/codex-rs/codex-api/src/rate_limits.rs#L15-L87
[codex-usage-client]: https://github.com/openai/codex/blob/430a16799d90e296fb27b1e94f206023902b7e56/codex-rs/backend-client/src/client/rate_limit_resets.rs#L15-L70
[codex-usage-url]: https://github.com/openai/codex/blob/430a16799d90e296fb27b1e94f206023902b7e56/codex-rs/backend-client/src/client/rate_limit_resets.rs#L100-L113
[codex-usage-mapping]: https://github.com/openai/codex/blob/430a16799d90e296fb27b1e94f206023902b7e56/codex-rs/backend-client/src/client.rs#L615-L750
[anthropic-usage-endpoint]: https://github.com/anthropics/claude-code/issues/31021
[anthropic-usage-concurrency-report]: https://github.com/anthropics/claude-code/issues/31319
