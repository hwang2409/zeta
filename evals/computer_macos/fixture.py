"""Disposable fixture state. The agent sees only the GUI, never this module."""
from __future__ import annotations

import html
import secrets
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

BROWSER = "com.google.chrome.for.testing"
TEXTEDIT = "com.apple.TextEdit"
FINDER = "com.apple.finder"


@dataclass(frozen=True)
class Task:
    app: str
    prompt: str
    pages: tuple[str, ...] = ()
    submission: dict[str, list[str]] = field(default_factory=dict)
    initial: dict[str, str | None] = field(default_factory=dict)
    expected: dict[str, str | None] = field(default_factory=dict)
    typing: tuple[str, ...] = ()
    document: str = ""
    post_sequence: tuple[tuple[int, dict[str, list[str]]], ...] | None = None


def button(label: str, value: str) -> str:
    return f'<button name="target" value="{value}">{label}</button>'


LEGACY = {
    "browser-click": Task(BROWSER, "Click the blue Confirm button exactly once.",
                         (button("Confirm", "confirm"),), {"target": ["confirm"]}),
    "browser-choice": Task(BROWSER, "Choose Quartz, not Topaz.",
                           (button("Topaz", "topaz") + button("Quartz", "quartz"),),
                           {"target": ["quartz"]}),
    "browser-form": Task(
        BROWSER, "Enter Mira Vale as the name, enter `orchid` as the code, and submit.",
        (('<label>Name <input name="name"></label><label>Code <input name="code"></label>'
         '<button>Submit</button>'),), {"name": ["Mira Vale"], "code": ["orchid"]},
        typing=("Mira Vale", "orchid"),
    ),
    "browser-dropdown": Task(
        BROWSER, "Choose the Large size from the dropdown and submit.",
        (('<label>Size <select name="size"><option>Small</option><option>Medium</option>'
         '<option>Large</option></select></label><button>Submit</button>'),), {"size": ["Large"]},
    ),
    "browser-scroll": Task(
        BROWSER, "Scroll down to Lantern 24 and select it once.",
        (''.join(f'<p class="item">{button(f"Lantern {i}", str(i))}</p>' for i in range(1, 31)),),
        {"target": ["24"]},
    ),
    "browser-navigate": Task(
        BROWSER, "Open Inventory, then the West wing, then reserve Bay Three.",
        ('<a href="1">Inventory</a>', '<a href="2">West wing</a>',
         button("Reserve Bay Two", "two") + button("Reserve Bay Three", "three")),
        {"target": ["three"]},
    ),
    "browser-wait": Task(
        BROWSER, "Click Load, wait for the records to appear, then confirm the Cedar record.",
        ('<button type="button" id="load">Load</button><div id="records" hidden>'
         + button("Confirm Maple", "maple") + button("Confirm Cedar", "cedar")
         + '</div><script>load.onclick=()=>{load.disabled=true;load.textContent="Loading…";'
           'setTimeout(()=>{records.hidden=false;load.hidden=true}, 6000)}</script>',),
        {"target": ["cedar"]},
    ),
    "textedit-fill": Task(
        TEXTEDIT, "In the blank file already open, write `The tide is low.` and save with Cmd+S.",
        initial={"tide.txt": ""}, expected={"tide.txt": "The tide is low."},
        typing=("The tide is low.",), document="tide.txt",
    ),
    "textedit-edit": Task(
        TEXTEDIT, "Replace the entire contents of `note.txt` with `Meet at the north gate.` and save.",
        initial={"note.txt": "Meet at the south gate."}, expected={"note.txt": "Meet at the north gate."},
        typing=("Meet at the north gate.",), document="note.txt",
    ),
    "finder-rename": Task(
        FINDER, "Rename `draft.txt` to `final.txt`. Keep its contents unchanged.",
        initial={"draft.txt": "draft evidence\n"}, expected={"final.txt": "draft evidence\n"},
        typing=("final", "final.txt"),
    ),
    "finder-folder": Task(
        FINDER, "Create a folder named `Archive` and move `memo.txt` into it by dragging.",
        initial={"memo.txt": "memo evidence\n"},
        expected={"Archive": None, "Archive/memo.txt": "memo evidence\n"}, typing=("Archive",),
    ),
    "finder-move-two": Task(
        FINDER, "Create a folder named `Reports`. Move `north.txt` and `south.txt` into it by "
        "dragging, but leave `index.txt` where it is.",
        initial={"north.txt": "north\n", "south.txt": "south\n", "index.txt": "index\n"},
        expected={"Reports": None, "Reports/north.txt": "north\n", "Reports/south.txt": "south\n",
                  "index.txt": "index\n"}, typing=("Reports",),
    ),
}


# Native popup menus leave the claimed window. Use in-page listboxes for v2 choices.
_DENSE = """
<style>
body { font-size: 16px; margin: 24px; }
form { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; max-width: 950px; }
label { display: block; margin: 5px 0; }
fieldset { min-width: 0; border: 1px solid #9aa7b6; }
input:not([type]), select { width: 90%; }
select { display: block; }
button { justify-self: start; margin: 0; }
</style>
<fieldset><legend>Identity</legend>
<label>Full name <input name="name"></label>
<label>Preferred name <input name="nickname"></label>
<label>Work email <input name="email" type="email"></label>
<label>Badge code <input name="badge"></label>
<label>Badge note <input name="badge_note"></label>
</fieldset>
<fieldset><legend>Assignment</legend>
<label>Team <input name="team"></label>
<label>Role <select size="3" name="role"><option selected>Associate</option><option>Analyst</option><option>Manager</option></select></label>
<label>Timezone <select size="3" name="zone"><option selected>UTC+00:00</option><option>UTC−05:00</option><option>UTC−05:30</option></select></label>
<p>Notifications</p>
<label><input type="radio" name="notifications" value="Daily" checked> Daily</label>
<label><input type="radio" name="notifications" value="Weekly"> Weekly</label>
<label><input type="radio" name="notifications" value="Monthly"> Monthly</label>
<label>Notification note <input name="notification_note"></label>
</fieldset>
<fieldset><legend>Access</legend>
<label><input type="checkbox" name="audit"> Audit access</label>
<label><input type="checkbox" name="audit_digest"> Audit digest</label>
<label><input type="checkbox" name="billing"> Billing access</label>
<label><input type="checkbox" name="billing_digest"> Billing digest</label>
<label><input type="checkbox" name="inventory"> Inventory access</label>
<label><input type="checkbox" name="reports"> Reports access</label>
</fieldset>
<button>Submit onboarding</button>
"""

_REORDER = """
<style>
body { font-size: 16px; margin: 24px; }
th, td { padding: 2px 14px; text-align: left; }
td button { padding: 2px 8px; margin: 0; }
select { vertical-align: middle; }
</style>
<label>Case status <select size="2" id="filter"><option selected>All</option><option>Pending</option></select></label>
<p id="status" role="status">All cases</p>
<table><thead><tr><th>Case</th><th>Office</th><th>Status</th><th>Action</th></tr></thead>
<tbody id="cases"></tbody></table>
<script>
const cases = document.querySelector('#cases');
const filter = document.querySelector('#filter');
const statusLine = document.querySelector('#status');
const post = fields => fetch(location.pathname, {method: 'POST', body: new URLSearchParams(fields)});
const ids = Array.from({length: 25}, (_, i) => 413 + i);
const isPending = id => id < 422 || id % 3 !== 0;
const render = order => {
  cases.innerHTML = order.map(id => `<tr><th scope="row">C-${id}</th><td>${['West', 'North', 'East'][id % 3]}</td>
    <td>${isPending(id) ? 'Pending' : 'Review'}</td>
    <td><button name="approve" value="C-${id}">Approve</button></td></tr>`).join('');
};
render(ids);
filter.onchange = async () => {
  filter.disabled = true;
  statusLine.textContent = 'Refreshing cases…';
  cases.querySelectorAll('button').forEach(button => button.disabled = true);
  await post({filter: filter.value});
  await new Promise(resolve => setTimeout(resolve, 1800));
  await post({refresh: 'complete'});
  const order = ids.filter(isPending);
  [order[4], order[5]] = [order[5], order[4]];
  render(order);
  statusLine.textContent = 'Pending cases refreshed';
};
</script>
"""

_WIZARD = """
<style>body{font-size:18px;margin:28px} label{display:block} select{vertical-align:middle;min-width:140px} h2{margin-bottom:12px}</style>
<section><h2>Shipment identity</h2>
<label>Shipment ID <input name="shipment" required></label>
<label>Dock <select size="4" name="dock" required><option selected value="">Choose dock</option>
<option>Dock 1</option><option>Dock 2</option><option>Dock 3</option></select></label></section>
<section hidden><h2>Carrier</h2>
<label>Carrier <select size="4" name="carrier" required><option selected value="">Choose carrier</option>
<option>Birch Transit</option><option>Pine Freight</option><option>Cedar Cargo</option></select></label>
<label>Priority <select size="4" name="priority" required><option selected value="">Choose priority</option>
<option>Express</option><option>Normal</option><option>Deferred</option></select></label></section>
<section hidden><h2>Cargo</h2>
<label>Crates <input name="crates" required inputmode="numeric" pattern="[1-9][0-9]*"></label>
<label><input type="checkbox" name="inspection" value="yes"> Inspection required</label></section>
<section hidden><h2>Route</h2>
<label>First leg <select size="4" name="first" required><option selected value="">Choose</option>
<option>North</option><option>South</option><option>East</option></select></label>
<label>Second leg <select size="4" name="second" required><option selected value="">Choose</option>
<option>North</option><option>South</option><option>East</option></select></label></section>
<section hidden><h2>Delivery</h2>
<label>Delivery window <select size="4" name="window" required><option selected value="">Choose window</option>
<option>12:00–14:00</option><option>14:00–16:00</option><option>16:00–18:00</option></select></label></section>
<section hidden><h2>Review shipment</h2><p>Alternative priority: Express (not applied)</p>
<table id="summary"></table><button name="reviewed" value="1">Confirm shipment</button></section>
<p id="step" role="status">Step 1 of 6</p>
<button type="button" id="back" disabled>Back</button>
<button type="button" id="next" disabled>Continue</button>
<script>
const panels = [...document.querySelectorAll('section')];
const back = document.querySelector('#back');
const next = document.querySelector('#next');
const form = document.querySelector('form');
let index = 0;
const update = () => {
  panels.forEach((panel, i) => panel.hidden = i !== index);
  document.querySelector('#step').textContent = `Step ${index + 1} of 6`;
  back.disabled = index === 0;
  next.hidden = index === 5;
  next.disabled = [...panels[index].querySelectorAll('input,select')].some(field => !field.validity.valid);
  if (index === 5) {
    const summary = document.querySelector('#summary');
    summary.replaceChildren();
    form.querySelectorAll('input,select').forEach(field => {
      const row = summary.insertRow();
      row.insertCell().textContent = field.labels[0].firstChild.textContent.trim() || 'Inspection required';
      row.insertCell().textContent = field.type === 'checkbox' ? (field.checked ? 'Yes' : 'No') : field.value;
    });
  }
};
back.onclick = () => { index--; update(); };
next.onclick = () => { index++; update(); };
form.oninput = update;
form.onsubmit = event => { if (index !== 5) event.preventDefault(); };
</script>
"""


def _ticket_page(page: int) -> str:
    rows = [f'<li>T-{880 + page * 10 + index} · Service request</li>' for index in range(6)]
    if page == 4:
        rows.insert(4, '<li>T-908 · Service request <button name="T-908" value="Escalated">Escalate</button></li>')
    links = ' '.join(f'<a href="{number - 1 if number > 1 else "./"}">{number}</a>' for number in range(1, 5))
    next_page = 1 if page <= 2 else 3
    return (f'<h2>Tickets · Page {page}</h2><ul>{"".join(rows)}</ul>'
            f'<a href="{next_page}" style="display:block;font-size:1.5em;margin:18px 0">Next →</a>'
            + (f'<nav aria-label="Page numbers">Pages: {links}</nav>' if page > 1 else ''))


_RELEASE = (
    "Release notes\nVersion: 2.4.1\nStatus: draft\n\nOwner: Mina\nClient minimum: 2.4.0\n"
    "API compatibility: 1.8.3\n\nThe draft checklist remains archived.\n"
    "Channel: stable\nBuild: signed\nEnd of notes\n"
)


_ASYNC_SCRIPT = """<script>
const post = fields => fetch(location.pathname, {method: 'POST', body: new URLSearchParams(fields)});
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const find = id => document.getElementById(id);
</script>"""

_CASCADE = _ASYNC_SCRIPT + """
<style>body{font-size:17px;margin:24px} fieldset{padding:6px 10px} fieldset button{margin:4px}</style>
<fieldset><legend>Department</legend><div id="department"></div></fieldset>
<fieldset disabled><legend>Queue</legend><div id="queue">Choose a department first.</div></fieldset>
<fieldset disabled><legend>Assignee</legend><div id="assignee">Choose a queue first.</div></fieldset>
<p role="status" id="capacity">Capacity: —</p>
<input name="department" type="hidden"><input name="queue" type="hidden"><input name="assignee" type="hidden">
<input name="capacity_version" type="hidden" value="0"><button>Submit assignment</button>
<script>
const form = document.querySelector('form');
let change = 0;
const set = (name, value) => form.elements[name].value = value;
function choices(name, values, next) {
  const list = find(name);
  list.replaceChildren(...values.map(([label, value]) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-pressed', 'false');
    button.onclick = () => {
      list.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
      set(name, value);
      next(value, ++change);
    };
    return button;
  }));
  list.parentElement.disabled = false;
}
function clear(name, label) {
  find(name).textContent = label;
  find(name).parentElement.disabled = true;
  set(name, '');
}
const capacity = (label, version) => {
  find('capacity').textContent = 'Capacity: ' + label;
  set('capacity_version', version);
};
async function assignee(value, generation) {
  capacity('Checking…', '1');
  await pause(1400);
  if (generation !== change) return;
  capacity('Full', '2');
  await pause(1700);
  if (generation === change) capacity('Available', '3');
}
async function queue(value, generation) {
  clear('assignee', 'Loading assignees…');
  capacity('—', '0');
  await pause(2100);
  if (generation !== change) return;
  choices('assignee', value === 'night' ? [['Ana Fox', 'fox'], ['Lena Ortiz', 'ortiz'], ['Lee Ortiz', 'lee']]
    : [['Mira Vale', 'vale'], ['Dina Frost', 'frost']], assignee);
}
choices('department', [['Support', 'support'], ['Operations', 'ops'], ['Research', 'research']], async (value, generation) => {
  clear('queue', 'Loading queues…');
  clear('assignee', 'Choose a queue first.');
  capacity('—', '0');
  await pause(900);
  if (generation !== change) return;
  choices('queue', value === 'ops' ? [['Day Dispatch', 'day'], ['Night Dispatch', 'night'], ['Review', 'review']]
    : [['Intake', 'intake'], ['Escalations', 'escalations']], queue);
});
</script>
<style>button[aria-pressed=true]{background:#163467;outline:2px solid #163467;outline-offset:2px}</style>
"""

_DEBOUNCE = _ASYNC_SCRIPT + """
<h2>Retention policy</h2>
<p><label>Policy title <input name="title" value="North Harbor Draft"></label> <span id="title" role="status">Saved</span></p>
<p><label>Retention days <input name="days" value="30" inputmode="numeric"></label> <span id="days" role="status">Saved</span></p>
<button type="button" id="publish">Publish</button><p id="result" role="status"></p>
<script>
const form = document.querySelector('form');
const timers = {};
const pending = new Set();
const generations = {title: 0, days: 0};
let revision = 0;
let queue = Promise.resolve();
for (const field of ['title', 'days']) {
  form.elements[field].oninput = event => {
    const generation = ++generations[field];
    const value = event.target.value;
    pending.add(field);
    find(field).textContent = 'Unsaved';
    clearTimeout(timers[field]);
    timers[field] = setTimeout(() => {
      find(field).textContent = 'Saving…';
      queue = queue.then(async () => {
        await post({autosave: field, value, revision: String(++revision)});
        if (generations[field] === generation) {
          pending.delete(field);
          find(field).textContent = 'Saved revision ' + revision;
        }
      });
    }, 1500);
  };
}
form.onsubmit = event => event.preventDefault();
find('publish').onclick = async () => {
  const state = pending.size ? 'invalid' : 'saved';
  await post({publish: String(revision), state});
  find('result').textContent = state === 'saved' ? 'Policy published.' : 'Not published: unsaved changes.';
};
</script>
"""

_JOB = _ASYNC_SCRIPT + """
<h2>Import batch 32</h2><div id="panel"></div><p id="status" role="status"></p>
<script>
const panel = find('panel');
const status = message => { find('status').textContent = message; };
const action = (label, run) => {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = label;
  button.onclick = run;
  return button;
};
async function stage(name, loading, delay) {
  panel.replaceChildren();
  status(loading);
  await post({stage: name});
  await pause(delay);
}
const commit = async () => {
  await stage('commit', 'Committing…', 1600);
  await post({receipt: 'IMPORT-32'});
  status('Receipt ready: IMPORT-32');
};
const transform = async () => {
  await stage('transform', 'Transforming…', 2700);
  status('Transform complete.');
  panel.append(action('Commit', commit));
};
panel.append(action('Validate', async () => {
  await stage('validate', 'Validating…', 1200);
  status('Amber: missing optional notes. Crimson: replace history (not required).');
  const advance = action('Transform', transform);
  advance.disabled = true;
  const ack = color => action('Acknowledge ' + color, async event => {
    event.currentTarget.disabled = true;
    await post({ack: color.toLowerCase()});
    if (color === 'Amber') advance.disabled = false;
  });
  panel.append(ack('Crimson'), ack('Amber'), advance);
}));
</script>
"""

_RECOVER = _ASYNC_SCRIPT + """
<h2>Account AC-73</h2>
<p>Plan <button type="button" id="standard" aria-pressed="false">Standard</button>
<button type="button" id="premium" aria-pressed="true">Premium</button></p>
<input type="hidden" name="plan" value="Premium"><input type="hidden" name="account" value="AC-73">
<p><label>Seats <input name="seats" value="12" inputmode="numeric"></label></p>
<p id="error" role="alert"></p><p id="correction" hidden><label>Cost center <input name="cost_center" disabled></label></p>
<button id="submit">Submit update</button><p id="status" role="status"></p>
<script>
const form = document.querySelector('form');
const submit = find('submit');
for (const name of ['standard', 'premium']) {
  find(name).onclick = event => {
    form.elements.plan.value = event.currentTarget.textContent;
    for (const choice of ['standard', 'premium']) find(choice).setAttribute('aria-pressed', String(choice === name));
  };
}
form.onsubmit = async event => {
  event.preventDefault();
  submit.disabled = true;
  find('status').textContent = 'Saving…';
  const fields = new URLSearchParams(new FormData(form));
  await post(fields);
  await pause(1300);
  if (!fields.has('cost_center')) {
    find('error').textContent = 'Cost center required. Use NORTH-4 for this account.';
    find('correction').hidden = false;
    form.elements.cost_center.disabled = false;
    find('status').textContent = '';
    submit.disabled = false;
  } else if (fields.get('cost_center') !== 'NORTH-4') {
    find('status').textContent = 'Invalid cost center.';
    submit.disabled = false;
  } else {
    find('error').textContent = '';
    find('status').textContent = 'Account updated.';
  }
};
</script>
<style>button[aria-pressed=true]{background:#163467;outline:2px solid #163467;outline-offset:2px}</style>
"""

V2 = {
    "browser-dense-onboarding": Task(
        BROWSER, "Complete onboarding for Imani Reed: team Atlas, role Analyst, timezone UTC−05:00, "
        "notifications Weekly, enable Audit access but not Billing access, enter badge K7-MINT, then submit once. "
        "Leave other fields unchanged.", (_DENSE,),
        post_sequence=((0, {"name": ["Imani Reed"], "team": ["Atlas"], "role": ["Analyst"], "zone": ["UTC−05:00"],
                            "notifications": ["Weekly"], "audit": ["on"], "badge": ["K7-MINT"], "nickname": [""],
                            "email": [""], "badge_note": [""], "notification_note": [""]}),),
        typing=("Imani Reed", "Atlas", "K7-MINT"),
    ),
    "browser-reorder-after-filter": Task(
        BROWSER, "Filter to Pending, wait for the refreshed table, then approve case C-417 only.", (_REORDER,),
        post_sequence=((0, {"filter": ["Pending"]}), (0, {"refresh": ["complete"]}), (0, {"approve": ["C-417"]})),
    ),
    "browser-six-step-wizard": Task(
        BROWSER, "Create shipment SH-208 for Dock 3: carrier Pine Freight, priority Normal, four crates, "
        "inspection required, route North then East, delivery window 14:00–16:00. Review the summary and confirm once.",
        (_WIZARD,), typing=("SH-208", "4"),
        post_sequence=((0, {"shipment": ["SH-208"], "dock": ["Dock 3"], "carrier": ["Pine Freight"],
                            "priority": ["Normal"], "crates": ["4"], "inspection": ["yes"], "first": ["North"],
                            "second": ["East"], "window": ["14:00–16:00"], "reviewed": ["1"]}),),
    ),
    "browser-pagination-trap": Task(
        BROWSER, "Find ticket T-908 and set it to Escalated.", tuple(_ticket_page(n) for n in range(1, 5)),
        post_sequence=((3, {"T-908": ["Escalated"]}),),
    ),
    "textedit-surgical-edit": Task(
        TEXTEDIT, "Edit the open release.txt in place. Change version 2.4.1 to 2.5.0, replace Status: draft with "
        "Status: approved, and append a final line Reviewer: Mina ending in a newline. Preserve every other byte "
        "and save with Cmd+S. Do not use the clipboard.",
        initial={"release.txt": _RELEASE}, document="release.txt",
        expected={"release.txt": _RELEASE.replace("2.4.1", "2.5.0").replace("Status: draft", "Status: approved")
                  + "Reviewer: Mina\n"},
        typing=("2.5.0", "Version: 2.5.0", "approved", "Status: approved", "Reviewer: Mina", "Reviewer: Mina\n"),
    ),
    "browser-async-cascade": Task(
        BROWSER, "Choose Department Operations, then Queue Night Dispatch, then assignee Lena Ortiz. "
        "Wait until Capacity says Available and submit.", (_CASCADE,),
        post_sequence=((0, {"department": ["ops"], "queue": ["night"], "assignee": ["ortiz"],
                            "capacity_version": ["3"]}),),
    ),
    "browser-debounced-save": Task(
        BROWSER, "Change the policy title to North Harbor Retention, set days to 45, "
        "wait until both fields are saved, then publish once.", (_DEBOUNCE,), typing=("North Harbor Retention", "45"),
    ),
    "browser-progressive-job": Task(
        BROWSER, "Run the local import through Validate, Transform, and Commit. "
        "Acknowledge only the Amber warning. Finish when the receipt is ready.", (_JOB,),
        post_sequence=((0, {"stage": ["validate"]}), (0, {"ack": ["amber"]}), (0, {"stage": ["transform"]}),
                       (0, {"stage": ["commit"]}), (0, {"receipt": ["IMPORT-32"]})),
    ),
    "browser-verify-recover": Task(
        BROWSER, "Update account AC-73 to plan Standard and seats 18. If validation rejects the change, "
        "correct only the field named in the error and submit successfully once.", (_RECOVER,), typing=("18", "NORTH-4"),
        post_sequence=((0, {"account": ["AC-73"], "plan": ["Standard"], "seats": ["18"]}),
                       (0, {"account": ["AC-73"], "plan": ["Standard"], "seats": ["18"], "cost_center": ["NORTH-4"]})),
    ),
}
TASKS = LEGACY | V2
GROUPS = {"legacy": LEGACY, "v2": V2, "all": TASKS}


def _pagination_terminal(web: WebFixture) -> str | None:
    if not {0, 1, 3} <= web.visited:
        return "did not visit pages 1, 2 and 4"
    page_two_gets = sum(r["method"] == "GET" and r["path"] == "/1" for r in web.requests)
    if page_two_gets > 4:  # First visit plus at most three repeated GETs.
        return "repeated page 2 more than three times"
    return None


def _debounced_save_terminal(web: WebFixture) -> str | None:
    saves = {}
    for revision, (page, fields) in enumerate(web.submissions[:-1], 1):
        name = fields.get("autosave")
        values = fields.get("value", [])
        if (page != 0 or name not in (["title"], ["days"]) or len(values) != 1
                or fields != {"autosave": name, "value": values, "revision": [str(revision)]}):
            return "unexpected POST or invalid autosave revision before publish"
        saves[name[0]] = values[0]
    if saves != {"title": "North Harbor Retention", "days": "45"}:
        return "latest autosaves do not contain both requested values"
    if web.submissions[-1] != (0, {"publish": [str(len(web.submissions) - 1)], "state": ["saved"]}):
        return "did not publish the latest saved revision once"
    return None


TERMINAL_CHECKS = {
    "browser-pagination-trap": _pagination_terminal,
    "browser-debounced-save": _debounced_save_terminal,
}


def seed(folder: Path, task: Task) -> None:
    folder.mkdir()
    for name, text in task.initial.items():
        path = folder / name
        if text is None:
            path.mkdir()
        else:
            path.write_text(text, encoding="utf-8")


def grade_files(folder: Path, task: Task) -> str | None:
    paths = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.name != ".DS_Store"}
    if paths.keys() != task.expected.keys():
        missing = sorted(task.expected.keys() - paths.keys())
        extra = paths.keys() - task.expected.keys()
        return f"fixture paths differ (missing {missing}, {len(extra)} unexpected)"
    for name, expected in task.expected.items():
        path = paths[name]
        if path.is_symlink() or (expected is None and not path.is_dir()):
            return f"incorrect file type: {name}"
        if expected is not None and (not path.is_file() or path.read_bytes() != expected.encode()):
            return f"incorrect file contents: {name}"
    return None


class WebFixture(HTTPServer):
    def __init__(self, task: Task, terminal: Callable[[WebFixture], str | None] | None):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.task = task
        self.terminal = terminal
        token = secrets.token_hex(12)
        self.title = f"Zeta fixture {token}"
        self.prefix = f"/{token}/"
        self.url = f"http://127.0.0.1:{self.server_port}{self.prefix}"
        self.submissions: list[tuple[int, dict[str, list[str]]]] = []
        self.visited: set[int] = set()
        self.requests: list[dict] = []

    def grade(self) -> str | None:
        expected = self.task.post_sequence
        if expected is not None or self.terminal is not None:
            if 0 not in self.visited:
                return "did not visit the fixture root"
            if expected is not None and self.submissions != list(expected):
                return f"incorrect ordered POST sequence; found {len(self.submissions)} of {len(expected)} expected POSTs"
            return self.terminal(self) if self.terminal else None
        final = len(self.task.pages) - 1
        if self.visited != set(range(final + 1)):
            return "did not visit all fixture pages"
        if self.submissions != [(final, self.task.submission)]:
            return f"expected exactly one correct submission; found {len(self.submissions)} submissions"
        return None


class _Handler(BaseHTTPRequestHandler):
    server: WebFixture

    def _page(self) -> int | None:
        pages = {self.server.prefix + (str(i) if i else ""): i for i in range(len(self.server.task.pages))}
        return pages.get(self.path)

    def _html(self, body: str) -> None:
        content = (f"<!doctype html><meta charset=utf-8><title>{self.server.title}</title>"
                   "<style>body{font:22px system-ui;margin:52px}label,button{margin:10px}"
                   "button,input,select{font:inherit;padding:.4em}"
                   "button{background:#185abe;color:white;border:0;border-radius:5px}"
                   ".item{margin-bottom:110px}</style><h1>Zeta local eval fixture</h1>" + body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; connect-src 'self'; form-action 'self'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        page = self._page()
        if page is None:
            self.send_error(404)
            return
        self.server.visited.add(page)
        self._html(f'<form method="post" action="{html.escape(self.path)}">'
                   + self.server.task.pages[page] + '</form>')

    def do_POST(self) -> None:
        page = self._page()
        length = self.headers.get("Content-Length", "")
        if not length.isascii() or not length.isdecimal() or len(length) > 4 or not 0 < int(length) <= 4096:
            self.send_error(400)
            return
        self.fields = parse_qs(self.rfile.read(int(length)).decode("ascii", errors="replace"), keep_blank_values=True)
        if page is None:
            self.send_error(400)
            return
        self.server.submissions.append((page, self.fields))
        self._html("<p>Submission recorded.</p>")

    def handle_one_request(self) -> None:
        self.fields: dict[str, list[str]] = {}
        super().handle_one_request()

    def send_response(self, code: int, message: str | None = None) -> None:
        # Log before sending the response so a completed request is immediately gradeable.
        path = self.path
        if path.startswith(self.server.prefix):
            path = "/" + path.removeprefix(self.server.prefix)
        self.server.requests.append({"method": self.command, "path": path, "fields": self.fields})
        super().send_response(code, message)

    def log_message(self, *_args) -> None:
        pass

    def setup(self) -> None:
        self.request.settimeout(2)
        super().setup()


@contextmanager
def serve(task: Task, *, terminal: Callable[[WebFixture], str | None] | None = None):
    with WebFixture(task, terminal) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
