// Inline diff computation ported from src/zeta/tui/cards/tool.py, plus tool card DOM rendering.
// All file contents and tool metadata are inserted strictly via textContent (never innerHTML).

const MAX_CARD_LINES = 15;
const MAX_CARD_COLUMNS = 240;
const DIFF_CONTEXT_LINES = 3;

const HUNK_RE = /^@@ -(\d+)(,\d+)? \+(\d+)(,\d+)? @@(.*)$/;
const OSC_RE = /(?:\x1b\]|\x9d)[^\x07\x1b\x9c\x9d]*(?:\x07|\x1b\\|\x9c)/g;
const ESC_RE = /\x1b[PX^_][^\x1b\n]*\x1b\\/g;
const C1_DCS_RE = /\x90[^\x90\x9c\x1b]*(?:\x9c|\x1b\\)/g;
const CSI_UNSUPPORTED_RE = /(?:\x1b\[|\x9b)[0-?]*[ -/]*(?!m)[@-~]/g;
const CSI_SGR_RE = /^\x1b\[[0-?]*[ -/]*m/;
const UNSAFE_CONTROL_RE = /[\x00-\x08\x0b-\x1f\x80-\x9f]/;
const OMITTED_LINE = "  … unchanged lines omitted";
const PAST_COL_PREFIX = "  … change past column ";

function isRecord(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function removeSuffix(value, suffix) {
  return value.endsWith(suffix) ? value.slice(0, -suffix.length) : value;
}

function stripTerminalControls(value) {
  if (typeof value !== "string" || !UNSAFE_CONTROL_RE.test(value)) return value;
  let text = value.replaceAll("\x9b", "\x1b[");
  text = text.replace(OSC_RE, "");
  text = text.replace(C1_DCS_RE, "");
  text = text.replace(ESC_RE, "");
  text = text.replace(CSI_UNSUPPORTED_RE, "");
  const out = [];
  let index = 0;
  while (index < text.length) {
    if (text[index] === "\x1b") {
      const match = CSI_SGR_RE.exec(text.slice(index));
      if (match) {
        out.push(match[0]);
        index += match[0].length;
        continue;
      }
      index += 1;
      continue;
    }
    const code = text.charCodeAt(index);
    if (code === 10 || code === 9 || (code >= 0x20 && !(code >= 0x80 && code <= 0x9f))) {
      out.push(text[index]);
    }
    index += 1;
  }
  return out.join("");
}

function stripDisplayControls(value) {
  return stripTerminalControls(value).replace(/\x1b\[[0-?]*[ -/]*m/g, "");
}

function cardLineCount(value) {
  if (!value) return 0;
  let count = 0;
  for (let i = 0; i < value.length; i++) {
    if (value.charCodeAt(i) === 10) count++;
  }
  return count + (value.endsWith("\n") ? 0 : 1);
}

function boundedCardLines(value) {
  const visible = [];
  let start = 0;
  while (start < value.length && visible.length < MAX_CARD_LINES) {
    const end = value.indexOf("\n", start);
    let line;
    if (end < 0) {
      line = value.slice(start);
      start = value.length;
    } else {
      line = value.slice(start, end);
      start = end + 1;
    }
    visible.push(removeSuffix(line, "\r").slice(0, MAX_CARD_COLUMNS));
  }
  const total = cardLineCount(value);
  return [visible, Math.max(0, total - visible.length)];
}

function* iterCardLines(value, {reverse = false} = {}) {
  if (!reverse) {
    let start = 0;
    while (start < value.length) {
      let end = value.indexOf("\n", start);
      if (end < 0) end = value.length;
      yield removeSuffix(value.slice(start, end), "\r");
      start = end + 1;
    }
    return;
  }
  let end = value.length;
  if (end && value.charCodeAt(end - 1) === 10) end -= 1;
  while (end > 0) {
    const start = value.lastIndexOf("\n", end - 1);
    yield removeSuffix(value.slice(start + 1, end), "\r");
    if (start < 0) return;
    end = start;
  }
}

function commonLinePrefix(oldStr, newStr, limit) {
  if (limit <= 0) return 0;
  const oldIter = iterCardLines(oldStr);
  const newIter = iterCardLines(newStr);
  let count = 0;
  while (count < limit) {
    const oldNext = oldIter.next();
    const newNext = newIter.next();
    if (oldNext.done || newNext.done || oldNext.value !== newNext.value) break;
    count++;
  }
  return count;
}

function commonLineSuffix(oldStr, newStr, limit) {
  if (limit <= 0) return 0;
  const oldIter = iterCardLines(oldStr, {reverse: true});
  const newIter = iterCardLines(newStr, {reverse: true});
  let count = 0;
  while (count < limit) {
    const oldNext = oldIter.next();
    const newNext = newIter.next();
    if (oldNext.done || newNext.done || oldNext.value !== newNext.value) break;
    count++;
  }
  return count;
}

function cardLineWindow(value, start, end) {
  const lines = [];
  let index = 0;
  for (const line of iterCardLines(value)) {
    if (index >= end) break;
    if (index >= start) {
      lines.push(line.slice(0, MAX_CARD_COLUMNS));
      if (lines.length >= MAX_CARD_LINES) break;
    }
    index++;
  }
  return lines;
}

function diffWindowBounds(total, changeStart, changeEnd) {
  if (total === 0) return [0, 0];
  const start = Math.max(0, changeStart - DIFF_CONTEXT_LINES);
  const previewEnd = Math.min(changeEnd, start + MAX_CARD_LINES - DIFF_CONTEXT_LINES);
  const end = Math.min(total, Math.max(start + 1, previewEnd + DIFF_CONTEXT_LINES));
  return [start, Math.min(end, start + MAX_CARD_LINES)];
}

function changedLineBounds(oldStr, newStr) {
  const oldCount = cardLineCount(oldStr);
  const newCount = cardLineCount(newStr);
  const prefix = commonLinePrefix(oldStr, newStr, Math.min(oldCount, newCount));
  const suffixLimit = Math.min(oldCount - prefix, newCount - prefix);
  const suffix = commonLineSuffix(oldStr, newStr, suffixLimit);
  return [prefix, oldCount - suffix, newCount - suffix];
}

// Port of CPython difflib.SequenceMatcher + unified_diff (without ---/+++ header rows).
function findLongestMatch(a, b, b2j, alo, ahi, blo, bhi) {
  let besti = alo;
  let bestj = blo;
  let bestsize = 0;
  let j2len = new Map();
  for (let i = alo; i < ahi; i++) {
    const newj2len = new Map();
    const indices = b2j.get(a[i]);
    if (indices) {
      for (const j of indices) {
        if (j < blo) continue;
        if (j >= bhi) break;
        const k = (j2len.get(j - 1) ?? 0) + 1;
        newj2len.set(j, k);
        if (k > bestsize) {
          besti = i - k + 1;
          bestj = j - k + 1;
          bestsize = k;
        }
      }
    }
    j2len = newj2len;
  }
  return [besti, bestj, bestsize];
}

function getMatchingBlocks(a, b) {
  const la = a.length;
  const lb = b.length;
  const b2j = new Map();
  for (let i = 0; i < lb; i++) {
    const elt = b[i];
    let indices = b2j.get(elt);
    if (!indices) {
      indices = [];
      b2j.set(elt, indices);
    }
    indices.push(i);
  }
  const queue = [[0, la, 0, lb]];
  const matchingBlocks = [];
  while (queue.length) {
    const [alo, ahi, blo, bhi] = queue.pop();
    const [i, j, k] = findLongestMatch(a, b, b2j, alo, ahi, blo, bhi);
    if (k) {
      matchingBlocks.push([i, j, k]);
      if (alo < i && blo < j) queue.push([alo, i, blo, j]);
      if (i + k < ahi && j + k < bhi) queue.push([i + k, ahi, j + k, bhi]);
    }
  }
  matchingBlocks.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2]);
  let i1 = 0;
  let j1 = 0;
  let k1 = 0;
  const nonAdjacent = [];
  for (const [i2, j2, k2] of matchingBlocks) {
    if (i1 + k1 === i2 && j1 + k1 === j2) {
      k1 += k2;
    } else {
      if (k1) nonAdjacent.push([i1, j1, k1]);
      i1 = i2;
      j1 = j2;
      k1 = k2;
    }
  }
  if (k1) nonAdjacent.push([i1, j1, k1]);
  nonAdjacent.push([la, lb, 0]);
  return nonAdjacent;
}

function getOpcodes(a, b) {
  let i = 0;
  let j = 0;
  const answer = [];
  for (const [ai, bj, size] of getMatchingBlocks(a, b)) {
    let tag = "";
    if (i < ai && j < bj) tag = "replace";
    else if (i < ai) tag = "delete";
    else if (j < bj) tag = "insert";
    if (tag) answer.push([tag, i, ai, j, bj]);
    i = ai + size;
    j = bj + size;
    if (size) answer.push(["equal", ai, i, bj, j]);
  }
  return answer;
}

function getGroupedOpcodes(codes, n = DIFF_CONTEXT_LINES) {
  const working = codes.length ? codes.map((c) => [...c]) : [["equal", 0, 1, 0, 1]];
  if (working[0][0] === "equal") {
    const [tag, i1, i2, j1, j2] = working[0];
    working[0] = [tag, Math.max(i1, i2 - n), i2, Math.max(j1, j2 - n), j2];
  }
  if (working[working.length - 1][0] === "equal") {
    const [tag, i1, i2, j1, j2] = working[working.length - 1];
    working[working.length - 1] = [tag, i1, Math.min(i2, i1 + n), j1, Math.min(j2, j1 + n)];
  }
  const nn = n + n;
  const groups = [];
  let group = [];
  for (let [tag, i1, i2, j1, j2] of working) {
    if (tag === "equal" && i2 - i1 > nn) {
      group.push([tag, i1, Math.min(i2, i1 + n), j1, Math.min(j2, j1 + n)]);
      groups.push(group);
      group = [];
      i1 = Math.max(i1, i2 - n);
      j1 = Math.max(j1, j2 - n);
    }
    group.push([tag, i1, i2, j1, j2]);
  }
  if (group.length && !(group.length === 1 && group[0][0] === "equal")) {
    groups.push(group);
  }
  return groups;
}

function formatRangeUnified(start, stop) {
  let beginning = start + 1;
  const length = stop - start;
  if (length === 1) return `${beginning}`;
  if (!length) beginning -= 1;
  return `${beginning},${length}`;
}

function unifiedDiff(a, b, n = DIFF_CONTEXT_LINES) {
  const out = [];
  for (const group of getGroupedOpcodes(getOpcodes(a, b), n)) {
    const first = group[0];
    const last = group[group.length - 1];
    out.push(`@@ -${formatRangeUnified(first[1], last[2])} +${formatRangeUnified(first[3], last[4])} @@`);
    for (const [tag, i1, i2, j1, j2] of group) {
      if (tag === "equal") {
        for (let i = i1; i < i2; i++) out.push(` ${a[i]}`);
        continue;
      }
      if (tag === "replace" || tag === "delete") {
        for (let i = i1; i < i2; i++) out.push(`-${a[i]}`);
      }
      if (tag === "replace" || tag === "insert") {
        for (let j = j1; j < j2; j++) out.push(`+${b[j]}`);
      }
    }
  }
  return out;
}

function offsetHunkHeader(line, oldStart, newStart) {
  const match = HUNK_RE.exec(line);
  if (!match) return line;
  const oldLine = Number.parseInt(match[1], 10) + oldStart;
  const newLine = Number.parseInt(match[3], 10) + newStart;
  return `@@ -${oldLine}${match[2] ?? ""} +${newLine}${match[4] ?? ""} @@${match[5]}`;
}

function unnumberedHunks(lines) {
  return lines.map((line) => (HUNK_RE.test(line) ? "@@" : line));
}

function runLength(lines, start, prefix) {
  let end = start;
  while (end < lines.length && lines[end].startsWith(prefix)) end++;
  return end - start;
}

function diffHead(lines, budget) {
  const preview = [];
  let index = 0;
  let remaining = budget;
  while (index < lines.length && remaining > 0) {
    const removed = runLength(lines, index, "-");
    const added = runLength(lines, index + removed, "+");
    if (removed && removed + added > remaining) {
      const keepRemoved = Math.min(removed, remaining - Math.min(added, Math.floor(remaining / 2)));
      const keepAdded = Math.min(added, remaining - keepRemoved);
      const addedStart = index + removed;
      for (let i = index; i < index + keepRemoved; i++) preview.push(lines[i]);
      for (let i = addedStart; i < addedStart + keepAdded; i++) preview.push(lines[i]);
      return preview;
    }
    preview.push(lines[index]);
    index++;
    remaining--;
  }
  return preview;
}

function capDiffLines(lines) {
  const head = diffHead(lines, MAX_CARD_LINES);
  const visible = head.map((line) => line.slice(0, MAX_CARD_COLUMNS));
  return [visible, Math.max(0, lines.length - visible.length)];
}

// Exact +/- line counts for the changed region; past COUNT_DIFF_LINES, the region bounds.
const COUNT_DIFF_LINES = 2000;

function regionLines(value, start, end) {
  const lines = [];
  let index = 0;
  for (const line of iterCardLines(value)) {
    if (index >= end) break;
    if (index >= start) lines.push(line);
    index++;
  }
  return lines;
}

function changeCounts(oldStr, newStr, prefix, oldChangeEnd, newChangeEnd) {
  if (oldChangeEnd - prefix > COUNT_DIFF_LINES || newChangeEnd - prefix > COUNT_DIFF_LINES) {
    return [newChangeEnd - prefix, oldChangeEnd - prefix];
  }
  let added = 0;
  let removed = 0;
  const opcodes = getOpcodes(regionLines(oldStr, prefix, oldChangeEnd), regionLines(newStr, prefix, newChangeEnd));
  for (const [tag, i1, i2, j1, j2] of opcodes) {
    if (tag === "replace" || tag === "delete") removed += i2 - i1;
    if (tag === "replace" || tag === "insert") added += j2 - j1;
  }
  return [added, removed];
}

function boundedUnifiedDiffDetailed(oldStr, newStr) {
  if (oldStr === newStr) return {lines: [], omitted: 0, added: 0, removed: 0};
  const [prefix, oldChangeEnd, newChangeEnd] = changedLineBounds(oldStr, newStr);
  if (prefix === oldChangeEnd && oldChangeEnd === newChangeEnd) {
    return {lines: [], omitted: 0, added: 0, removed: 0};
  }
  const oldCount = cardLineCount(oldStr);
  const newCount = cardLineCount(newStr);
  const [oldStart, oldEnd] = diffWindowBounds(oldCount, prefix, oldChangeEnd);
  const [newStart, newEnd] = diffWindowBounds(newCount, prefix, newChangeEnd);
  const oldWindow = cardLineWindow(oldStr, oldStart, oldEnd);
  const newWindow = cardLineWindow(newStr, newStart, newEnd);
  let lines = unifiedDiff(oldWindow, newWindow);
  if (!lines.length) {
    return {lines: [`${PAST_COL_PREFIX}${MAX_CARD_COLUMNS}`], omitted: 0, added: 0, removed: 0};
  }
  lines = lines.map((line) => (line.startsWith("@@") ? offsetHunkHeader(line, oldStart, newStart) : line));
  if (oldStart || newStart) lines.splice(1, 0, OMITTED_LINE);
  if (oldEnd < oldCount || newEnd < newCount) lines.push(OMITTED_LINE);
  const [added, removed] = changeCounts(oldStr, newStr, prefix, oldChangeEnd, newChangeEnd);
  const [visible, omitted] = capDiffLines(lines);
  return {lines: visible, omitted, added, removed};
}

export function boundedUnifiedDiff(oldStr, newStr) {
  const result = boundedUnifiedDiffDetailed(oldStr, newStr);
  return [result.lines, result.omitted];
}

function editLineRange(args, structured) {
  const start = isRecord(structured) ? structured.start_line : null;
  const oldStr = isRecord(args) ? args.old_string : null;
  const newStr = isRecord(args) ? args.new_string : null;
  if (!Number.isSafeInteger(start) || start < 1 || typeof oldStr !== "string" || typeof newStr !== "string") {
    return "";
  }
  const [prefix, , newChangeEnd] = changedLineBounds(oldStr, newStr);
  if (newChangeEnd === prefix) return `:${start + Math.max(prefix - 1, 0)}`;
  const first = start + prefix;
  const last = start + newChangeEnd - 1;
  return first === last ? `:${first}` : `:${first}-${last}`;
}

function editArgumentDiffDetailed(args, {startLine = null} = {}) {
  if (!isRecord(args)) return null;
  if (Array.isArray(args.files)) {
    const lines = [];
    let omitted = 0;
    let added = 0;
    let removed = 0;
    for (const file of args.files.slice(0, 16)) {
      if (!isRecord(file) || typeof file.path !== "string") continue;
      const diff = editArgumentDiffDetailed({edits: file.edits});
      if (diff && diff.lines.length) {
        const path = stripTerminalControls(file.path).slice(0, MAX_CARD_COLUMNS);
        lines.push(`--- ${path}`, `+++ ${path}`, ...diff.lines);
        omitted += diff.omitted;
        added += diff.added;
        removed += diff.removed;
      }
    }
    const [visible, hidden] = capDiffLines(lines);
    return {lines: visible, note: `${args.files.length} files`, omitted: omitted + hidden, added, removed};
  }
  const oldStr = args.old_string;
  const newStr = args.new_string;
  if (typeof oldStr === "string" && typeof newStr === "string") {
    const result = boundedUnifiedDiffDetailed(oldStr, newStr);
    const lines = Number.isSafeInteger(startLine) && startLine >= 1 ?
      result.lines.map((line) => (line.startsWith("@@") ? offsetHunkHeader(line, startLine - 1, startLine - 1) : line)) :
      unnumberedHunks(result.lines);
    return {lines, note: "", omitted: result.omitted, added: result.added, removed: result.removed};
  }
  if (Array.isArray(args.edits)) {
    const lines = [];
    let omitted = 0;
    let added = 0;
    let removed = 0;
    for (let i = 0; i < args.edits.length; i++) {
      const edit = args.edits[i];
      if (!isRecord(edit)) continue;
      const oldPart = edit.old_string;
      const newPart = edit.new_string;
      if (typeof oldPart !== "string" || typeof newPart !== "string") continue;
      const snippet = boundedUnifiedDiffDetailed(oldPart, newPart);
      if (snippet.lines.length) {
        let body = unnumberedHunks(snippet.lines);
        if (body.length && body[0] === "@@") body = body.slice(1);
        lines.push(`@@ replacement ${i + 1} @@`, ...body);
        omitted += snippet.omitted;
        added += snippet.added;
        removed += snippet.removed;
      }
    }
    const [visible, hidden] = capDiffLines(lines);
    return {lines: visible, note: `${args.edits.length} replacements`, omitted: omitted + hidden, added, removed};
  }
  return null;
}

export function editArgumentDiff(args) {
  const result = editArgumentDiffDetailed(args);
  return result ? [result.lines, result.note, result.omitted] : null;
}

function diffFromStructured(structured, path) {
  if (!isRecord(structured)) return null;
  for (const key of ["diff", "unified_diff"]) {
    const value = structured[key];
    if (typeof value === "string") {
      const [lines, omitted] = boundedCardLines(value);
      let added = 0;
      let removed = 0;
      for (const line of iterCardLines(value)) {
        if (line.startsWith("+") && !line.startsWith("+++ ")) added++;
        else if (line.startsWith("-") && !line.startsWith("--- ")) removed++;
      }
      return {lines, note: "structured diff", omitted, added, removed};
    }
  }
  const oldVal = structured.old_content ?? structured.before ?? structured.pre_image;
  const newVal = structured.new_content ?? structured.after;
  if (typeof oldVal === "string" && typeof newVal === "string") {
    const body = boundedUnifiedDiffDetailed(oldVal, newVal);
    const [visible, hidden] = capDiffLines([`--- ${path}`, `+++ ${path}`, ...body.lines]);
    return {lines: visible, note: "structured pre-image", omitted: body.omitted + hidden, added: body.added, removed: body.removed};
  }
  return null;
}

function cardPath(args, structured) {
  if (isRecord(args) && typeof args.path === "string" && args.path) {
    return stripTerminalControls(args.path);
  }
  if (isRecord(args) && Array.isArray(args.files)) {
    return `${args.files.length} files`;
  }
  if (isRecord(structured) && typeof structured.path === "string" && structured.path) {
    return stripTerminalControls(structured.path);
  }
  return "<unknown>";
}

export function buildToolDiff({name, args, structured, hasResult, isError, isCanceled, state, argumentsTruncated}) {
  const normalized = typeof name === "string" ? name.trim().toLowerCase() : "";
  if (normalized !== "edit" && normalized !== "write") return null;
  if (isError || isCanceled || state === "Error" || state === "Denied" || state === "Stopped") return null;
  const path = cardPath(args, structured);
  const truncated = argumentsTruncated === true;
  if (normalized === "edit") {
    const isSingle = isRecord(args) && !Array.isArray(args.files) && !Array.isArray(args.edits);
    const startLine = isSingle && isRecord(structured) && Number.isSafeInteger(structured.start_line) && structured.start_line >= 1 ?
      structured.start_line : null;
    const editDiff = editArgumentDiffDetailed(args, {startLine});
    if (editDiff) {
      const lineRange = isSingle ? editLineRange(args, structured) : "";
      if (editDiff.lines.length) {
        return {path, lineRange, ...editDiff, truncated};
      }
      if (truncated) {
        return {
          path, lineRange, lines: [],
          note: "arguments truncated · diff unavailable past 8000-byte limit",
          omitted: 0, added: 0, removed: 0, truncated: true,
        };
      }
    }
  }
  if (!hasResult) return null;
  const structuredDiff = diffFromStructured(structured, path);
  if (structuredDiff && structuredDiff.lines.length) {
    return {path, lineRange: "", ...structuredDiff, truncated};
  }
  const content = isRecord(args) ? args.content : null;
  if (typeof content !== "string") return null;
  const [contentLines, contentOmitted] = boundedCardLines(content);
  if (!contentLines.length) return null;
  const total = contentLines.length + contentOmitted;
  let header;
  let note;
  if (isRecord(structured) && structured.was_overwritten === true) {
    header = [`+++ ${path}`];
    note = "overwritten · pre-image unavailable";
  } else {
    header = ["--- /dev/null", `+++ ${path}`, `@@ -0,0 +1,${total} @@`];
    note = "new file · pre-image unavailable";
  }
  const all = [...header, ...contentLines.map((line) => `+${line}`)];
  const visible = all.slice(0, MAX_CARD_LINES).map((line) => line.slice(0, MAX_CARD_COLUMNS));
  const omitted = total + header.length - visible.length;
  return {path, lineRange: "", lines: visible, note, omitted, added: total, removed: 0, truncated};
}

export function sameDiff(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  if (a.path !== b.path || a.lineRange !== b.lineRange || a.note !== b.note ||
      a.omitted !== b.omitted || a.added !== b.added || a.removed !== b.removed ||
      a.truncated !== b.truncated || a.lines.length !== b.lines.length) return false;
  for (let i = 0; i < a.lines.length; i++) {
    if (a.lines[i] !== b.lines[i]) return false;
  }
  return true;
}

function annotateDiffLines(lines) {
  let oldLine = null;
  let newLine = null;
  let hasNumbers = false;
  const annotated = [];
  for (const raw of lines) {
    const line = stripDisplayControls(raw).slice(0, MAX_CARD_COLUMNS);
    if (line.startsWith("@@")) {
      const match = HUNK_RE.exec(line);
      if (match) {
        oldLine = Number.parseInt(match[1], 10);
        newLine = Number.parseInt(match[3], 10);
        hasNumbers = true;
      } else {
        oldLine = null;
        newLine = null;
      }
      annotated.push({kind: "hunk", text: line, num: ""});
    } else if (line.startsWith("--- ") || line.startsWith("+++ ")) {
      oldLine = null;
      newLine = null;
      annotated.push({kind: "meta", text: line, num: ""});
    } else if (line === OMITTED_LINE || line.startsWith(PAST_COL_PREFIX)) {
      annotated.push({kind: "meta", text: line, num: ""});
    } else if (line.startsWith("+")) {
      const num = newLine !== null ? String(newLine++) : "";
      annotated.push({kind: "add", text: line, num});
    } else if (line.startsWith("-")) {
      const num = oldLine !== null ? String(oldLine++) : "";
      annotated.push({kind: "remove", text: line, num});
    } else if (line.startsWith(" ")) {
      const num = newLine !== null ? String(newLine++) : "";
      if (oldLine !== null) oldLine++;
      annotated.push({kind: "context", text: line, num});
    } else {
      annotated.push({kind: "meta", text: line, num: ""});
    }
  }
  return {annotated, hasNumbers};
}

function el(tag, className, text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

export function renderToolCard(details, row) {
  if (!row.diff) {
    details.classList.remove("tool-diff");
    delete details.dataset.diff;
    if (details.dataset.mode !== "plain") {
      const summary = el("summary");
      summary.append(el("strong"), el("span"));
      const body = el("div", "tool-body");
      body.append(
        el("p", "entry-label", "Arguments"), el("pre", "tool-output"),
        el("p", "entry-label", "Output"), el("pre", "tool-output"),
      );
      details.replaceChildren(summary, body);
      details.dataset.mode = "plain";
    }
    const [summary, body] = details.children;
    summary.firstChild.textContent = row.name;
    summary.lastChild.textContent = row.state;
    body.children[1].textContent = row.args || "Not available";
    body.children[3].textContent = row.text || "No output";
    return;
  }

  const diff = row.diff;
  details.classList.add("tool-diff");
  details.dataset.diff = "true";
  let summary;
  let body;
  if (details.dataset.mode === "diff" && details.children.length === 2) {
    [summary, body] = details.children;
  } else {
    summary = el("summary", "diff-summary");
    body = el("div", "tool-body");
    details.replaceChildren(summary, body);
    details.dataset.mode = "diff";
  }

  const pathLabel = `${stripDisplayControls(diff.path)}${diff.lineRange || ""}`;
  const summaryKey = JSON.stringify([row.name, pathLabel, diff.added, diff.removed, Boolean(diff.truncated), row.state]);
  if (summary.dataset.summaryKey !== summaryKey) {
    const summaryParts = [
      el("strong", "", row.name),
      el("code", "diff-path", pathLabel),
    ];
    const counts = el("span", "diff-counts");
    counts.append(
      el("span", "diff-count-add", `+${diff.added}`),
      document.createTextNode("/"),
      el("span", "diff-count-del", `-${diff.removed}`),
    );
    summaryParts.push(counts);
    if (diff.truncated) summaryParts.push(el("span", "tag diff-truncated", "truncated"));
    summaryParts.push(el("span", "tool-state", row.state));
    summary.replaceChildren(...summaryParts);
    summary.dataset.summaryKey = summaryKey;
  }

  const view = el("div", "diff-view");
  if (diff.lines.length) {
    const {annotated, hasNumbers} = annotateDiffLines(diff.lines);
    const linesBox = el("div", "diff-lines");
    linesBox.setAttribute("role", "region");
    linesBox.setAttribute("aria-label", "Diff");
    for (const item of annotated) {
      const rowEl = el("div", `diff-line diff-${item.kind}`);
      if (hasNumbers) {
        const ln = el("span", "diff-ln", item.num);
        ln.setAttribute("aria-hidden", "true");
        rowEl.append(ln);
      }
      rowEl.append(el("span", "diff-code", item.text));
      linesBox.append(rowEl);
    }
    view.append(linesBox);
  }
  if (diff.omitted > 0) view.append(el("p", "diff-omitted", `… +${diff.omitted} diff lines`));
  if (diff.note) view.append(el("p", "diff-note", diff.note));
  if (diff.truncated && !diff.note.includes("truncated")) {
    view.append(el("p", "diff-note", "arguments truncated · 8000-byte wire limit"));
  }
  const bodyParts = [view];
  if (row.text) bodyParts.push(el("p", "diff-result", row.text));
  body.replaceChildren(...bodyParts);
}
