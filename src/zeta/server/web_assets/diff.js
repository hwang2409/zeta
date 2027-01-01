// Inline diff computation ported from src/zeta/tui/cards/tool.py, plus tool card DOM rendering.
// All file contents and tool metadata are inserted strictly via textContent (never innerHTML).
import {renderPlainToolCard} from "./tool-summary.js";

const MAX_CARD_LINES = 15;
const MAX_CARD_COLUMNS = 240;
const MAX_FULL_DIFF_LINES = 5000;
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

// Port of CPython difflib.SequenceMatcher (with autojunk=True) + unified_diff (without ---/+++ header rows).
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
  // Extend the best match on both ends by non-junk elements (including popular elements
  // excluded from b2j by the autojunk heuristic).
  while (besti > alo && bestj > blo && a[besti - 1] === b[bestj - 1]) {
    besti -= 1;
    bestj -= 1;
    bestsize += 1;
  }
  while (besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] === b[bestj + bestsize]) {
    bestsize += 1;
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
  // CPython difflib.SequenceMatcher autojunk heuristic: when len(b) >= 200,
  // elements occurring more than floor(len(b) / 100) + 1 times are popular and excluded from b2j.
  if (lb >= 200) {
    const ntest = Math.floor(lb / 100) + 1;
    const popular = [];
    for (const [elt, idxs] of b2j) {
      if (idxs.length > ntest) popular.push(elt);
    }
    for (const elt of popular) {
      b2j.delete(elt);
    }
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

function hasLongLine(value, limit = MAX_CARD_COLUMNS) {
  if (typeof value !== "string" || value.length < limit) return false;
  for (const line of iterCardLines(value)) {
    if (line.length >= limit) return true;
  }
  return false;
}

function hasPreviewArtifact(lines) {
  for (const line of lines) {
    if (line === OMITTED_LINE || line.startsWith(PAST_COL_PREFIX)) return true;
  }
  return false;
}

function memoizeFull(fn) {
  let cached = null;
  return () => {
    if (!cached) cached = fn();
    return cached;
  };
}

function regionOpcodes(oldStr, newStr, prefix, oldChangeEnd, newChangeEnd, opcodeCache, getRegions = null) {
  if (opcodeCache) {
    const byNew = opcodeCache.get(oldStr);
    if (byNew?.has(newStr)) return byNew.get(newStr);
  }
  const [oldRegion, newRegion] = getRegions ?
    getRegions() :
    [regionLines(oldStr, prefix, oldChangeEnd), regionLines(newStr, prefix, newChangeEnd)];
  const opcodes = getOpcodes(oldRegion, newRegion);
  if (opcodeCache) {
    let byNew = opcodeCache.get(oldStr);
    if (!byNew) {
      byNew = new Map();
      opcodeCache.set(oldStr, byNew);
    }
    byNew.set(newStr, opcodes);
  }
  return opcodes;
}

function fullUnifiedDiff(oldStr, newStr, {startLine = null, maxLines = MAX_FULL_DIFF_LINES, opcodeCache = null} = {}) {
  if (oldStr === newStr) return {lines: [], capped: 0};
  const [prefix, oldChangeEnd, newChangeEnd] = changedLineBounds(oldStr, newStr);
  if (prefix === oldChangeEnd && oldChangeEnd === newChangeEnd) {
    return {lines: [], capped: 0};
  }
  const oldCount = cardLineCount(oldStr);
  const newCount = cardLineCount(newStr);
  const ctxStart = Math.max(0, prefix - DIFF_CONTEXT_LINES);
  const oldCtxEnd = Math.min(oldCount, oldChangeEnd + DIFF_CONTEXT_LINES);
  const newCtxEnd = Math.min(newCount, newChangeEnd + DIFF_CONTEXT_LINES);
  const oldSlice = regionLines(oldStr, ctxStart, oldCtxEnd);
  const newSlice = regionLines(newStr, ctxStart, newCtxEnd);
  const beforeLen = prefix - ctxStart;
  const oldRegLen = oldChangeEnd - prefix;
  const newRegLen = newChangeEnd - prefix;
  const afterLen = oldCtxEnd - oldChangeEnd;

  let innerOpcodes;
  if (oldRegLen > COUNT_DIFF_LINES || newRegLen > COUNT_DIFF_LINES) {
    innerOpcodes = [];
    if (oldRegLen > 0) innerOpcodes.push(["delete", 0, oldRegLen, 0, 0]);
    if (newRegLen > 0) innerOpcodes.push(["insert", oldRegLen, oldRegLen, 0, newRegLen]);
  } else {
    innerOpcodes = regionOpcodes(
      oldStr,
      newStr,
      prefix,
      oldChangeEnd,
      newChangeEnd,
      opcodeCache,
      () => [
        oldSlice.slice(beforeLen, beforeLen + oldRegLen),
        newSlice.slice(beforeLen, beforeLen + newRegLen),
      ],
    );
  }

  const opcodes = [];
  if (beforeLen > 0) opcodes.push(["equal", 0, beforeLen, 0, beforeLen]);
  for (const [tag, i1, i2, j1, j2] of innerOpcodes) {
    opcodes.push([tag, i1 + beforeLen, i2 + beforeLen, j1 + beforeLen, j2 + beforeLen]);
  }
  if (afterLen > 0) {
    opcodes.push([
      "equal",
      beforeLen + oldRegLen,
      beforeLen + oldRegLen + afterLen,
      beforeLen + newRegLen,
      beforeLen + newRegLen + afterLen,
    ]);
  }

  const numbered = Number.isSafeInteger(startLine) && startLine >= 1;
  const lineOffset = ctxStart + (numbered ? startLine - 1 : 0);
  const out = [];
  let capped = 0;
  const pushLine = (line) => {
    if (out.length < maxLines) out.push(line);
    else capped++;
  };

  for (const group of getGroupedOpcodes(opcodes, DIFF_CONTEXT_LINES)) {
    const first = group[0];
    const last = group[group.length - 1];
    if (numbered) {
      const header = `@@ -${formatRangeUnified(first[1], last[2])} +${formatRangeUnified(first[3], last[4])} @@`;
      pushLine(offsetHunkHeader(header, lineOffset, lineOffset));
    } else {
      pushLine("@@");
    }
    for (const [tag, i1, i2, j1, j2] of group) {
      if (tag === "equal") {
        for (let i = i1; i < i2; i++) pushLine(` ${oldSlice[i]}`);
        continue;
      }
      if (tag === "replace" || tag === "delete") {
        for (let i = i1; i < i2; i++) pushLine(`-${oldSlice[i]}`);
      }
      if (tag === "replace" || tag === "insert") {
        for (let j = j1; j < j2; j++) pushLine(`+${newSlice[j]}`);
      }
    }
  }
  return {lines: out, capped};
}

function fullEditArgumentDiff(args, {startLine = null, maxLines = MAX_FULL_DIFF_LINES, opcodeCache = null} = {}) {
  if (!isRecord(args)) return null;
  if (Array.isArray(args.files)) {
    const out = [];
    let capped = 0;
    const pushLine = (line) => {
      if (out.length < maxLines) out.push(line);
      else capped++;
    };
    for (const file of args.files) {
      if (!isRecord(file) || typeof file.path !== "string") continue;
      const remaining = Math.max(0, maxLines - out.length);
      const diff = fullEditArgumentDiff({edits: file.edits}, {maxLines: remaining, opcodeCache});
      if (diff && (diff.lines.length || diff.capped)) {
        const path = stripTerminalControls(file.path);
        pushLine(`--- ${path}`);
        pushLine(`+++ ${path}`);
        for (const line of diff.lines) pushLine(line);
        capped += diff.capped;
      }
    }
    return {lines: out, capped};
  }
  const oldStr = args.old_string;
  const newStr = args.new_string;
  if (typeof oldStr === "string" && typeof newStr === "string") {
    return fullUnifiedDiff(oldStr, newStr, {startLine, maxLines, opcodeCache});
  }
  if (Array.isArray(args.edits)) {
    const out = [];
    let capped = 0;
    const pushLine = (line) => {
      if (out.length < maxLines) out.push(line);
      else capped++;
    };
    for (let i = 0; i < args.edits.length; i++) {
      const edit = args.edits[i];
      if (!isRecord(edit)) continue;
      const oldPart = edit.old_string;
      const newPart = edit.new_string;
      if (typeof oldPart !== "string" || typeof newPart !== "string") continue;
      const remaining = Math.max(0, maxLines - out.length);
      const snippet = fullUnifiedDiff(oldPart, newPart, {startLine: null, maxLines: remaining, opcodeCache});
      if (snippet.lines.length || snippet.capped) {
        let body = snippet.lines;
        let extraCapped = snippet.capped;
        if (body.length && body[0] === "@@") body = body.slice(1);
        else if (!body.length && extraCapped > 0) extraCapped -= 1;
        pushLine(`@@ replacement ${i + 1} @@`);
        for (const line of body) pushLine(line);
        capped += extraCapped;
      }
    }
    return {lines: out, capped};
  }
  return null;
}

function editHasLongLine(args) {
  if (!isRecord(args)) return false;
  if (Array.isArray(args.files)) {
    return args.files.some((file) => isRecord(file) && (
      (typeof file.path === "string" && file.path.length >= MAX_CARD_COLUMNS) ||
      editHasLongLine({edits: file.edits})
    ));
  }
  if (typeof args.old_string === "string" && typeof args.new_string === "string") {
    return hasLongLine(args.old_string) || hasLongLine(args.new_string);
  }
  if (Array.isArray(args.edits)) {
    return args.edits.some((edit) => isRecord(edit) && (
      hasLongLine(edit.old_string) || hasLongLine(edit.new_string)
    ));
  }
  return false;
}

function changeCounts(oldStr, newStr, prefix, oldChangeEnd, newChangeEnd, opcodeCache = null) {
  if (oldChangeEnd - prefix > COUNT_DIFF_LINES || newChangeEnd - prefix > COUNT_DIFF_LINES) {
    return [newChangeEnd - prefix, oldChangeEnd - prefix];
  }
  let added = 0;
  let removed = 0;
  const opcodes = regionOpcodes(oldStr, newStr, prefix, oldChangeEnd, newChangeEnd, opcodeCache);
  for (const [tag, i1, i2, j1, j2] of opcodes) {
    if (tag === "replace" || tag === "delete") removed += i2 - i1;
    if (tag === "replace" || tag === "insert") added += j2 - j1;
  }
  return [added, removed];
}

function editListChangeCounts(edits, opcodeCache = null) {
  let added = 0;
  let removed = 0;
  if (!Array.isArray(edits)) return [0, 0];
  for (const edit of edits) {
    if (!isRecord(edit)) continue;
    const oldPart = edit.old_string;
    const newPart = edit.new_string;
    if (typeof oldPart !== "string" || typeof newPart !== "string" || oldPart === newPart) continue;
    const [prefix, oldChangeEnd, newChangeEnd] = changedLineBounds(oldPart, newPart);
    if (prefix === oldChangeEnd && oldChangeEnd === newChangeEnd) continue;
    const [partAdded, partRemoved] = changeCounts(oldPart, newPart, prefix, oldChangeEnd, newChangeEnd, opcodeCache);
    added += partAdded;
    removed += partRemoved;
  }
  return [added, removed];
}

function boundedUnifiedDiffDetailed(oldStr, newStr, {opcodeCache = null} = {}) {
  if (oldStr === newStr) return {lines: [], omitted: 0, added: 0, removed: 0};
  const [prefix, oldChangeEnd, newChangeEnd] = changedLineBounds(oldStr, newStr);
  if (prefix === oldChangeEnd && oldChangeEnd === newChangeEnd) {
    return {lines: [], omitted: 0, added: 0, removed: 0};
  }
  const [added, removed] = changeCounts(oldStr, newStr, prefix, oldChangeEnd, newChangeEnd, opcodeCache);
  const oldCount = cardLineCount(oldStr);
  const newCount = cardLineCount(newStr);
  const [oldStart, oldEnd] = diffWindowBounds(oldCount, prefix, oldChangeEnd);
  const [newStart, newEnd] = diffWindowBounds(newCount, prefix, newChangeEnd);
  const oldWindow = cardLineWindow(oldStr, oldStart, oldEnd);
  const newWindow = cardLineWindow(newStr, newStart, newEnd);
  let lines = unifiedDiff(oldWindow, newWindow);
  if (!lines.length) {
    return {lines: [`${PAST_COL_PREFIX}${MAX_CARD_COLUMNS}`], omitted: 0, added, removed};
  }
  lines = lines.map((line) => (line.startsWith("@@") ? offsetHunkHeader(line, oldStart, newStart) : line));
  if (oldStart || newStart) lines.splice(1, 0, OMITTED_LINE);
  if (oldEnd < oldCount || newEnd < newCount) lines.push(OMITTED_LINE);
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

function validEdit(edit) {
  return isRecord(edit) && typeof edit.old_string === "string" && typeof edit.new_string === "string";
}

function countValidEdits(edits) {
  return Array.isArray(edits) ? edits.filter(validEdit).length : 0;
}

function trailingRemovedRun(lines) {
  return lines.length >= MAX_CARD_LINES && lines.slice(MAX_CARD_LINES - 1).every((line) => line.startsWith("-"));
}

// Port of zeta.tui.cards.tool._edits_argument_diff: stop diffing once the card rows are full,
// count the replacements left un-diffed, and still sum +/- counts over every edit.
function editsArgumentDiff(edits, {rowLimit = MAX_CARD_LINES, opcodeCache = null} = {}) {
  const lines = [];
  let omitted = 0;
  let omittedEdits = 0;
  let added = 0;
  let removed = 0;
  for (let i = 0; i < edits.length; i++) {
    if (lines.length >= rowLimit && (lines.length >= MAX_CARD_LINES || !lines[lines.length - 1].startsWith("-"))) {
      const rest = edits.slice(i);
      omittedEdits = countValidEdits(rest);
      const [restAdded, restRemoved] = editListChangeCounts(rest, opcodeCache);
      added += restAdded;
      removed += restRemoved;
      break;
    }
    const edit = edits[i];
    if (!validEdit(edit)) continue;
    const snippet = boundedUnifiedDiffDetailed(edit.old_string, edit.new_string, {opcodeCache});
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
  return {lines: visible, omitted: omitted + hidden, omittedEdits, added, removed};
}

function editArgumentDiffDetailed(args, {startLine = null, opcodeCache = null} = {}) {
  if (!isRecord(args)) return null;
  if (Array.isArray(args.files)) {
    const lines = [];
    let omitted = 0;
    let omittedEdits = 0;
    let added = 0;
    let removed = 0;
    let full = false;
    for (let i = 0; i < args.files.length; i++) {
      const file = args.files[i];
      if (i < 16 && !full && lines.length >= MAX_CARD_LINES && !trailingRemovedRun(lines)) {
        full = true;
        omittedEdits += args.files.slice(i, 16)
          .filter((rest) => isRecord(rest) && typeof rest.path === "string")
          .reduce((sum, rest) => sum + countValidEdits(rest.edits), 0);
      }
      if (!isRecord(file) || typeof file.path !== "string" || !Array.isArray(file.edits)) continue;
      if (i < 16 && !full) {
        const rowLimit = Math.max(1, MAX_CARD_LINES - lines.length - 2);
        const diff = editsArgumentDiff(file.edits, {rowLimit, opcodeCache});
        if (diff.lines.length) {
          const path = stripTerminalControls(file.path).slice(0, MAX_CARD_COLUMNS);
          lines.push(`--- ${path}`, `+++ ${path}`, ...diff.lines);
          omitted += diff.omitted;
          omittedEdits += diff.omittedEdits;
        }
        added += diff.added;
        removed += diff.removed;
      } else {
        const [fileAdded, fileRemoved] = editListChangeCounts(file.edits, opcodeCache);
        added += fileAdded;
        removed += fileRemoved;
      }
    }
    const [visible, hidden] = capDiffLines(lines);
    return {lines: visible, note: `${args.files.length} files`, omitted: omitted + hidden, omittedEdits, added, removed};
  }
  const oldStr = args.old_string;
  const newStr = args.new_string;
  if (typeof oldStr === "string" && typeof newStr === "string") {
    const result = boundedUnifiedDiffDetailed(oldStr, newStr, {opcodeCache});
    const lines = Number.isSafeInteger(startLine) && startLine >= 1 ?
      result.lines.map((line) => (line.startsWith("@@") ? offsetHunkHeader(line, startLine - 1, startLine - 1) : line)) :
      unnumberedHunks(result.lines);
    return {lines, note: "", omitted: result.omitted, omittedEdits: 0, added: result.added, removed: result.removed};
  }
  if (Array.isArray(args.edits)) {
    const diff = editsArgumentDiff(args.edits, {opcodeCache});
    return {...diff, note: `${args.edits.length} replacements`};
  }
  return null;
}

export function editArgumentDiff(args) {
  const result = editArgumentDiffDetailed(args);
  return result ? [result.lines, result.note, result.omitted, result.omittedEdits] : null;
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
      const canExpand = omitted > 0 || hasLongLine(value, MAX_CARD_COLUMNS + 1);
      const buildFull = canExpand ? memoizeFull(() => {
        const fullLines = [];
        for (const line of iterCardLines(value)) {
          if (fullLines.length >= MAX_FULL_DIFF_LINES) break;
          fullLines.push(line);
        }
        return {lines: fullLines, capped: Math.max(0, cardLineCount(value) - fullLines.length)};
      }) : null;
      return {lines, note: "structured diff", omitted, added, removed, canExpand, buildFull};
    }
  }
  const oldVal = structured.old_content ?? structured.before ?? structured.pre_image;
  const newVal = structured.new_content ?? structured.after;
  if (typeof oldVal === "string" && typeof newVal === "string") {
    const opcodeCache = new Map();
    const body = boundedUnifiedDiffDetailed(oldVal, newVal, {opcodeCache});
    const [visible, hidden] = capDiffLines([`--- ${path}`, `+++ ${path}`, ...body.lines]);
    const omitted = body.omitted + hidden;
    const canExpand = omitted > 0 || hasPreviewArtifact(body.lines) || hasLongLine(oldVal) || hasLongLine(newVal);
    const buildFull = canExpand ? memoizeFull(() => {
      const header = [`--- ${path}`, `+++ ${path}`];
      const fullBody = fullUnifiedDiff(oldVal, newVal, {
        startLine: 1,
        maxLines: Math.max(0, MAX_FULL_DIFF_LINES - header.length),
        opcodeCache,
      });
      return {lines: [...header, ...fullBody.lines].slice(0, MAX_FULL_DIFF_LINES), capped: fullBody.capped};
    }) : null;
    return {lines: visible, note: "structured pre-image", omitted, added: body.added, removed: body.removed, canExpand, buildFull};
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
    const opcodeCache = new Map();
    const editDiff = editArgumentDiffDetailed(args, {startLine, opcodeCache});
    if (editDiff) {
      const lineRange = isSingle ? editLineRange(args, structured) : "";
      if (editDiff.lines.length) {
        const canExpand = editDiff.omitted > 0 || editDiff.omittedEdits > 0 ||
          (Array.isArray(args.files) && args.files.length > 16) ||
          hasPreviewArtifact(editDiff.lines) ||
          editHasLongLine(args);
        const buildFull = canExpand ? memoizeFull(() => fullEditArgumentDiff(args, {startLine, opcodeCache}) ?? {lines: [], capped: 0}) : null;
        return {path, lineRange, ...editDiff, truncated, canExpand, buildFull};
      }
      if (truncated) {
        return {
          path, lineRange, lines: [],
          note: "arguments truncated · diff unavailable past 8000-byte limit",
          omitted: 0, omittedEdits: 0, added: 0, removed: 0, truncated: true, canExpand: false, buildFull: null,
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
  const canExpand = omitted > 0 || hasLongLine(content);
  const buildFull = canExpand ? memoizeFull(() => {
    const fullLines = [...header];
    for (const line of iterCardLines(content)) {
      if (fullLines.length >= MAX_FULL_DIFF_LINES) break;
      fullLines.push(`+${line}`);
    }
    return {lines: fullLines, capped: Math.max(0, total + header.length - fullLines.length)};
  }) : null;
  return {path, lineRange: "", lines: visible, note, omitted, added: total, removed: 0, truncated, canExpand, buildFull};
}

export function sameDiff(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  if (a.path !== b.path || a.lineRange !== b.lineRange || a.note !== b.note ||
      a.omitted !== b.omitted || (a.omittedEdits ?? 0) !== (b.omittedEdits ?? 0) || a.added !== b.added || a.removed !== b.removed ||
      a.truncated !== b.truncated || Boolean(a.canExpand) !== Boolean(b.canExpand) ||
      a.lines.length !== b.lines.length) return false;
  for (let i = 0; i < a.lines.length; i++) {
    if (a.lines[i] !== b.lines[i]) return false;
  }
  return true;
}

function annotateDiffLines(lines, {maxColumns = MAX_CARD_COLUMNS} = {}) {
  let oldLine = null;
  let newLine = null;
  let hasNumbers = false;
  const annotated = [];
  for (const raw of lines) {
    const stripped = stripDisplayControls(raw);
    const line = maxColumns !== null ? stripped.slice(0, maxColumns) : stripped;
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

// Port of zeta.tui.cards.tool._omitted_label.
function omittedLabel(count, unit, omittedEdits) {
  const more = omittedEdits === 1 ? "1 more edit" : `${omittedEdits} more edits`;
  if (count > 0 && omittedEdits > 0) return `… +${count} ${unit} and ${more}`;
  if (count > 0) return `… +${count} ${unit}`;
  return `… +${more}`;
}

function el(tag, className, text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

export function renderToolCard(details, row, opts = {}) {
  if (!row.diff) {
    details.classList.remove("tool-diff");
    delete details.dataset.diff;
    delete details.dataset.diffExpanded;
    renderPlainToolCard(details, row, opts);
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
  // The one-line summary is the path for edit and write; show it only when it adds to the path.
  const summaryText = row.summary && row.summary !== stripDisplayControls(diff.path) ? row.summary : "";
  const summaryKey = JSON.stringify([row.name, pathLabel, summaryText, diff.added, diff.removed, Boolean(diff.truncated), row.state]);
  if (summary.dataset.summaryKey !== summaryKey) {
    const summaryParts = [
      el("strong", "", row.name),
      el("code", "diff-path", pathLabel),
    ];
    if (summaryText) {
      const line = el("code", "tool-summary", summaryText);
      line.title = summaryText;
      summaryParts.push(line);
    }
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

  function renderBody({focusToggle = false} = {}) {
    const canExpand = Boolean(diff.canExpand && diff.buildFull);
    if (!canExpand) delete details.dataset.diffExpanded;
    const expanded = canExpand && details.dataset.diffExpanded === "true";
    const active = expanded ? diff.buildFull() : {lines: diff.lines, capped: 0};

    const view = el("div", "diff-view");
    let linesBox = null;
    let scrollHint = null;
    if (active.lines.length) {
      const {annotated, hasNumbers} = annotateDiffLines(active.lines, {
        maxColumns: expanded ? null : MAX_CARD_COLUMNS,
      });
      linesBox = el("div", expanded ? "diff-lines diff-lines-full" : "diff-lines");
      linesBox.setAttribute("role", "region");
      linesBox.setAttribute("aria-label", expanded ? "Full diff" : "Diff");
      linesBox.tabIndex = 0;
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
      scrollHint = el("p", "diff-scroll-hint", "← Scroll sideways for long lines →");
      scrollHint.hidden = true;
      const syncOverflow = () => {
        if (!linesBox.isConnected) return;
        const maxLeft = linesBox.scrollWidth - linesBox.clientWidth;
        const hasOverflow = maxLeft > 1;
        scrollHint.hidden = !hasOverflow;
        if (!hasOverflow) {
          delete linesBox.dataset.overflowX;
          return;
        }
        const atStart = linesBox.scrollLeft <= 1;
        const atEnd = linesBox.scrollLeft >= maxLeft - 1;
        linesBox.dataset.overflowX = atStart ? "right" : atEnd ? "left" : "both";
      };
      linesBox.addEventListener("scroll", syncOverflow, {passive: true});
      view.append(linesBox);
      requestAnimationFrame(syncOverflow);
    }

    const actions = el("div", "diff-actions");
    const omittedEdits = diff.omittedEdits ?? 0;
    if (!expanded && (diff.omitted > 0 || omittedEdits > 0)) {
      actions.append(el("p", "diff-omitted", omittedLabel(diff.omitted, "diff lines", omittedEdits)));
    } else if (expanded && active.capped > 0) {
      actions.append(
        el("p", "diff-omitted", `Showing first ${MAX_FULL_DIFF_LINES} diff lines (${active.capped} more omitted · ${MAX_FULL_DIFF_LINES}-line display limit)`),
      );
    }
    let toggleBtn = null;
    if (canExpand) {
      toggleBtn = el("button", "diff-expand", expanded ? "Show preview" : "Show full diff");
      toggleBtn.type = "button";
      toggleBtn.setAttribute("aria-expanded", expanded ? "true" : "false");
      toggleBtn.addEventListener("click", () => {
        if (details.dataset.diffExpanded === "true") delete details.dataset.diffExpanded;
        else details.dataset.diffExpanded = "true";
        renderBody({focusToggle: true});
      });
      actions.append(toggleBtn);
    }
    if (scrollHint) actions.append(scrollHint);
    if (actions.childNodes.length) view.append(actions);

    if (diff.note) view.append(el("p", "diff-note", diff.note));
    if (diff.truncated && !diff.note.includes("truncated")) {
      view.append(el("p", "diff-note", "arguments truncated · 8000-byte wire limit"));
    }
    const bodyParts = [view];
    if (row.text) bodyParts.push(el("p", "diff-result", row.text));
    body.replaceChildren(...bodyParts);
    if (focusToggle && toggleBtn) toggleBtn.focus();
  }

  renderBody();
}
