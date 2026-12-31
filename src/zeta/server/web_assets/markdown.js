// Safe, bounded Markdown subset renderer built strictly with DOM APIs and textContent.
// Never uses innerHTML or HTML pass-through; all raw HTML tags stay literal text.

export const MAX_MARKDOWN_LENGTH = 16000;
export const MAX_MARKDOWN_LINES = 400;
const MAX_DEPTH = 4;
const MAX_BLOCKS = 400;
const MAX_INLINE_STEPS = 8000;

const ASCII_ESCAPABLE = new Set("\\`*_{}[]()#+-.!~|<>\"'");
const ALNUM_RE = /[A-Za-z0-9]/;
const LANG_RE = /^[A-Za-z0-9_+-]{1,32}$/;
const HEADING_RE = /^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$/;
const FENCE_RE = /^ {0,3}(`{3,}|~{3,})([^\r\n]*)$/;
const HR_RE = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const QUOTE_RE = /^ {0,3}> ?(.*)$/;
const UL_RE = /^( {0,3})([-*+])[ \t]+(.*)$/;
const OL_RE = /^( {0,3})(\d{1,9})([.)])[ \t]+(.*)$/;
const TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$/;

export function safeHref(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 2048 || /[\s\x00-\x1f\x7f]/.test(trimmed)) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    return parsed.href;
  } catch {
    return null;
  }
}

function isBoundaryWhitespace(ch) {
  return ch === "" || ch === " " || ch === "\t" || ch === "\n" || ch === "\r";
}

function isAlnum(ch) {
  return ch !== "" && ALNUM_RE.test(ch);
}

function findMatchingBracket(text, start) {
  let i = start + 1;
  while (i < text.length) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length) {
      i += 2;
      continue;
    }
    if (ch === "`") {
      let ticks = 1;
      while (i + ticks < text.length && text[i + ticks] === "`") ticks++;
      const close = findClosingTicks(text, i + ticks, ticks);
      i = close >= 0 ? close + ticks : i + ticks;
      continue;
    }
    if (ch === "]") return i;
    if (ch === "[") return -1;
    i++;
  }
  return -1;
}

function findClosingTicks(text, from, count) {
  let i = from;
  while (i < text.length) {
    const idx = text.indexOf("`", i);
    if (idx < 0) return -1;
    let run = 1;
    while (idx + run < text.length && text[idx + run] === "`") run++;
    if (run === count) return idx;
    i = idx + run;
  }
  return -1;
}

function parseLinkDestination(text, openParen) {
  let i = openParen + 1;
  while (i < text.length && (text[i] === " " || text[i] === "\t")) i++;
  if (i >= text.length) return null;
  if (text[i] === "<") {
    const end = text.indexOf(">", i + 1);
    if (end < 0) return null;
    const raw = text.slice(i + 1, end);
    let close = end + 1;
    while (close < text.length && (text[close] === " " || text[close] === "\t")) close++;
    if (text[close] !== ")") return null;
    return {url: raw, end: close};
  }
  const start = i;
  let depth = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") break;
    if (ch === "(") {
      depth++;
      if (depth > 2) return null;
    } else if (ch === ")") {
      if (depth === 0) break;
      depth--;
    }
    i++;
  }
  if (i >= text.length || text[i] !== ")" || i === start) return null;
  return {url: text.slice(start, i), end: i};
}

function findDelimiterClose(text, from, delim, underscoreWordBound) {
  const len = delim.length;
  const marker = delim[0];
  let i = from;
  while (i <= text.length - len) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length) {
      i += 2;
      continue;
    }
    if (ch === "`") {
      let ticks = 1;
      while (i + ticks < text.length && text[i + ticks] === "`") ticks++;
      const close = findClosingTicks(text, i + ticks, ticks);
      i = close >= 0 ? close + ticks : i + ticks;
      continue;
    }
    if (ch === marker && text.startsWith(delim, i)) {
      const prev = i > 0 ? text[i - 1] : "";
      const next = i + len < text.length ? text[i + len] : "";
      const beforeExact = prev !== marker;
      const afterExact = next !== marker;
      if (!isBoundaryWhitespace(prev) && (len > 1 || (beforeExact && afterExact))) {
        if (!underscoreWordBound || !isAlnum(next)) return i;
      }
    }
    i++;
  }
  return -1;
}

function appendInline(parent, text, {depth = 0, inLink = false, budget = {steps: 0}} = {}) {
  if (!text) return;
  if (depth >= MAX_DEPTH) {
    parent.append(document.createTextNode(text));
    return;
  }
  const unmatched = new Set();
  let buf = "";
  const flush = () => {
    if (buf) {
      parent.append(document.createTextNode(buf));
      buf = "";
    }
  };

  let i = 0;
  while (i < text.length) {
    if (++budget.steps > MAX_INLINE_STEPS) {
      buf += text.slice(i);
      break;
    }
    const ch = text[i];

    // Backslash escape for ASCII punctuation or hard line break.
    if (ch === "\\" && i + 1 < text.length) {
      const next = text[i + 1];
      if (next === "\n") {
        flush();
        parent.append(document.createElement("br"));
        i += 2;
        continue;
      }
      if (ASCII_ESCAPABLE.has(next)) {
        buf += next;
        i += 2;
        continue;
      }
    }

    // Hard line break: two or more spaces followed by newline.
    if (ch === " " && text[i + 1] === " ") {
      let sp = i + 2;
      while (sp < text.length && text[sp] === " ") sp++;
      if (text[sp] === "\n") {
        flush();
        parent.append(document.createElement("br"));
        i = sp + 1;
        continue;
      }
    }

    // Inline code span.
    if (ch === "`") {
      let ticks = 1;
      while (i + ticks < text.length && text[i + ticks] === "`") ticks++;
      const close = findClosingTicks(text, i + ticks, ticks);
      if (close >= 0) {
        let content = text.slice(i + ticks, close);
        if (content.length >= 2 && content.startsWith(" ") && content.endsWith(" ") && /[^ ]/.test(content)) {
          content = content.slice(1, -1);
        }
        flush();
        const code = document.createElement("code");
        code.textContent = content;
        parent.append(code);
        i = close + ticks;
        continue;
      }
      buf += text.slice(i, i + ticks);
      i += ticks;
      continue;
    }

    // Markdown link [label](url).
    if (ch === "[" && !inLink) {
      const closeBracket = findMatchingBracket(text, i);
      if (closeBracket > i && text[closeBracket + 1] === "(") {
        const dest = parseLinkDestination(text, closeBracket + 1);
        if (dest) {
          const href = safeHref(dest.url);
          if (href) {
            flush();
            const anchor = document.createElement("a");
            anchor.setAttribute("href", href);
            anchor.setAttribute("target", "_blank");
            anchor.setAttribute("rel", "noopener noreferrer");
            appendInline(anchor, text.slice(i + 1, closeBracket), {depth: depth + 1, inLink: true, budget});
            parent.append(anchor);
            i = dest.end + 1;
            continue;
          }
          // Non-http/https links stay plain text.
          buf += text.slice(i, dest.end + 1);
          i = dest.end + 1;
          continue;
        }
      }
    }

    // Bare http(s) autolink.
    if (!inLink && (ch === "h") && (text.startsWith("https://", i) || text.startsWith("http://", i))) {
      const prev = i > 0 ? text[i - 1] : "";
      if (isBoundaryWhitespace(prev) || prev === "(" || prev === "[") {
        let end = i;
        while (end < text.length && !/[\s<>"'`]/.test(text[end])) end++;
        let candidate = text.slice(i, end);
        let trailing = "";
        while (candidate.length > 8 && /[.,;:!?)]$/.test(candidate)) {
          if (candidate.endsWith(")")) {
            const opens = (candidate.match(/\(/g) || []).length;
            const closes = (candidate.match(/\)/g) || []).length;
            if (closes <= opens) break;
          }
          trailing = candidate.slice(-1) + trailing;
          candidate = candidate.slice(0, -1);
        }
        const href = safeHref(candidate);
        if (href) {
          flush();
          const anchor = document.createElement("a");
          anchor.setAttribute("href", href);
          anchor.setAttribute("target", "_blank");
          anchor.setAttribute("rel", "noopener noreferrer");
          anchor.textContent = candidate;
          parent.append(anchor);
          i += candidate.length;
          continue;
        }
      }
    }

    // Strong + emphasis (*** / ___), strong (** / __), emphasis (* / _), strikethrough (~~).
    if (ch === "*" || ch === "_" || ch === "~") {
      let delim = "";
      if (ch === "~") {
        if (text.startsWith("~~", i) && text[i + 2] !== "~") delim = "~~";
      } else if (text.startsWith(ch + ch + ch, i) && text[i + 3] !== ch) {
        delim = ch + ch + ch;
      } else if (text.startsWith(ch + ch, i) && text[i + 2] !== ch) {
        delim = ch + ch;
      } else if (text[i + 1] !== ch) {
        delim = ch;
      }
      if (delim && !unmatched.has(delim)) {
        const prev = i > 0 ? text[i - 1] : "";
        const next = i + delim.length < text.length ? text[i + delim.length] : "";
        const underscoreBound = ch === "_";
        if (!isBoundaryWhitespace(next) && (!underscoreBound || !isAlnum(prev))) {
          const close = findDelimiterClose(text, i + delim.length, delim, underscoreBound);
          if (close > i + delim.length) {
            flush();
            const inner = text.slice(i + delim.length, close);
            let outerEl;
            let targetEl;
            if (delim === "~~") {
              outerEl = targetEl = document.createElement("del");
            } else if (delim.length === 3) {
              outerEl = document.createElement("strong");
              targetEl = document.createElement("em");
              outerEl.append(targetEl);
            } else if (delim.length === 2) {
              outerEl = targetEl = document.createElement("strong");
            } else {
              outerEl = targetEl = document.createElement("em");
            }
            appendInline(targetEl, inner, {depth: depth + 1, inLink, budget});
            parent.append(outerEl);
            i = close + delim.length;
            continue;
          }
          unmatched.add(delim);
        }
      }
    }

    buf += ch;
    i++;
  }
  flush();
}

function splitTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  const cells = [];
  let cur = "";
  let inCode = false;
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === "`") {
      inCode = !inCode;
      cur += "`";
    } else if (!inCode && trimmed[i] === "\\" && trimmed[i + 1] === "|") {
      cur += "|";
      i++;
    } else if (!inCode && trimmed[i] === "|") {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += trimmed[i];
    }
  }
  cells.push(cur.trim());
  return cells;
}

function isTableStart(lines, index) {
  if (index + 1 >= lines.length) return false;
  const header = lines[index];
  const sep = lines[index + 1];
  return header.includes("|") && TABLE_SEP_RE.test(sep);
}

function startsBlock(lines, index) {
  const line = lines[index];
  return (
    FENCE_RE.test(line) ||
    HEADING_RE.test(line) ||
    HR_RE.test(line) ||
    QUOTE_RE.test(line) ||
    UL_RE.test(line) ||
    OL_RE.test(line) ||
    isTableStart(lines, index)
  );
}

function parseBlocks(lines, parent, {depth = 0, budget = {blocks: 0, steps: 0}} = {}) {
  let i = 0;
  while (i < lines.length) {
    if (++budget.blocks > MAX_BLOCKS) {
      const rest = lines.slice(i).join("\n");
      if (rest) {
        const p = document.createElement("p");
        p.className = "entry-plain";
        p.textContent = rest;
        parent.append(p);
      }
      return;
    }

    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }

    // Fenced code block.
    const fenceMatch = FENCE_RE.exec(line);
    if (fenceMatch) {
      const fence = fenceMatch[1];
      const fenceChar = fence[0];
      const info = fenceMatch[2].trim().split(/\s+/)[0] || "";
      const codeLines = [];
      i++;
      while (i < lines.length) {
        const closeMatch = FENCE_RE.exec(lines[i]);
        if (closeMatch && closeMatch[1][0] === fenceChar && closeMatch[1].length >= fence.length && !closeMatch[2].trim()) {
          i++;
          break;
        }
        codeLines.push(lines[i]);
        i++;
      }
      const pre = document.createElement("pre");
      pre.className = "md-code";
      const code = document.createElement("code");
      if (LANG_RE.test(info)) code.dataset.lang = info.toLowerCase();
      code.textContent = codeLines.join("\n");
      pre.append(code);
      parent.append(pre);
      continue;
    }

    // Heading.
    const headingMatch = HEADING_RE.exec(line);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const heading = document.createElement(`h${level}`);
      const content = (headingMatch[2] || "").replace(/[ \t]+#+$/, "").trim();
      appendInline(heading, content, {depth: depth + 1, budget});
      parent.append(heading);
      i++;
      continue;
    }

    // Horizontal rule.
    if (HR_RE.test(line)) {
      parent.append(document.createElement("hr"));
      i++;
      continue;
    }

    // Blockquote.
    if (QUOTE_RE.test(line)) {
      const quoteLines = [];
      while (i < lines.length) {
        const m = QUOTE_RE.exec(lines[i]);
        if (!m) break;
        quoteLines.push(m[1]);
        i++;
      }
      const bq = document.createElement("blockquote");
      if (depth + 1 < MAX_DEPTH) {
        parseBlocks(quoteLines, bq, {depth: depth + 1, budget});
      } else {
        const p = document.createElement("p");
        p.textContent = quoteLines.join("\n");
        bq.append(p);
      }
      parent.append(bq);
      continue;
    }

    // Pipe table.
    if (isTableStart(lines, i)) {
      const headerCells = splitTableRow(lines[i]);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        bodyRows.push(splitTableRow(lines[i]));
        i++;
      }
      const wrap = document.createElement("div");
      wrap.className = "md-table-wrap";
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      const headTr = document.createElement("tr");
      for (const cell of headerCells) {
        const th = document.createElement("th");
        appendInline(th, cell, {depth: depth + 1, budget});
        headTr.append(th);
      }
      thead.append(headTr);
      table.append(thead);
      if (bodyRows.length) {
        const tbody = document.createElement("tbody");
        for (const cells of bodyRows) {
          const tr = document.createElement("tr");
          for (let col = 0; col < headerCells.length; col++) {
            const td = document.createElement("td");
            appendInline(td, cells[col] ?? "", {depth: depth + 1, budget});
            tr.append(td);
          }
          tbody.append(tr);
        }
        table.append(tbody);
      }
      wrap.append(table);
      parent.append(wrap);
      continue;
    }

    // Unordered or ordered list.
    const ulMatch = UL_RE.exec(line);
    const olMatch = ulMatch ? null : OL_RE.exec(line);
    if (ulMatch || olMatch) {
      const ordered = Boolean(olMatch);
      const listEl = document.createElement(ordered ? "ol" : "ul");
      if (ordered) {
        const startNum = Number.parseInt(olMatch[2], 10);
        if (Number.isSafeInteger(startNum) && startNum !== 1) listEl.start = startNum;
      }
      const itemRe = ordered ? OL_RE : UL_RE;
      while (i < lines.length) {
        const m = itemRe.exec(lines[i]);
        if (!m) break;
        const itemLines = [ordered ? m[4] : m[3]];
        i++;
        while (i < lines.length && lines[i].trim()) {
          if (itemRe.test(lines[i]) || (ordered ? UL_RE : OL_RE).test(lines[i])) break;
          if (/^ {2,}|\t/.test(lines[i])) {
            itemLines.push(lines[i].replace(/^(?: {2,4}|\t)/, ""));
            i++;
          } else {
            break;
          }
        }
        const li = document.createElement("li");
        const hasNestedBlock = itemLines.length > 1 && itemLines.some((_, idx) => idx > 0 && startsBlock(itemLines, idx));
        if (hasNestedBlock && depth + 1 < MAX_DEPTH) {
          parseBlocks(itemLines, li, {depth: depth + 1, budget});
        } else {
          appendInline(li, itemLines.join("\n"), {depth: depth + 1, budget});
        }
        listEl.append(li);
      }
      parent.append(listEl);
      continue;
    }

    // Paragraph.
    const paraLines = [line];
    i++;
    while (i < lines.length && lines[i].trim() && !startsBlock(lines, i)) {
      paraLines.push(lines[i]);
      i++;
    }
    const p = document.createElement("p");
    appendInline(p, paraLines.join("\n"), {depth: depth + 1, budget});
    parent.append(p);
  }
}

export function renderMarkdown(container, text, {maxLength = MAX_MARKDOWN_LENGTH, maxLines = MAX_MARKDOWN_LINES} = {}) {
  if (typeof text !== "string" || !text) {
    delete container.dataset.plain;
    container.replaceChildren();
    return;
  }
  const normalized = text.replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");
  if (normalized.length > maxLength || lines.length > maxLines) {
    container.dataset.plain = "true";
    const p = document.createElement("p");
    p.className = "entry-plain";
    p.textContent = text;
    container.replaceChildren(p);
    return;
  }
  delete container.dataset.plain;
  const fragment = document.createDocumentFragment();
  parseBlocks(lines, fragment);
  container.replaceChildren(fragment);
}
