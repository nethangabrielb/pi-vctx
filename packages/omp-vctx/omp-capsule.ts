import type { CallDescriber } from "../core/types.ts";

const MAX_OPS = 6;
const MAX_PATHS = 12;
const MAX_NAMES = 16;
const PATH_CHARS = 56;
const NAME = /^[A-Za-z_$][\w$]*/;
// Top-level helpers in an eval cell stay callable for the rest of the session.
const HELPER = /^[ \t]*(?:(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(\([^()]{0,80}\)|[\w$]+)\s*=>|(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*(\([^()]{0,80}\)))/;

function clip(text: string, max: number): string {
  const line = text.replace(/\s+/g, " ").trim();
  return line.length <= max ? line : `${line.slice(0, max - 1)}…`;
}

/** Keeps the end of a path, because that is the part that names the file. */
function clipPath(value: string): string {
  const full = /^https?:/.test(value) ? value.split(/[?#]/)[0]! : value;
  if (full.length <= PATH_CHARS) return full;
  const tail = full.slice(1 - PATH_CHARS);
  return `…${tail.slice(Math.max(0, tail.indexOf("/")))}`;
}

function listed(items: readonly string[], max: number): string {
  return items.slice(0, max).join(", ") + (items.length > max ? `, +${items.length - max} more` : "");
}

/** Splits at top-level `;` and newlines, skipping strings, so nested helpers are not reported.
 * With `commas`, splits a declaration or pattern into its items instead. */
function splitTopLevel(code: string, commas = false): string[] {
  const out: string[] = [];
  let depth = 0, from = 0, quote = "";
  for (let i = 0; i < code.length; i++) {
    const ch = code[i]!;
    if (quote) {
      if (ch === "\\") i++;
      else if (ch === quote) quote = "";
    } else if (ch === "'" || ch === '"' || ch === "`") quote = ch;
    else if (ch === "{" || ch === "(" || ch === "[") depth++;
    else if (ch === "}" || ch === ")" || ch === "]") {
      depth = Math.max(0, depth - 1);
      // `function f() {}` needs no semicolon before the next statement.
      if (depth === 0 && ch === "}" && !commas) { out.push(code.slice(from, i + 1)); from = i + 1; }
    } else if (depth === 0 && (commas ? ch === "," : ch === ";" || ch === "\n")) { out.push(code.slice(from, i)); from = i + 1; }
  }
  out.push(code.slice(from));
  return out;
}

export function helperSignatures(code: string): string[] {
  const found: string[] = [];
  for (const statement of splitTopLevel(code)) {
    const m = HELPER.exec(statement);
    if (m) found.push(clip(`${m[1] ?? m[3]}${(m[2] ?? m[4])!.startsWith("(") ? m[2] ?? m[4] : `(${m[2]})`}`, 90));
  }
  return found;
}

function declaredBy(item: string): string[] {
  const target = item.trim();
  const plain = NAME.exec(target);
  if (plain) return [plain[0]];
  const pattern = /^[[{]([\s\S]*?)[\]}]\s*(?:=|$)/.exec(target);
  // In `{key: name = fallback, ...rest}` only `name` and `rest` exist afterwards.
  return pattern ? splitTopLevel(pattern[1]!, true).flatMap((part) => declaredBy(part.trim().replace(/^\.\.\.|^[\w$]+\s*:/, ""))) : [];
}

/** Top-level variables an eval cell leaves in the kernel, other than the helpers listed above. */
export function dataNames(code: string): string[] {
  const names = new Set<string>();
  let declaring = false;
  for (const raw of splitTopLevel(code)) {
    const statement = raw.trim();
    if (!statement) continue;
    const declaration = /^(?:const|let|var)\s+([\s\S]*)/.exec(statement);
    // `const {a} = x, b = 1` arrives in two pieces, because statements also end at a closing brace.
    const continued: boolean = declaring && /^[=,.:?|&+)]/.test(statement);
    if (declaration) for (const item of splitTopLevel(declaration[1]!, true)) declaredBy(item).forEach((n) => names.add(n));
    else if (continued) for (const item of splitTopLevel(statement, true).slice(1)) declaredBy(item).forEach((n) => names.add(n));
    else if (/^[A-Za-z_$][\w$]*\s*=(?![=>])/.test(statement)) names.add(NAME.exec(statement)![0]);
    declaring = declaration !== null || continued;
  }
  for (const helper of helperSignatures(code)) names.delete(NAME.exec(helper)![0]);
  return [...names];
}

/** OMP records what each eval cell did. Without it, a capsule could only say "eval". */
export const describeOmpCall: CallDescriber = (call, result) => {
  if (call.name !== "eval") return undefined;
  const cells = ((result as { details?: { cells?: Array<{ statusEvents?: Array<Record<string, unknown>> }> } } | undefined)?.details?.cells) ?? [];
  const ops = new Set<string>();
  const paths = new Map<string, Set<string>>();
  for (const event of cells.flatMap((cell) => cell.statusEvents ?? [])) {
    if (event.op === "run") ops.add(`$ ${clip(String(event.cmd ?? ""), 60)} (${event.code})`);
    else if (typeof event.path === "string") paths.set(String(event.op), (paths.get(String(event.op)) ?? new Set()).add(clipPath(event.path)));
    else if (event.op === "edit" || event.op === "commit") ops.add(event.error ? `${event.op} failed` : String(event.op));
  }
  const trail = [...ops].slice(0, MAX_OPS);
  if (ops.size > MAX_OPS) trail.push(`+${ops.size - MAX_OPS} more`);
  for (const [op, found] of paths) trail.push(`${op} ${listed([...found], MAX_PATHS)}`);
  const code = typeof call.arguments.code === "string" ? call.arguments.code : "";
  const helpers = helperSignatures(code), data = dataNames(code);
  if (helpers.length > 0) trail.push(`defines ${helpers.join(", ")}`);
  if (data.length > 0) trail.push(`sets ${listed(data, MAX_NAMES)}`);
  return trail.join("; ") || undefined;
};
