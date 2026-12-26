import type { VctxContentBlock, VctxTextBlock } from "./types.ts";

/** Explicit sentinel recommended by HSA (arXiv:2612.06911) to avoid fabricated placeholders. */
export const UNKNOWN_SENTINEL = "UNKNOWN";

const EXCLUDED_TOOLS = new Set([
  "bash",
  "powershell",
  "exec",
  "shell",
  "write",
  "edit",
  "delete",
  "rm",
  "mv",
  "cp",
  "mkdir",
  "read_ref",
]);

const SEARCH_OR_LOOKUP_EXACT = new Set([
  "read",
  "grep",
  "find",
  "ls",
  "rg",
  "ripgrep",
  "glob",
  "search",
  "lookup",
  "list",
  "query",
  "read_file",
  "get_file",
  "list_files",
  "list_dir",
  "find_files",
  "search_files",
  "search_code",
  "code_search",
  "file_search",
]);

const MUTATING_TOKENS = new Set([
  "write",
  "edit",
  "delete",
  "remove",
  "create",
  "update",
  "set",
  "put",
  "post",
  "patch",
  "exec",
  "run",
  "bash",
  "shell",
  "powershell",
]);

const LOOKUP_TOKENS = new Set([
  "read",
  "grep",
  "find",
  "ls",
  "rg",
  "glob",
  "search",
  "lookup",
  "list",
  "query",
]);

export function isSearchOrLookupTool(toolName: string): boolean {
  const normalized = toolName.trim().toLowerCase();
  if (!normalized || EXCLUDED_TOOLS.has(normalized)) {
    return false;
  }
  if (SEARCH_OR_LOOKUP_EXACT.has(normalized)) {
    return true;
  }

  const tokens = normalized.split(/[^a-z0-9]+/).filter(Boolean);
  if (tokens.length === 0) {
    return false;
  }
  if (tokens.some((token) => MUTATING_TOKENS.has(token))) {
    return false;
  }
  return tokens.some((token) => LOOKUP_TOKENS.has(token));
}

export function isSilentEmptyText(text: string): boolean {
  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return true;
  }
  if (/^\[\s*\]$/.test(trimmed)) {
    return true;
  }
  if (/^\{\s*\}$/.test(trimmed)) {
    return true;
  }
  return false;
}

export function formatEmptyResultEnvelope(toolName: string): string {
  const safeName = toolName.trim() || UNKNOWN_SENTINEL;
  return `EMPTY_RESULT: Tool "${safeName}" returned 0 matches/bytes. Verify path, pattern, or broaden query before proceeding.`;
}

function isTextBlock(block: VctxContentBlock): block is VctxTextBlock {
  return block.type === "text" && typeof (block as { text?: unknown }).text === "string";
}

export interface HsaWrapResult {
  wrapped: boolean;
  content: VctxTextBlock[] | undefined;
  text: string;
}

export function applyHsaEmptyWrapper(
  toolName: string,
  content: readonly VctxContentBlock[],
  isError: boolean,
): HsaWrapResult {
  let hasNonTextBlock = false;
  const textParts: string[] = [];

  for (const block of content) {
    if (isTextBlock(block)) {
      textParts.push(block.text);
    } else {
      hasNonTextBlock = true;
    }
  }

  const combinedText = textParts.join("\n");

  // Safety invariant: never wrap errors, non-text outputs, or non-search tools.
  if (isError || hasNonTextBlock || !isSearchOrLookupTool(toolName)) {
    return {
      wrapped: false,
      content: undefined,
      text: combinedText,
    };
  }

  if (!isSilentEmptyText(combinedText)) {
    return {
      wrapped: false,
      content: undefined,
      text: combinedText,
    };
  }

  const envelope = formatEmptyResultEnvelope(toolName);
  return {
    wrapped: true,
    content: [{ type: "text", text: envelope }],
    text: envelope,
  };
}
