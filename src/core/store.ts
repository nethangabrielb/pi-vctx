import { createHash, randomBytes } from "node:crypto";
import {
  chmodSync,
  closeSync,
  constants as fsConstants,
  copyFileSync,
  fstatSync,
  linkSync,
  lstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { UNKNOWN_SENTINEL } from "./hsa.ts";
import type { ManifestEntry } from "./types.ts";

const VALID_REF_ID = /^obs_\d+$/;
const VALID_ATTACHMENT = /^obs_\d+(?:-\d+)?\.[a-z0-9]+$/;
const REF_FILENAME_PATTERN = /^obs_(\d+)\.txt$/;
const FILE_ORIENTED_TOOLS = new Set(["read", "read_file", "view", "get_file", "edit", "write"]);
const SHELL_ORIENTED_TOOLS = new Set(["bash", "powershell", "exec", "shell"]);
const O_NOFOLLOW_FLAG = typeof fsConstants.O_NOFOLLOW === "number" ? fsConstants.O_NOFOLLOW : 0;
const DIR_MODE = 0o700;
const FILE_MODE = 0o600;
export const DEFAULT_MAX_READ_REF_BYTES = 32_768;

function isNodeError(err: unknown, code: string): boolean {
  return (
    err !== null &&
    typeof err === "object" &&
    "code" in err &&
    (err as NodeJS.ErrnoException).code === code
  );
}

function tryChmod(targetPath: string, mode: number): void {
  try {
    chmodSync(targetPath, mode);
  } catch {
    // Ignore on filesystems/platforms that do not support POSIX chmod.
  }
}

function assertNotSymlinkDir(dirPath: string): void {
  const st = lstatSync(dirPath);
  if (st.isSymbolicLink() || !st.isDirectory()) {
    throw new Error(`Unsafe storage directory "${dirPath}": expected non-symlink directory.`);
  }
}

function isPathInsideRoot(rootReal: string, candidateReal: string): boolean {
  if (candidateReal === rootReal) {
    return true;
  }
  const prefix = rootReal.endsWith(path.sep) ? rootReal : `${rootReal}${path.sep}`;
  return candidateReal.startsWith(prefix);
}

function assertNotSymlinkParentIfPiDir(baseDir: string): void {
  const parent = path.dirname(baseDir);
  if (path.basename(parent) !== ".pi") {
    return;
  }
  try {
    assertNotSymlinkDir(parent);
  } catch (err) {
    if (!isNodeError(err, "ENOENT")) {
      throw err;
    }
  }
}

/**
 * Ensures `baseDir` and each relative child segment exist as non-symlink directories
 * with 0o700 permissions and resolve strictly inside `realpath(baseDir)`.
 */
export function ensureSafeDirectoryChain(baseDir: string, relativeSegments: readonly string[]): string {
  assertNotSymlinkParentIfPiDir(baseDir);
  try {
    assertNotSymlinkDir(baseDir);
    // Repair modes on pre-existing directories too (e.g. stores created
    // before hardening / under a permissive umask), not only new ones.
    tryChmod(baseDir, DIR_MODE);
  } catch (err) {
    if (!isNodeError(err, "ENOENT")) {
      throw err;
    }
    mkdirSync(baseDir, { recursive: true, mode: DIR_MODE });
    assertNotSymlinkDir(baseDir);
    tryChmod(baseDir, DIR_MODE);
  }

  const rootReal = realpathSync(baseDir);
  let current = baseDir;

  for (const segment of relativeSegments) {
    current = path.join(current, segment);
    try {
      assertNotSymlinkDir(current);
      tryChmod(current, DIR_MODE);
    } catch (err) {
      if (!isNodeError(err, "ENOENT")) {
        throw err;
      }
      mkdirSync(current, { mode: DIR_MODE });
      assertNotSymlinkDir(current);
      tryChmod(current, DIR_MODE);
    }
  }

  const currentReal = realpathSync(current);
  if (!isPathInsideRoot(rootReal, currentReal)) {
    throw new Error(`Unsafe storage path "${current}" resolves outside "${baseDir}".`);
  }
  return current;
}

/**
 * Verifies an existing directory chain without creating missing directories.
 * Returns false if any segment does not exist; throws if any segment is a symlink or escapes `baseDir`.
 */
function verifyExistingDirectoryChain(baseDir: string, relativeSegments: readonly string[]): boolean {
  assertNotSymlinkParentIfPiDir(baseDir);
  try {
    assertNotSymlinkDir(baseDir);
  } catch (err) {
    if (isNodeError(err, "ENOENT")) {
      return false;
    }
    throw err;
  }

  const rootReal = realpathSync(baseDir);
  let current = baseDir;

  for (const segment of relativeSegments) {
    current = path.join(current, segment);
    try {
      assertNotSymlinkDir(current);
    } catch (err) {
      if (isNodeError(err, "ENOENT")) {
        return false;
      }
      throw err;
    }
  }

  const currentReal = realpathSync(current);
  if (!isPathInsideRoot(rootReal, currentReal)) {
    throw new Error(`Unsafe storage path "${current}" resolves outside "${baseDir}".`);
  }
  return true;
}

/**
 * Appends a single UTF-8 line to `filePath` without following symlinks on the target file
 * or its parent directory, enforcing 0o700 directory and 0o600 file modes.
 */
export function appendLineSafeNoFollow(
  filePath: string,
  line: string,
  safeRoot?: string,
): void {
  const dirPath = path.dirname(filePath);
  if (safeRoot) {
    const rel = path.relative(safeRoot, dirPath);
    if (rel.startsWith("..") || path.isAbsolute(rel)) {
      throw new Error(`Unsafe metrics path "${filePath}" escapes storage root "${safeRoot}".`);
    }
    const segments = rel.length > 0 ? rel.split(path.sep).filter(Boolean) : [];
    ensureSafeDirectoryChain(safeRoot, segments);
  } else {
    ensureSafeDirectoryChain(dirPath, []);
  }

  try {
    const existing = lstatSync(filePath);
    if (existing.isSymbolicLink() || !existing.isFile()) {
      throw new Error(`Refusing to append to symlink or non-regular file "${filePath}".`);
    }
  } catch (err) {
    if (!isNodeError(err, "ENOENT")) {
      throw err;
    }
  }

  const flags =
    fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_APPEND | O_NOFOLLOW_FLAG;
  const fd = openSync(filePath, flags, FILE_MODE);
  try {
    const fdStat = fstatSync(fd);
    if (!fdStat.isFile()) {
      throw new Error(`Refusing to append to non-regular file "${filePath}".`);
    }
    // The open mode above only applies on creation; repair pre-existing files.
    tryChmod(filePath, FILE_MODE);
    writeFileSync(fd, line, "utf8");
  } finally {
    closeSync(fd);
  }
}

function truncateUtf8ToMaxBytes(text: string, maxBytes: number): string {
  if (maxBytes <= 0) {
    return "";
  }
  if (Buffer.byteLength(text, "utf8") <= maxBytes) {
    return text;
  }
  let end = text.length;
  let low = 0;
  let high = text.length;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (Buffer.byteLength(text.slice(0, mid), "utf8") <= maxBytes) {
      low = mid;
    } else {
      high = mid - 1;
    }
  }
  end = low;
  // Avoid splitting a UTF-16 surrogate pair at the boundary.
  if (end > 0) {
    const lastCode = text.charCodeAt(end - 1);
    if (lastCode >= 0xd800 && lastCode <= 0xdbff) {
      end -= 1;
    }
  }
  return text.slice(0, end);
}

export function sanitizeSessionId(sessionId: string): string {
  const cleaned = sessionId.trim().replace(/[^a-zA-Z0-9._-]/g, "_");
  if (!cleaned || cleaned === "." || cleaned === "..") {
    return "default";
  }
  return cleaned.slice(0, 128);
}

export function formatRefId(seq: number): string {
  return `obs_${String(seq).padStart(3, "0")}`;
}

export function formatByteSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes}B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)}KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)}MB`;
}

export function countLines(text: string): number {
  if (text.length === 0) {
    return 0;
  }
  let lines = 1;
  for (let i = 0; i < text.length; i++) {
    if (text.charCodeAt(i) === 10) {
      lines += 1;
    }
  }
  return lines;
}

export function normalizeArtifactPath(rawPath: string): string {
  const withSlashes = rawPath.trim().replace(/\\/g, "/");
  if (!withSlashes) {
    return UNKNOWN_SENTINEL;
  }
  const normalized = path.posix.normalize(withSlashes);
  if (normalized.startsWith("./")) {
    return normalized.slice(2);
  }
  return normalized;
}

function stableJson(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => stableJson(item)).join(",")}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>).sort(([a], [b]) =>
    a < b ? -1 : a > b ? 1 : 0,
  );
  const parts = entries.map(([key, val]) => `${JSON.stringify(key)}:${stableJson(val)}`);
  return `{${parts.join(",")}}`;
}

function shortHash(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex").slice(0, 12);
}

function pickStringField(input: Record<string, unknown>, keys: readonly string[]): string | undefined {
  for (const key of keys) {
    const value = input[key];
    if (typeof value === "string" && value.trim().length > 0) {
      return value.trim();
    }
  }
  return undefined;
}

function truncateLabel(label: string, maxLen = 60): string {
  const singleLine = label.replace(/\s+/g, " ").trim();
  if (singleLine.length <= maxLen) {
    return singleLine;
  }
  return `${singleLine.slice(0, maxLen - 3)}...`;
}

export interface ArtifactInfo {
  artifactKey: string;
  summaryTarget: string;
}

export function extractArtifactInfo(toolName: string, input: Record<string, unknown>): ArtifactInfo {
  const normalizedTool = toolName.trim().toLowerCase();

  if (FILE_ORIENTED_TOOLS.has(normalizedTool)) {
    const rawPath = pickStringField(input, ["path", "file_path", "filePath", "file"]);
    if (rawPath) {
      const normalized = normalizeArtifactPath(rawPath);
      return {
        artifactKey: `file:${normalized}`,
        summaryTarget: truncateLabel(normalized, 80),
      };
    }
  }

  if (SHELL_ORIENTED_TOOLS.has(normalizedTool)) {
    const command = pickStringField(input, ["command", "cmd"]);
    const canonical = command ?? stableJson(input);
    return {
      artifactKey: `cmd:${shortHash(`${normalizedTool}:${canonical}`)}`,
      summaryTarget: truncateLabel(command ?? (toolName || UNKNOWN_SENTINEL), 60),
    };
  }

  const pattern = pickStringField(input, ["pattern", "query", "glob"]);
  const targetPath = pickStringField(input, ["path", "file_path", "filePath", "dir", "directory"]);
  let summaryTarget: string;
  if (pattern && targetPath) {
    summaryTarget = truncateLabel(`"${pattern}" ${normalizeArtifactPath(targetPath)}`, 60);
  } else if (pattern) {
    summaryTarget = truncateLabel(`"${pattern}"`, 60);
  } else if (targetPath) {
    summaryTarget = truncateLabel(normalizeArtifactPath(targetPath), 60);
  } else {
    summaryTarget = truncateLabel(toolName || UNKNOWN_SENTINEL, 60);
  }

  return {
    artifactKey: `cmd:${shortHash(`${normalizedTool}:${stableJson(input)}`)}`,
    summaryTarget,
  };
}

export function formatPagedOutHandle(
  refId: string,
  toolName: string,
  summaryTarget: string,
  lines: number,
  bytes: number,
): string {
  const lineUnit = lines === 1 ? "line" : "lines";
  const target = summaryTarget.trim() || UNKNOWN_SENTINEL;
  return `[Paged out #${refId} | ${toolName} ${target} | ${lines} ${lineUnit}, ${formatByteSize(bytes)} | Call read_ref("${refId}") if needed]`;
}

export interface StoredRefWriteResult {
  filePath: string;
  lines: number;
  bytes: number;
}

export interface StoredRefReadResult {
  found: boolean;
  text: string;
  totalLines: number;
  startLine: number;
  endLine: number;
  truncated?: boolean;
  nextStartLine?: number;
  /** Byte offset into `nextStartLine` for the next page (long-line resume). */
  nextByteOffset?: number;
  error?: string;
}

export interface WriteRefOptions {
  allowOverwrite?: boolean;
}

export interface ReadRefOptions {
  maxBytes?: number;
  /** Byte offset into the `startLine` line (long-line resume). */
  startByteOffset?: number;
}

export class VirtualContextStore {
  readonly storageRoot: string;
  readonly sessionId: string;
  readonly sanitizedSessionId: string;
  readonly sessionDir: string;
  readonly refsDir: string;
  readonly metricsPath: string;

  constructor(storageRoot: string, sessionId: string) {
    this.storageRoot = storageRoot;
    this.sessionId = sessionId;
    this.sanitizedSessionId = sanitizeSessionId(sessionId);
    this.sessionDir = path.join(storageRoot, this.sanitizedSessionId);
    this.refsDir = path.join(this.sessionDir, "refs");
    this.metricsPath = path.join(this.sessionDir, "metrics.jsonl");
  }

  getRefPath(refId: string): string {
    if (!VALID_REF_ID.test(refId)) {
      throw new Error(`Invalid refId "${refId}". Expected format "obs_001".`);
    }
    return path.join(this.refsDir, `${refId}.txt`);
  }

  getMaxRefSeq(): number {
    if (!verifyExistingDirectoryChain(this.storageRoot, [this.sanitizedSessionId, "refs"])) {
      return 0;
    }
    let maxSeq = 0;
    for (const name of readdirSync(this.refsDir)) {
      const match = REF_FILENAME_PATTERN.exec(name);
      if (!match) continue;
      const seq = Number.parseInt(match[1]!, 10);
      if (Number.isSafeInteger(seq) && seq > maxSeq) {
        maxSeq = seq;
      }
    }
    return maxSeq;
  }

  writeRef(refId: string, content: string, options: WriteRefOptions = {}): StoredRefWriteResult {
    const targetPath = this.getRefPath(refId);
    const alreadyExists = () => new Error(`Reference "${refId}" already exists on disk at "${targetPath}".`);
    ensureSafeDirectoryChain(this.storageRoot, [this.sanitizedSessionId, "refs"]);

    try {
      const existing = lstatSync(targetPath);
      if (existing.isSymbolicLink() || !existing.isFile()) {
        throw new Error(`Refusing to overwrite symlink or non-regular file "${targetPath}".`);
      }
      if (!options.allowOverwrite) {
        throw alreadyExists();
      }
    } catch (err) {
      if (!isNodeError(err, "ENOENT")) {
        throw err;
      }
    }

    const tempPath = `${targetPath}.tmp.${process.pid}.${randomBytes(8).toString("hex")}`;
    const flags = fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL | O_NOFOLLOW_FLAG;
    let fd: number | undefined;
    try {
      fd = openSync(tempPath, flags, FILE_MODE);
      writeFileSync(fd, content, "utf8");
      closeSync(fd);
      fd = undefined;
      tryChmod(tempPath, FILE_MODE);
      if (!options.allowOverwrite) {
        // Atomic no-overwrite claim: linkSync fails with EEXIST if another
        // writer already published this refId, whereas renameSync would
        // silently replace it. Re-verify the chain just before claiming.
        ensureSafeDirectoryChain(this.storageRoot, [this.sanitizedSessionId, "refs"]);
        try {
          linkSync(tempPath, targetPath);
        } catch (err) {
          if (isNodeError(err, "EEXIST")) throw alreadyExists();
          // Some filesystems (exFAT, many network and container mounts) have no hard links.
          // An exclusive create claims the name just as safely.
          try {
            copyFileSync(tempPath, targetPath, fsConstants.COPYFILE_EXCL);
          } catch (copyErr) {
            throw isNodeError(copyErr, "EEXIST") ? alreadyExists() : copyErr;
          }
          tryChmod(targetPath, FILE_MODE);
        }
        unlinkSync(tempPath);
      } else {
        // Re-verify the target is not a symlink immediately before replacing
        // it, narrowing the check/use window on the overwrite path.
        try {
          const targetStat = lstatSync(targetPath);
          if (targetStat.isSymbolicLink() || !targetStat.isFile()) {
            throw new Error(`Refusing to overwrite symlink or non-regular file "${targetPath}".`);
          }
        } catch (err) {
          if (!isNodeError(err, "ENOENT")) {
            throw err;
          }
        }
        renameSync(tempPath, targetPath);
      }
    } catch (err) {
      if (fd !== undefined) {
        try {
          closeSync(fd);
        } catch {
          // ignore close error on failure path
        }
      }
      try {
        unlinkSync(tempPath);
      } catch {
        // ignore cleanup error if temp file was never created or already moved
      }
      throw err;
    }

    return {
      filePath: targetPath,
      lines: countLines(content),
      bytes: Buffer.byteLength(content, "utf8"),
    };
  }

  /** Stores a binary next to its ref, such as a screenshot from an archived turn. */
  writeAttachment(name: string, data: Buffer): void {
    if (!VALID_ATTACHMENT.test(name)) throw new Error(`Invalid attachment name "${name}".`);
    ensureSafeDirectoryChain(this.storageRoot, [this.sanitizedSessionId, "refs"]);
    const flags = fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL | O_NOFOLLOW_FLAG;
    const fd = openSync(path.join(this.refsDir, name), flags, FILE_MODE);
    try {
      writeFileSync(fd, data);
    } finally {
      closeSync(fd);
    }
  }

  readRef(
    refId: string,
    startLine?: number,
    endLine?: number,
    options: ReadRefOptions = {},
  ): StoredRefReadResult {
    if (!VALID_REF_ID.test(refId)) {
      return {
        found: false,
        text: "",
        totalLines: 0,
        startLine: 1,
        endLine: 0,
        error: `Invalid refId "${refId}". Use "obs_XXX" or "manifest".`,
      };
    }

    let dirsExist: boolean;
    try {
      dirsExist = verifyExistingDirectoryChain(this.storageRoot, [this.sanitizedSessionId, "refs"]);
    } catch (err) {
      return {
        found: false,
        text: "",
        totalLines: 0,
        startLine: 1,
        endLine: 0,
        error: err instanceof Error ? err.message : `Unsafe refs directory for "${refId}".`,
      };
    }

    if (!dirsExist) {
      return {
        found: false,
        text: "",
        totalLines: 0,
        startLine: 1,
        endLine: 0,
        error: `Reference "${refId}" not found on disk.`,
      };
    }

    const filePath = path.join(this.refsDir, `${refId}.txt`);
    let fd: number | undefined;
    let raw: string;
    try {
      const targetStat = lstatSync(filePath);
      if (targetStat.isSymbolicLink() || !targetStat.isFile()) {
        return {
          found: false,
          text: "",
          totalLines: 0,
          startLine: 1,
          endLine: 0,
          error: `Refusing to read symlink or non-regular reference "${refId}".`,
        };
      }
      fd = openSync(filePath, fsConstants.O_RDONLY | O_NOFOLLOW_FLAG);
      const fdStat = fstatSync(fd);
      if (!fdStat.isFile()) {
        return {
          found: false,
          text: "",
          totalLines: 0,
          startLine: 1,
          endLine: 0,
          error: `Refusing to read non-regular reference "${refId}".`,
        };
      }
      raw = readFileSync(fd, "utf8");
    } catch (err) {
      if (isNodeError(err, "ENOENT")) {
        return {
          found: false,
          text: "",
          totalLines: 0,
          startLine: 1,
          endLine: 0,
          error: `Reference "${refId}" not found on disk.`,
        };
      }
      if (isNodeError(err, "ELOOP")) {
        return {
          found: false,
          text: "",
          totalLines: 0,
          startLine: 1,
          endLine: 0,
          error: `Refusing to read symlinked reference "${refId}".`,
        };
      }
      throw err;
    } finally {
      if (fd !== undefined) {
        try {
          closeSync(fd);
        } catch {
          // ignore close error
        }
      }
    }

    return sliceTextLines(raw, startLine, endLine, options.maxBytes, options.startByteOffset);
  }

  formatManifest(
    entries: readonly ManifestEntry[],
    startLine?: number,
    endLine?: number,
    options: ReadRefOptions = {},
  ): StoredRefReadResult {
    if (entries.length === 0) {
      return {
        found: true,
        text: "L2 Manifest is empty (0 archived tool observations).",
        totalLines: 1,
        startLine: 1,
        endLine: 1,
      };
    }

    const raw = entries
      .map((entry) => {
        const lineUnit = entry.lines === 1 ? "line" : "lines";
        return `#${entry.refId} | ${entry.toolName} | ${entry.summaryTarget} | ${entry.lines} ${lineUnit}, ${formatByteSize(entry.bytes)} | status=${entry.status} | artifact=${entry.artifactKey}`;
      })
      .join("\n");

    return sliceTextLines(raw, startLine, endLine, options.maxBytes, options.startByteOffset);
  }

  /**
   * Removes expired session directories under `storageRoot` older than `maxAgeMs`.
   * Never follows symlinks and never touches `activeSessionId`.
   */
  static pruneExpiredSessions(
    storageRoot: string,
    maxAgeMs: number,
    activeSessionId?: string,
    nowMs = Date.now(),
  ): number {
    if (!Number.isFinite(maxAgeMs) || maxAgeMs <= 0) {
      return 0;
    }
    try {
      assertNotSymlinkDir(storageRoot);
      // Same guard as ensureSafeDirectoryChain: a symlinked `.pi` parent
      // would let pruning rmSync directories outside the workspace.
      assertNotSymlinkParentIfPiDir(storageRoot);
    } catch {
      return 0;
    }

    const rootReal = realpathSync(storageRoot);
    const activeDirName = activeSessionId ? sanitizeSessionId(activeSessionId) : undefined;
    let removed = 0;

    for (const entryName of readdirSync(storageRoot)) {
      if (activeDirName && entryName === activeDirName) {
        continue;
      }
      const entryPath = path.join(storageRoot, entryName);
      try {
        const st = lstatSync(entryPath);
        if (st.isSymbolicLink() || !st.isDirectory()) {
          continue;
        }
        const entryReal = realpathSync(entryPath);
        if (!isPathInsideRoot(rootReal, entryReal) || entryReal === rootReal) {
          continue;
        }
        // Check newest mtime among session dir, refs dir, and metrics file.
        let newestMtime = st.mtimeMs;
        for (const sub of ["refs", "metrics.jsonl"]) {
          try {
            const subStat = lstatSync(path.join(entryPath, sub));
            if (!subStat.isSymbolicLink() && subStat.mtimeMs > newestMtime) {
              newestMtime = subStat.mtimeMs;
            }
          } catch {
            // missing child is fine
          }
        }
        if (nowMs - newestMtime > maxAgeMs) {
          const isVctxSessionDir = readdirSync(entryPath).every(
            (name) => name === "refs" || name === "metrics.jsonl",
          );
          if (!isVctxSessionDir) {
            continue;
          }
          // Preserve any session dir that still holds archived refs: its Pi
          // session/checkpoint may still resume and restore folded handles
          // from those files. Only reclaim ref-less session dirs here.
          let hasRefs = false;
          try {
            const refsStat = lstatSync(path.join(entryPath, "refs"));
            if (!refsStat.isSymbolicLink() && refsStat.isDirectory()) {
              hasRefs = readdirSync(path.join(entryPath, "refs")).some((name) =>
                REF_FILENAME_PATTERN.test(name),
              );
            }
          } catch {
            // Missing/unreadable refs dir: treat as ref-less.
          }
          if (hasRefs) {
            continue;
          }
          rmSync(entryPath, { recursive: true, force: true });
          removed += 1;
        }
      } catch {
        // skip unreadable or concurrently modified entries
      }
    }

    return removed;
  }
}

/** Largest UTF-16 char index whose prefix is at most `byteOffset` UTF-8 bytes. */
function charIndexAtByteOffset(text: string, byteOffset: number): number {
  if (byteOffset <= 0) return 0;
  if (Buffer.byteLength(text, "utf8") <= byteOffset) return text.length;
  let low = 0;
  let high = text.length;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (Buffer.byteLength(text.slice(0, mid), "utf8") <= byteOffset) {
      low = mid;
    } else {
      high = mid - 1;
    }
  }
  // Never land inside a surrogate pair.
  if (low > 0) {
    const lastCode = text.charCodeAt(low - 1);
    if (lastCode >= 0xd800 && lastCode <= 0xdbff) {
      low -= 1;
    }
  }
  return low;
}

export function sliceTextLines(
  rawText: string,
  startLine?: number,
  endLine?: number,
  maxBytes?: number,
  startByteOffset?: number,
): StoredRefReadResult {
  if (rawText.length === 0) {
    return {
      found: true,
      text: "",
      totalLines: 0,
      startLine: 1,
      endLine: 0,
      truncated: false,
    };
  }

  const allLines = rawText.split("\n");
  const totalLines = allLines.length;
  const clampedStart = startLine !== undefined ? Math.max(1, Math.min(Math.floor(startLine), totalLines)) : 1;
  const clampedEnd =
    endLine !== undefined
      ? Math.max(clampedStart, Math.min(Math.floor(endLine), totalLines))
      : totalLines;

  const cap =
    maxBytes !== undefined && Number.isFinite(maxBytes) && maxBytes > 0
      ? Math.floor(maxBytes)
      : undefined;

  if (cap === undefined) {
    const sliced = allLines.slice(clampedStart - 1, clampedEnd).join("\n");
    return {
      found: true,
      text: sliced,
      totalLines,
      startLine: clampedStart,
      endLine: clampedEnd,
      truncated: false,
    };
  }

  const initialOffset =
    startByteOffset !== undefined && Number.isFinite(startByteOffset) && startByteOffset > 0
      ? Math.floor(startByteOffset)
      : 0;

  const outLines: string[] = [];
  let usedBytes = 0;
  let actualEnd = clampedStart - 1;
  let truncated = false;
  let nextByteOffset: number | undefined;

  for (let lineNo = clampedStart; lineNo <= clampedEnd; lineNo++) {
    let line = allLines[lineNo - 1]!;
    let lineByteOffset = 0;
    if (lineNo === clampedStart && initialOffset > 0) {
      const charIdx = charIndexAtByteOffset(line, initialOffset);
      lineByteOffset = Buffer.byteLength(line.slice(0, charIdx), "utf8");
      line = line.slice(charIdx);
    }
    const sepBytes = outLines.length > 0 ? 1 : 0;
    const lineBytes = Buffer.byteLength(line, "utf8");

    if (outLines.length === 0 && lineBytes > cap) {
      const piece = truncateUtf8ToMaxBytes(line, cap);
      outLines.push(piece);
      actualEnd = lineNo;
      truncated = true;
      // Resume inside the same line; advancing past it would lose bytes.
      nextByteOffset = lineByteOffset + Buffer.byteLength(piece, "utf8");
      break;
    }

    if (usedBytes + sepBytes + lineBytes > cap) {
      truncated = true;
      break;
    }

    outLines.push(line);
    usedBytes += sepBytes + lineBytes;
    actualEnd = lineNo;
  }

  const nextStartLine =
    nextByteOffset !== undefined
      ? clampedStart
      : truncated && actualEnd < totalLines
        ? actualEnd + 1
        : undefined;
  return {
    found: true,
    text: outLines.join("\n"),
    totalLines,
    startLine: clampedStart,
    endLine: Math.max(clampedStart, actualEnd),
    truncated,
    nextStartLine,
    nextByteOffset,
  };
}
