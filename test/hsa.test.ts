import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  applyHsaEmptyWrapper,
  formatEmptyResultEnvelope,
  isSearchOrLookupTool,
  isSilentEmptyText,
} from "../packages/core/hsa.ts";

describe("HSA empty-result tool-boundary hygiene", () => {
  it("classifies search/lookup tools and excludes mutating/shell/internal tools", () => {
    for (const tool of ["read", "grep", "find", "ls", "rg", "glob", "search_files", "mcp__docs__search_code"]) {
      assert.equal(isSearchOrLookupTool(tool), true, `expected ${tool} to be classified as search/lookup`);
    }

    for (const tool of ["bash", "powershell", "write", "edit", "read_ref", "delete_file", "mcp__fs__write_file"]) {
      assert.equal(isSearchOrLookupTool(tool), false, `expected ${tool} NOT to be classified as search/lookup`);
    }
  });

  it("detects silent empty payloads accurately", () => {
    for (const empty of ["", "   ", "\n\t\r\n", "[]", "[  \n ]", "{}", "{ \t }"]) {
      assert.equal(isSilentEmptyText(empty), true, `expected ${JSON.stringify(empty)} to be silent empty`);
    }

    for (const nonEmpty of ["src/index.ts", "[1]", '{"ok":true}', "0", "false"]) {
      assert.equal(isSilentEmptyText(nonEmpty), false, `expected ${JSON.stringify(nonEmpty)} NOT to be silent empty`);
    }
  });

  it("wraps silent empty outputs for grep/find/read with EMPTY_RESULT envelope", () => {
    for (const tool of ["grep", "find", "read", "ls"]) {
      const res = applyHsaEmptyWrapper(tool, [{ type: "text", text: "   " }], false);
      assert.equal(res.wrapped, true);
      assert.deepEqual(res.content, [
        { type: "text", text: formatEmptyResultEnvelope(tool) },
      ]);
      assert.match(res.text, /^EMPTY_RESULT: Tool "/);
    }

    const emptyJsonArr = applyHsaEmptyWrapper("grep", [{ type: "text", text: "[]" }], false);
    assert.equal(emptyJsonArr.wrapped, true);

    const emptyJsonObj = applyHsaEmptyWrapper("find", [{ type: "text", text: "{ }" }], false);
    assert.equal(emptyJsonObj.wrapped, true);
  });

  it("never wraps when isError is true", () => {
    const res = applyHsaEmptyWrapper("grep", [{ type: "text", text: "" }], true);
    assert.equal(res.wrapped, false);
    assert.equal(res.content, undefined);
  });

  it("preserves non-search tools and non-empty or image outputs untouched", () => {
    const bashEmpty = applyHsaEmptyWrapper("bash", [{ type: "text", text: "" }], false);
    assert.equal(bashEmpty.wrapped, false);

    const writeEmpty = applyHsaEmptyWrapper("write", [{ type: "text", text: "" }], false);
    assert.equal(writeEmpty.wrapped, false);

    const nonEmptyRead = applyHsaEmptyWrapper("read", [{ type: "text", text: "export const x = 1;" }], false);
    assert.equal(nonEmptyRead.wrapped, false);

    const imageRead = applyHsaEmptyWrapper(
      "read",
      [{ type: "image", data: "base64==", mimeType: "image/png" }],
      false,
    );
    assert.equal(imageRead.wrapped, false);
  });
});
