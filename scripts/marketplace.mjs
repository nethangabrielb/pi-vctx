import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";

const json = path => JSON.parse(readFileSync(path, "utf8"));
const { version, repository } = json("package.json");
const repo = new URL(repository.url).pathname.slice(1).replace(/\.git$/, "");
for (const host of ["pi-vctx", "omp-vctx"]) {
  if (json(`packages/${host}/package.json`).version !== version) {
    throw new Error(`${host} must match the workspace release ${version}`);
  }
}

// The stable catalog intentionally trails the workspace until both releases exist.
const file = ".omp-plugin/marketplace.json";
const catalog = json(file);
const plugin = catalog.plugins.find(entry => entry.name === "omp-vctx");
const promote = process.argv.includes("--promote");
const target = promote ? version : plugin.version;
if (!/^\d+\.\d+\.\d+$/.test(target)) throw new Error("Expected a stable marketplace version");
const ref = `v${target}`;
if (!promote && (plugin.source.source !== "github" || plugin.source.repo !== repo || plugin.source.ref !== ref)) {
  throw new Error("The OMP source must pin the catalog version in the VCTX repository");
}

if (promote || process.argv.includes("--published")) {
  const release = JSON.parse(execFileSync("gh", ["release", "view", ref, "--repo", repo, "--json", "isDraft,isPrerelease"]));
  if (release.isDraft || release.isPrerelease) throw new Error(`${ref} is not a stable GitHub release`);
  const published = execFileSync("npm", ["view", `pi-vctx@${target}`, "version"], { encoding: "utf8" }).trim();
  if (published !== target) throw new Error(`pi-vctx@${target} is not published`);
}

if (promote) {
  plugin.version = target;
  plugin.source = { source: "github", repo, ref };
  writeFileSync(file, JSON.stringify(catalog, null, 2) + "\n");
}
