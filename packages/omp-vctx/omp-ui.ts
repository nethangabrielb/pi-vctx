import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import type { EngineStats, MeterStats, ResolvedGateMode } from "../core/types.ts";
import type { StatusDetails } from "../runtime/index.ts";

const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const tokens = (count: number) => compact.format(count).toLowerCase();
const percent = new Intl.NumberFormat("en", { style: "percent", minimumFractionDigits: 1 });

export function statusLine(
  stats: EngineStats,
  meter: MeterStats,
  mode: ResolvedGateMode,
  columns = process.stdout.columns ?? 120,
): string {
  // Leave space for the host's context, model and cost segments.
  const budget = Math.floor(columns / 2);
  const warm = mode === "api" && meter.warmTurns > 0;
  if (!stats.foldedCount && !warm) {
    return budget >= 25 ? "◇ Virtual Context · Ready" : "◇ VCTX · Ready";
  }

  let line = "◇ VCTX";
  if (stats.tokensSavedTotal > 0) line += ` ~${tokens(stats.tokensSavedTotal)} saved`;
  const add = (detail: string) => {
    if (line === "◇ VCTX" || line.length + 3 + detail.length <= budget) line += " · " + detail;
  };
  if (stats.foldedCount) add(`${stats.foldedCount} folded`);
  if (stats.pinnedCount) add(`${stats.pinnedCount} pinned`);
  if (warm) add(`${Math.round(meter.warmCumulativeHitRate * 100)}% reuse`);
  return line;
}

export function foldNotice(count: number, saved: number): string {
  return `◇ VCTX · ~${tokens(saved)} tokens saved · ${count} folded`;
}

export function statusDetails(ctx: ExtensionContext, details: StatusDetails): string {
  const { stats, meter, mode, window, minBatch } = details;
  const theme = process.stdout.isTTY ? ctx.ui.theme : undefined;
  const paint = (color: "accent" | "muted" | "success", text: string) => theme?.fg(color, text) ?? text;
  const narrow = (process.stdout.columns ?? 120) < 66;
  const lines = [
    paint("accent", "◇ Virtual Context") + paint("muted", mode === "api" ? "  ·  API" : "  ·  Local"),
  ];
  const row = (label: string, value: string, extra?: string) => {
    const separator = narrow ? "\n          " : "  ·  ";
    lines.push(paint("muted", label.padEnd(10)) + value + (extra ? separator + extra : ""));
  };

  if (stats.flushCount) {
    row("Saved", paint("success", `~${stats.tokensSavedTotal.toLocaleString()} tokens`),
      `${stats.flushCount} ${stats.flushCount === 1 ? "batch" : "batches"}`);
    row("Outputs", `${stats.foldedCount} folded · ${stats.pinnedCount} pinned`,
      `${stats.faultCount} page ${stats.faultCount === 1 ? "fault" : "faults"}`);
  } else {
    row("Ready", "No outputs folded yet");
  }
  row("Window", `${window.toLocaleString()} tokens`, `${tokens(minBatch)} minimum batch`);
  if (mode === "api") {
    if (meter?.warmTurns) {
      row("Reuse", `${percent.format(meter.warmCumulativeHitRate)} warm`, `${percent.format(meter.cumulativeHitRate)} overall`);
    }
    row("Pricing", `${details.readRatio.toFixed(3)}× read`, `${details.writeRatio.toFixed(2)}× write (${details.priceSource})`);
  }
  if (!narrow) lines.push(paint("muted", "/vctx manifest   /vctx pins   /vctx flush"));
  return lines.join("\n");
}
