import path from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { lookup } from "@oh-my-pi/pi-coding-agent/config/registry";
import { registerVctx } from "../runtime/index.ts";
import { describeOmpCall } from "./omp-capsule.ts";
import * as presentation from "./omp-ui.ts";

// OMP supplies the shared Pi hooks plus these host-specific capabilities.
type OmpAPI = ExtensionAPI & {
  pi: { settings: unknown; getAgentDir(): string };
  on(event: "session_switch" | "session_branch", handler: (event: unknown, ctx: ExtensionContext) => void): void;
  on(event: "auto_compaction_start", handler: (event: { reason: string }) => void): void;
  on(event: "auto_compaction_end", handler: () => void): void;
};

type OmpContext = ExtensionContext & {
  getContextBreakdown(): Promise<{ thresholdTokens: number } | undefined>;
};

export default function ompVctxExtension(pi: OmpAPI): void {
  // Keep native threshold/overflow recovery. Don't let background summaries or
  // per-turn pruning rewrite the prefix before vctx can page out tool results.
  const scope = pi.pi.settings;
  for (const [key, value] of Object.entries({
    "compaction.asyncEnabled": false,
    "compaction.idleEnabled": false,
    "compaction.supersedeReads": false,
    "compaction.dropUseless": false,
    "providers.cacheWarmingStrategy": "keepalive",
  })) {
    const setting = lookup(key);
    if (setting && !setting.isConfigured(scope)) setting.override(scope, value);
  }

  const runtime = {
    storageRoot: path.join(pi.pi.getAgentDir(), "vctx"),
    thresholdTokens: undefined as number | undefined,
    thresholdCompaction: false,
    presentation,
    describeCall: describeOmpCall,
  };
  // A breakdown counts the whole session, so only request it on startup/model changes.
  let modelKey: string | undefined;
  const refreshBudget = async (_event: unknown, ctx: ExtensionContext) => {
    const key = `${ctx.model?.provider}/${ctx.model?.id}/${ctx.model?.contextWindow}`;
    if (modelKey === key) return;
    let breakdown: Awaited<ReturnType<OmpContext["getContextBreakdown"]>>;
    try {
      breakdown = await (ctx as OmpContext).getContextBreakdown();
    } catch {
      // A missing or failing breakdown leaves the model's own window in charge. The next event tries again.
    }
    runtime.thresholdTokens = breakdown?.thresholdTokens;
    modelKey = breakdown ? key : undefined;
  };
  pi.on("session_start", refreshBudget);
  pi.on("before_agent_start", refreshBudget);
  // OMP reports the reason on the surrounding lifecycle, not session_before_compact.
  pi.on("auto_compaction_start", ({ reason }) => {
    runtime.thresholdCompaction = reason === "threshold";
  });
  pi.on("auto_compaction_end", () => {
    runtime.thresholdCompaction = false;
  });
  const restore = registerVctx(pi, runtime);
  pi.on("session_switch", (_event, ctx) => restore(ctx));
  pi.on("session_branch", (_event, ctx) => restore(ctx));
}
