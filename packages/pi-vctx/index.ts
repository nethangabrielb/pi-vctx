import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { registerVctx } from "../runtime/index.ts";

export { formatAutoFlushNotification, formatFlushReason, registerVctx } from "../runtime/index.ts";

export default function piVctxExtension(pi: ExtensionAPI): void {
  registerVctx(pi);
}
