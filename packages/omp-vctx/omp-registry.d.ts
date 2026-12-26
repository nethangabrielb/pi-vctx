// This module is supplied by the OMP executable, not needed by standalone Pi.
declare module "@oh-my-pi/pi-coding-agent/config/registry" {
  export function lookup(id: string): {
    isConfigured(scope: unknown): boolean;
    override(scope: unknown, value: boolean | string): void;
  } | undefined;
}
