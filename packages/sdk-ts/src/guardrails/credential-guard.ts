import { wasm } from "../core/bindings.js";
import type { Label } from "../types.js";

export interface CredentialGuardResult {
  label: Label;
  rule?: string;
}

export function credentialGuard(
  label: Label,
  requirementText: string,
  resumeText: string,
): CredentialGuardResult {
  return JSON.parse(
    wasm.credential_guard_json(JSON.stringify(label), requirementText, resumeText),
  ) as CredentialGuardResult;
}
