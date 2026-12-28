import { auditPreview } from "@cognical/localats/rules";
import type { AuditInput, PreviewReport } from "./inference-adapter.js";

export function previewAudit(input: AuditInput): PreviewReport {
  return auditPreview(input);
}
