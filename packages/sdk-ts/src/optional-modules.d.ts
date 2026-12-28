declare module "pdfjs-dist/legacy/build/pdf.worker.min.mjs" {
  export const WorkerMessageHandler: unknown;
}
declare module "#core-loader" {
  export function loadVerifiedCoreWasm(): Promise<Uint8Array>;
}
