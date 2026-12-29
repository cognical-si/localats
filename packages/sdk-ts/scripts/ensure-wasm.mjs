import { existsSync, readdirSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const sdkTsDir = resolve(here, "..");
const packagesDir = resolve(sdkTsDir, "..");

function newestMtimeMs(target) {
  if (!existsSync(target)) return 0;
  const st = statSync(target);
  if (st.isFile()) return st.mtimeMs;
  let newest = 0;
  for (const entry of readdirSync(target, { withFileTypes: true })) {
    const child = join(target, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "target" || entry.name === "node_modules") continue;
      newest = Math.max(newest, newestMtimeMs(child));
    } else if (entry.isFile()) {
      newest = Math.max(newest, statSync(child).mtimeMs);
    }
  }
  return newest;
}

const inputPaths = [
  join(packagesDir, "sdk-rs", "Cargo.toml"),
  join(packagesDir, "sdk-rs", "src"),
  join(packagesDir, "sdk-rs", "data"),
  join(packagesDir, "sdk-wasm", "Cargo.toml"),
  join(packagesDir, "sdk-wasm", "Cargo.lock"),
  join(packagesDir, "sdk-wasm", "src"),
  join(sdkTsDir, "scripts", "build-wasm.mjs"),
];

const generatedDir = join(sdkTsDir, "src", "core", "generated");
const outputFiles = [
  join(generatedDir, "core.js"),
  join(generatedDir, "core.d.ts"),
  join(generatedDir, "core_bg.wasm"),
  join(generatedDir, "core_bg.wasm.d.ts"),
  join(sdkTsDir, "src", "core", "integrity.ts"),
];

const missing = outputFiles.some((file) => !existsSync(file));
const outMtime = missing ? 0 : Math.min(...outputFiles.map((file) => statSync(file).mtimeMs));
const newestInput = Math.max(...inputPaths.map(newestMtimeMs));

if (missing || newestInput > outMtime) {
  await import("./build-wasm.mjs");
}
