import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { arch, platform, release } from "node:os";
import { join } from "node:path";
import { parseArgs, stripVTControlCharacters } from "node:util";
import { externalRoot, parityOrtVersion, prepare, repo, run, sha256 } from "./qualification/prepare.mjs";
import { documents, provision } from "./qualification/provision.mjs";
import { runSmokes, toolValidator } from "./qualification/packed-smoke.mjs";
import { parity } from "./qualification/parity.mjs";

const { values } = parseArgs({ options: {
  help: { type: "boolean" }, directory: { type: "string" }, "model-dir": { type: "string" }, output: { type: "string" },
  "build-python": { type: "string", default: "python3" }, staged: { type: "boolean" },
  "local-pack-only": { type: "boolean" }, "comparison-ort": { type: "string" },
} });
if (values.help) {
  process.stdout.write("Usage: node scripts/qualify-packed-1-1-3.mjs --directory <empty-external-dir> --output <receipt.json> [--model-dir <pinned-pack>] [--build-python <python>] [--local-pack-only] [--comparison-ort <version>] [--staged]\n");
  process.exit(0);
}
assert(values.directory && values.output, "Pass --directory with an external scratch folder and --output with the receipt destination.");
const root = await externalRoot(values.directory);
const python = join(root, "venv/bin/python");
const text = ({ stdout }) => stripVTControlCharacters(stdout.toString()).trim();

function vitest({ stdout }) {
  const counts = [...stripVTControlCharacters(stdout.toString()).matchAll(/^\s*Tests\s+(\d+) passed(?:\s*\|\s*(\d+) skipped)?/gm)];
  assert(counts.length > 0);
  return { passed: counts.reduce((sum, [, passed]) => sum + +passed, 0),
    skipped: counts.reduce((sum, [, , skipped]) => sum + +(skipped ?? 0), 0) };
}

const sourceCommit = text(await run("git", ["rev-parse", "HEAD"], { cwd: repo }));
if (!values.staged) await run("npm", ["run", "build"], { cwd: repo });
const artifacts = values.staged ? JSON.parse(await readFile(join(root, "artifacts.json"), "utf8"))
  : (await prepare(root, values["build-python"], values["comparison-ort"])).artifacts;
assert.equal(artifacts.python.ort, parityOrtVersion);
const comparisonOrt = artifacts.python.comparison?.ort;
if (values["comparison-ort"]) assert.equal(comparisonOrt, values["comparison-ort"]);
for (const file of [artifacts.node.sdk, artifacts.node.mcp, artifacts.python.wheel, artifacts.python.sdist]) {
  assert.equal(await sha256(join(root, file.filename)), file.sha256);
}
const versions = {};
for (const name of ["onnxruntime-node", "pdfjs-dist"]) {
  versions[name] = JSON.parse(await readFile(join(root, "node_modules", name, "package.json"), "utf8")).version;
}
artifacts.python.verifiedContents = ["LICENSE", "tech-skills.json", "router-data.json", "py.typed", "localats-py entry point"];
artifacts.node.installedDependencyVersions = versions;

const env = { ...process.env, XDG_CACHE_HOME: join(root, "managed-cache"), NO_COLOR: "1" };
for (const key of ["LOCALATS_MODEL_DIR", "LOCALATS_MODEL_BASE_URL", "LOCALATS_OFFLINE", "NODE_OPTIONS", "PYTHONPATH"]) delete env[key];
const installed = await provision(root, values["model-dir"], env, { localPackOnly: values["local-pack-only"] });
process.stdout.write("Pinned pack installed. Running external CLI, stdio and PDF batch checks.\n");
const smoke = await runSmokes(root, installed.flat, await documents(root), env, await toolValidator());
process.stdout.write("External CLI and stdio checks passed. Measuring real-pack Node and Python CPU parity.\n");
const realParity = await parity(root, installed.flat, { comparisonOrt });
process.stdout.write(`Canonical one-thread real-pack parity ${realParity.passes ? "passed" : "failed"}. Running workspace verification.\n`);
await run("npm", ["run", "build"], { cwd: repo });
const ts = vitest(await run("npm", ["test"], { cwd: repo, env: { ...env, LOCALATS_PARITY_PYTHON: python } }));
assert.equal(ts.skipped, 0);
const unittest = await run(values["build-python"], ["-m", "unittest", "discover", "-s", "packages/sdk-py/conformance_tests"], {
  cwd: repo, env: { ...env, PYTHONPATH: "packages/sdk-py" },
});
const pyText = unittest.stderr.toString();
const py = { ran: +(/Ran (\d+) tests/.exec(pyText)?.[1] ?? 0), skipped: +(/skipped=(\d+)/.exec(pyText)?.[1] ?? 0) };
assert(py.ran > 0);
const goldens = text(await run("shasum", ["-a", "256", "-c", "SHA256SUMS"], { cwd: join(repo, "packages/spec/conformance") }));
const verifiedGoldens = (goldens.match(/: OK$/gm) ?? []).length;
assert.equal(verifiedGoldens, 9);

const publicProvisioningVerified = installed.receipt.transport === "public HTTPS";
const gates = {
  publicModelProvisioning: publicProvisioningVerified,
  installedMcpHandshake: smoke.performance.handshakeUnder500Ms,
  deterministicRealParity: realParity.passes,
  pythonConformanceWithoutSkips: py.skipped === 0,
};
const blockingChecks = Object.keys(gates).filter((name) => !gates[name]);
const receipt = { schemaVersion: "localats.qualification.packed.v1", sdkSourceCommit: sourceCommit,
  environment: { platform: platform(), osRelease: release(), arch: arch(), node: process.version, headless: true },
  artifacts, provisioning: { ...installed.receipt, publicProvisioningVerified },
  ...smoke, realParity, workspace: { built: true, vitest: ts, pythonUnittest: py, verifiedGoldens },
  gates, blockingChecks, passes: blockingChecks.length === 0,
};
const serialized = JSON.stringify(receipt, null, 2) + "\n";
assert(!/\/Users\/|[A-Z]:\\+Users\\+|\u2014|\b(?:waiver|moat)\b/i.test(serialized));
await writeFile(values.output, serialized);
process.stdout.write(serialized);
if (!receipt.passes) process.exitCode = 1;
