import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile, readdir } from "node:fs/promises";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";
import Ajv from "ajv/dist/2020.js";
import { repo, run } from "./prepare.mjs";
import { evaluationDate } from "./provision.mjs";

export async function toolValidator() {
  const directory = join(repo, "packages/spec/schema");
  const ajv = new Ajv({ strict: false });
  ajv.addFormat("date", (value) => {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
    const date = new Date(value + "T00:00:00Z");
    return Number.isFinite(+date) && date.toISOString().slice(0, 10) === value;
  });
  for (const name of await readdir(directory)) {
    if (!name.endsWith(".schema.json")) continue;
    ajv.addSchema(JSON.parse(await readFile(join(directory, name), "utf8")));
  }
  return (name, value) => {
    const validate = ajv.getSchema(`urn:localats:spec:tool-${name}-v1`);
    assert(validate, "Missing frozen tool schema");
    assert(validate(value), ajv.errorsText(validate.errors));
    assert(!/\/Users\/|C:\\\\Users\\\\/i.test(JSON.stringify(value)), "Tool result exposed a host path");
    return value;
  };
}

class StdioClient {
  #nextId = 0;
  #pending = new Map();
  #badFrames = false;
  #child;
  #ended;

  constructor(binary, args, options) {
    this.#child = spawn(binary, args, { ...options, stdio: ["pipe", "pipe", "pipe"] });
    this.#child.stderr.resume();
    this.#ended = once(this.#child, "close");
    const lines = createInterface({ input: this.#child.stdout });
    lines.on("line", (line) => {
      try {
        const frame = JSON.parse(line);
        if (frame.jsonrpc !== "2.0") throw new Error("Invalid JSON-RPC version");
        if ("id" in frame) {
          const resolve = this.#pending.get(frame.id);
          if (!resolve) throw new Error("Unsolicited response");
          resolve(frame);
        } else if (typeof frame.method !== "string") throw new Error("Invalid JSON-RPC notification");
      } catch { this.#badFrames = true; }
    });
  }

  get pid() { return this.#child.pid; }

  #send(frame) { this.#child.stdin.write(JSON.stringify({ jsonrpc: "2.0", ...frame }) + "\n"); }

  async #request(method, params) {
    const id = ++this.#nextId;
    const response = new Promise((resolve) => this.#pending.set(id, resolve));
    const timeout = new AbortController();
    try {
      this.#send({ id, method, params });
      const result = await Promise.race([response, this.#ended.then(() => { throw new Error("MCP exited early"); }),
        delay(150_000, undefined, { signal: timeout.signal }).then(() => { throw new Error("MCP request timed out"); })]);
      assert(!result.error, "JSON-RPC returned an error");
      return result.result;
    } finally {
      timeout.abort();
      this.#pending.delete(id);
    }
  }

  async list() {
    await this.#request("initialize", { protocolVersion: "2025-11-25", capabilities: {},
      clientInfo: { name: "localats-qualification", version: "1" } });
    this.#send({ method: "notifications/initialized" });
    const { tools } = await this.#request("tools/list");
    assert.deepEqual(tools.map(({ name }) => name).sort(), ["audit_resume", "batch_triage", "extract_document", "model_status"]);
  }

  async call(name, args, error = false) {
    const result = await this.#request("tools/call", { name, arguments: args });
    assert.equal(Boolean(result.isError), error);
    assert.deepEqual(JSON.parse(result.content[0].text), result.structuredContent);
    return result.structuredContent;
  }

  async close() {
    this.#child.stdin.end();
    const kill = setTimeout(() => this.#child.kill("SIGKILL"), 5_000);
    try {
      assert.deepEqual(await this.#ended, [0, null], "MCP failed to shut down cleanly at EOF");
      assert.equal(this.#badFrames, false, "Non-JSON-RPC text was written to stdio");
    } finally { clearTimeout(kill); }
  }
}

const roles = ["parent", "parser", "inference", "total"];

async function rss(pid) {
  const { stdout } = await run("ps", ["-axo", "pid=,ppid=,rss=,command="]);
  const values = { parent: 0, parser: 0, inference: 0 };
  for (const line of stdout.split("\n")) {
    const match = /^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.+)$/.exec(line);
    if (!match) continue;
    const [, id, parent, memory, command] = match;
    if (+id === pid) values.parent += +memory;
    if (+parent === pid && /[/\\]parser-worker\.js(?:\s|$)/.test(command)) values.parser += +memory;
    if (+parent === pid && /[/\\]inference-worker\.js(?:\s|$)/.test(command)) values.inference += +memory;
  }
  values.total = values.parent + values.parser + values.inference;
  return values;
}

async function measure(pid, action) {
  const samples = [await rss(pid)];
  const deadline = performance.now() + 150_000;
  let done = false;
  const collector = (async () => {
    while (!done && performance.now() < deadline) {
      await delay(50);
      samples.push(await rss(pid));
    }
  })();
  const start = performance.now();
  try {
    const result = await action();
    const milliseconds = +(performance.now() - start).toFixed(2);
    return { result, milliseconds, samples };
  } finally {
    done = true;
    await collector;
  }
}

function stats({ milliseconds, samples }) {
  const peakKiB = Object.fromEntries(roles.map((role) => [role, Math.max(...samples.map((sample) => sample[role]))]));
  const averageKiB = Object.fromEntries(roles.map((role) => [role,
    Math.round(samples.reduce((sum, sample) => sum + sample[role], 0) / samples.length)]));
  return { milliseconds, peakKiB, averageKiB, samples: samples.length };
}

export async function runSmokes(root, flat, doc, env, validate) {
  const cwd = root;
  const bin = join(root, "node_modules/.bin");
  const cli = join(bin, "localats");
  const python = join(root, "venv/bin/localats-py");
  const options = { cwd, env: { ...env, LOCALATS_OFFLINE: "1", LOCALATS_ORT_THREADS: "4" } };
  const grant = ["--allow-dir", doc.directory];
  const custom = ["--model-dir", flat];
  const timed = ["--date", evaluationDate];
  const expectJson = async (file, args, schema, validCodes = [0]) => {
    let stdout, code = 0;
    try { ({ stdout } = await run(file, [...args, "--json"], options)); }
    catch (error) { ({ code, stdout } = error); }
    assert(validCodes.includes(code), `${schema} returned unexpected exit ${code}`);
    return { result: validate(schema, JSON.parse(stdout)), code };
  };

  assert.match((await run("npx", ["--no-install", "localats", "--help"], options)).stdout, /localats/);
  assert.match((await run(python, ["--help"], options)).stdout, /localats-py/);
  const statusArgs = ["model-status", "--offline"];
  for (const [flags, kind] of [[[], "default"], [custom, "custom"]]) {
    const status = (await expectJson(cli, [...statusArgs, ...flags], "model-status")).result;
    assert(status.offlineReady);
    assert.equal(status.cacheLocationKind, kind);
  }
  const diagnostics = (await expectJson(cli, ["extract", doc.pdfPath, ...grant, "--diagnostics-only"], "extract")).result;
  assert.equal(diagnostics.format, "pdf");
  assert(diagnostics.wordCount > 0);
  const audit = await expectJson(cli, ["audit", doc.resume, doc.jobPath, ...grant, ...custom, ...timed], "audit", [0, 2]);
  const triage = (await expectJson(cli, ["triage", doc.single, doc.jobPath, ...grant, ...timed], "triage")).result;
  assert(triage.candidates.length === 1 && !triage.errors.length);
  assert((await expectJson(python, ["model-status", ...custom], "model-status")).result.offlineReady);
  const pyAudit = await expectJson(python, ["audit", doc.resume, doc.jobPath, ...custom, ...timed], "audit", [0, 2]);

  const auditArgs = { resume_path: doc.resume, job_path: doc.jobPath, evaluation_date: evaluationDate };
  const stdio = new StdioClient("npx", ["--no-install", "localats-mcp", ...grant, "--offline", ...custom], options);
  try {
    await stdio.list();
    validate("extract", await stdio.call("extract_document", { file_path: doc.pdfPath, diagnostics_only: true }));
    validate("audit", await stdio.call("audit_resume", auditArgs));
    validate("triage", await stdio.call("batch_triage", { resume_dir: doc.single, job_path: doc.jobPath, evaluation_date: evaluationDate }));
    assert(validate("model-status", await stdio.call("model_status", {})).offlineReady);
    assert.equal(validate("error", await stdio.call("extract_document", { file_path: doc.pdfPath }, true)).code, "DISCLOSURE_DENIED");
  } finally { await stdio.close(); }

  const start = performance.now();
  const native = new StdioClient(join(bin, "localats-mcp"), [...grant, "--offline", ...custom], options);
  try {
    await native.list();
    const handshakeMs = +(performance.now() - start).toFixed(2);
    const handshakeRssKiB = await rss(native.pid);
    await native.call("extract_document", { file_path: doc.pdfPath, diagnostics_only: true });
    const first = await measure(native.pid, () => native.call("audit_resume", auditArgs));
    const warm = [];
    for (let i = 0; i < 3; i++) {
      const initial = performance.now();
      await native.call("audit_resume", auditArgs);
      warm.push(+(performance.now() - initial).toFixed(2));
    }
    const batch = await measure(native.pid, () => native.call("batch_triage", {
      resume_dir: doc.batch, job_path: doc.jobPath, evaluation_date: evaluationDate,
    }));
    validate("triage", batch.result);
    assert.equal(batch.result.candidates.length, 100);
    assert.equal(batch.result.errors.length, 0);
    const batchStats = stats(batch);
    assert(batchStats.peakKiB.parser > 0 && batchStats.peakKiB.inference > 0);
    return { nodeCli: { help: true, managedOfflineStatus: true, customOfflineStatus: true, extractPdf: true,
      auditExit: audit.code, triage: true },
    pythonCli: { help: true, customOfflineStatus: true, auditExit: pyAudit.code },
    mcp: { transport: "stdio", launch: "npx --no-install", jsonRpcOnly: true, allToolsSchemaValid: true,
      structuredContentMatchesText: true, errorSchemaValid: true, eofShutdown: true },
    performance: { timing: "Preinstalled binary and local in-process monotonic timer. Audit latency includes IPC and parsing.",
      ortThreads: 4, handshakeMs, handshakeUnder500Ms: handshakeMs < 500, handshakeRssKiB,
      firstInference: stats(first), warmInferenceMs: warm, batch100Pdf: { ...batchStats,
        allScored: true, noCandidateErrors: true, comparable: batch.result.comparable,
        input: "Generated minimal text PDF fixtures", rssSamplingIntervalMs: 50 } } };
  } finally { await native.close(); }
}
