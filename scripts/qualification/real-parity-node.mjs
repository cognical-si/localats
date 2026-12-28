import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { endianness } from "node:os";
import { join } from "node:path";

for (const key of ["window", "document", "Worker", "navigator", "caches", "self"]) delete globalThis[key];
const { createLocalATS, LOCALATS_V1_EXECUTION_PROFILE: profile } = await import("@cognical/localats");
const { createNodeBackend } = await import("@cognical/localats/node");
const sdk = import.meta.resolve("@cognical/localats");
const { planJobBatches } = await import(new URL("inference/pipeline.js", sdk));
const { env, InferenceSession } = await import("onnxruntime-node");
const [fixtureFile, pack, inputsFile, resultFile, evaluationDate, threads] = process.argv.slice(2);
const intraOpNumThreads = Number(threads);
assert([1, 4].includes(intraOpNumThreads));
assert.equal(endianness(), "LE");

let inputHash;
let sessionOptions;
const create = InferenceSession.create.bind(InferenceSession);
InferenceSession.create = async (bytes, options) => {
  sessionOptions = { ...options, graphOptimizationLevel: "all", enableCpuMemArena: true, enableMemPattern: true };
  const session = await create(bytes, sessionOptions);
  const run = session.run.bind(session);
  session.run = (feeds, ...args) => {
    const digest = createHash("sha256");
    for (const name of ["input_ids", "attention_mask", "resume_mask", "req_membership"]) {
      const { data, dims, type } = feeds[name];
      assert.equal(type, name === "input_ids" || name === "attention_mask" ? "int64" : "float32");
      digest.update(JSON.stringify([name, type, dims]));
      digest.update(Buffer.from(data.buffer, data.byteOffset, data.byteLength));
    }
    inputHash = digest.digest("hex");
    return run(feeds, ...args);
  };
  return session;
};
const manifest = JSON.parse(await readFile(join(pack, "model_manifest.json"), "utf8"));
const backend = createNodeBackend({
  manifest, bytes: await readFile(join(pack, manifest.filename)), tokenizerBytes: await readFile(join(pack, "tokenizer.json")),
}, undefined, { ...profile, intraOpNumThreads, interOpNumThreads: 1, executionMode: "sequential" });
const engine = await createLocalATS({ backend, policy: profile.policy });
const inputs = [];
const observations = [];
const score = backend.score.bind(backend);
let calls;
backend.score = async (request) => {
  inputHash = undefined;
  const result = await score(request);
  assert(inputHash, "Missing ONNX input tensor fingerprint");
  calls.push({
    inputHash,
    logits: Object.fromEntries(Object.entries(result).map(([name, rows]) => [
      name, Buffer.from(Float32Array.from(rows.flat()).buffer).toString("base64"),
    ])),
  });
  return result;
};

const pad = (text, target) => {
  const encode = (input) => backend.tokenizer.encode(input).length;
  const diff = target - encode(text);
  assert(diff >= 0);
  if (!diff) return text;
  const padded = text + " x".repeat(diff);
  assert.equal(encode(padded), target);
  return padded;
};

try {
  const fixtures = JSON.parse(await readFile(fixtureFile, "utf8"));
  const jdCap = Math.floor(profile.maxTokens * 0.35);
  for (const item of fixtures.cases.filter(({ op }) => op === "multi_window")) {
    const jobDescription = pad(item.job, item.jdTokenTarget ?? backend.tokenizer.encode(item.job).length);
    const jd = planJobBatches(jobDescription, backend.tokenizer.encodeWithOffsets(jobDescription), jdCap);
    const capacity = profile.maxTokens - Math.max(...jd.map(({ tokens }) => tokens.length)) - 3;
    const resume = pad(item.resume, capacity + item.resumeDelta);
    for (const policy of new Set(item.policies)) {
      const input = { id: item.id, jobDescription, resume, policy, evaluationDate, capacity };
      inputs.push(input);
      calls = [];
      const report = await engine.audit(input);
      observations.push({ id: item.id, policy, report, calls });
    }
  }
} finally { await engine.dispose(); }
await writeFile(inputsFile, JSON.stringify(inputs));
await writeFile(resultFile, JSON.stringify({ ort: env.versions.node, provider: "cpu", sessionOptions, observations }));
