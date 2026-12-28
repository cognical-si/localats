import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { copyFile, readFile } from "node:fs/promises";
import { arch, platform } from "node:os";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { parityOrtVersion, repo, run, sha256 } from "./prepare.mjs";
import { evaluationDate } from "./provision.mjs";

const directory = new URL("./", import.meta.url);
const fields = {
  requirements: (report) => report.findings.map(({ reqId, text, necessity, label }) => ({ reqId, text, necessity, label })),
  scoresAndMandatoryGaps: (report) => report.score,
  offsetsAndEvidenceSources: (report) => report.findings.map(({ evidenceSpans }) =>
    evidenceSpans.map(({ charStart, charEnd, source }) => [charStart, charEnd, source])),
  guardrails: (report) => report.findings.map(({ trace }) => trace),
  coverage: (report) => {
    const { jdTokens, coverageComplete, windowCount } = report.documentDiagnostics;
    return { jdTokens, coverageComplete, windowCount };
  },
};

export async function parity(root, pack, { comparisonOrt } = {}) {
  const fixture = join(repo, "packages/spec/conformance/multi_window_parity.golden.json");
  const runner = join(root, "real-parity-node.mjs");
  await copyFile(new URL("real-parity-node.mjs", directory), runner);
  const options = { cwd: root, timeout: 600_000 };
  const readResult = async (path) => JSON.parse(await readFile(path, "utf8"));
  const runNode = async (threads) => {
    const inputs = join(root, `parity-inputs-${threads}.json`);
    const output = join(root, `parity-node-${threads}.json`);
    await run(process.execPath, [runner, fixture, pack, inputs, output, evaluationDate, String(threads)], options);
    return { inputs, result: await readResult(output) };
  };
  const runPython = async (venv, inputs, threads, expectedOrt) => {
    const output = join(root, `parity-python-${venv}-${threads}.json`);
    await run(join(root, venv, "bin/python"), ["-I", fileURLToPath(new URL("real_parity_python.py", directory)),
      pack, inputs, output, String(threads)], options);
    const result = await readResult(output);
    assert.equal(result.ort, expectedOrt);
    return result;
  };

  const single = await runNode(1);
  const singlePython = await runPython("venv", single.inputs, 1, parityOrtVersion);
  const reference = compare(single.result, singlePython, 1);
  const four = await runNode(4);
  assert.equal(await sha256(four.inputs), await sha256(single.inputs), "The thread counts must use the same fixtures");
  const fourPython = await runPython("venv", four.inputs, 4, parityOrtVersion);
  const matchedFourThreads = observation(compare(four.result, fourPython, 4));
  assert(matchedFourThreads.withinProbabilityTolerance, "Matched four-thread probability parity failed");
  if (platform() === "darwin" && arch() === "arm64") {
    matchedFourThreads.note = "The Node arm64 ORT build reports -DCPUINFO_SUPPORTED. The prior thread sweep localized most of the CPU logit drift to Node when moving from one to four threads. The specific MLAS kernel was not isolated.";
  }
  const observations = { matchedFourThreads };
  if (comparisonOrt) {
    const otherPython = await runPython("comparison-venv", single.inputs, 1, comparisonOrt);
    observations.crossVersion = observation(compare(single.result, otherPython, 1));
  }
  return {
    ...reference,
    passes: reference.alignedLogits && reference.comparedReaderCalls > 0 && reference.exactReportFields
      && reference.probabilitiesComparable && reference.withinLogitTolerance && reference.withinProbabilityTolerance,
    observations,
  };
}

function observation(result) {
  assert(result.exactReportFields, "Informational runtime comparison changed report fields");
  assert(result.alignedLogits && result.comparedReaderCalls > 0 && result.probabilitiesComparable,
    "Informational runtime comparison could not align the reader outputs");
  const { boundaries, ...summary } = result;
  return { ...summary, logitsGating: false };
}

function compare(node, py, threads) {
  assert.equal(node.provider, "cpu");
  assert.equal(py.provider, "CPUExecutionProvider");
  assert.equal(node.ort, parityOrtVersion);
  const { executionProviders, ...nodeOptions } = node.sessionOptions;
  assert.deepEqual(executionProviders, ["cpu"]);
  const sessionOptions = { intraOpNumThreads: threads, interOpNumThreads: 1, executionMode: "sequential",
    graphOptimizationLevel: "all", enableCpuMemArena: true, enableMemPattern: true };
  assert.deepEqual(nodeOptions, sessionOptions);
  assert.deepEqual(py.sessionOptions, sessionOptions);
  assert.equal(node.observations.length, py.observations.length);
  let maxLogitDelta = 0;
  let maxProbabilityDelta = 0;
  let alignedLogits = true;
  let comparedCalls = 0;
  let pythonOnlyCalls = 0;
  let probabilitiesComparable = true;
  const mismatches = [];
  const boundaries = [];
  const perOutput = { bio: 0, support: 0, evidence: 0 };
  for (const [index, js] of node.observations.entries()) {
    const other = py.observations[index];
    assert.deepEqual([js.id, js.policy], [other.id, other.policy]);
    const different = Object.entries(fields).filter(([, project]) =>
      !isDeepStrictEqual(project(js.report), project(other.report))).map(([name]) => name);
    const windows = [js.report.documentDiagnostics.windowCount, other.report.documentDiagnostics.windowCount];
    boundaries.push({ fixture: js.id, policy: js.policy, nodeWindows: windows[0], pythonWindows: windows[1] });
    const available = [...other.calls];
    for (const { inputHash, logits } of js.calls) {
      const match = available.findIndex((call) => call.inputHash === inputHash);
      if (match === -1) {
        alignedLogits = false;
        if (!different.includes("readerInputs")) different.push("readerInputs");
        continue;
      }
      const [reference] = available.splice(match, 1);
      comparedCalls++;
      for (const head of Object.keys(perOutput)) {
        const left = Buffer.from(logits[head], "base64");
        const right = Buffer.from(reference.logits[head], "base64");
        assert.equal(left.length, right.length);
        assert(left.length > 0 && left.length % 4 === 0);
        for (let offset = 0; offset < left.length; offset += 4) {
          const delta = Math.abs(left.readFloatLE(offset) - right.readFloatLE(offset));
          assert(Number.isFinite(delta));
          perOutput[head] = Math.max(perOutput[head], delta);
          maxLogitDelta = Math.max(maxLogitDelta, delta);
        }
      }
    }
    pythonOnlyCalls += available.length;
    const relevant = (report) => report.findings.map(({ reqId, text }) => [reqId, text]);
    if (!isDeepStrictEqual(relevant(js.report), relevant(other.report))) probabilitiesComparable = false;
    else for (const [findingIndex, { probabilities }] of js.report.findings.entries()) {
      for (const [label, value] of Object.entries(probabilities)) {
        const delta = Math.abs(value - other.report.findings[findingIndex].probabilities[label]);
        assert(Number.isFinite(delta));
        maxProbabilityDelta = Math.max(maxProbabilityDelta, delta);
      }
    }
    if (different.length) mismatches.push({ fixture: js.id, policy: js.policy, fields: different });
  }
  const tolerance = 1e-4;
  const exactReportFields = mismatches.every(({ fields: changed }) => changed.every((field) => field === "readerInputs"));
  return { sdk: "1.1.3", node: { ort: node.ort, provider: node.provider }, python: { ort: py.ort, provider: py.provider }, sessionOptions,
    executionProfile: "4096/4096/256", evaluationDate, policies: ["strict", "balanced"],
    normalization: "SDK canonical text normalization", weights: "pinned release ONNX",
    inputs: "Public synthetic window-boundary fixtures padded with the release tokenizer",
    tolerance, exactReportFields, alignedLogits, probabilitiesComparable,
    comparedReaderCalls: comparedCalls, pythonOnlyReaderCalls: pythonOnlyCalls,
    readerAlignment: "Match SHA-256 fingerprints of all four little-endian ORT input tensors, including shapes and dtypes. Python can run an extra BIO pass.",
    maxLogitDelta: comparedCalls ? maxLogitDelta : null,
    perHeadMaximumLogitDelta: comparedCalls ? perOutput : null,
    maxProbabilityDelta, boundaries, mismatches,
    withinLogitTolerance: comparedCalls > 0 && maxLogitDelta <= tolerance,
    withinProbabilityTolerance: probabilitiesComparable && maxProbabilityDelta <= tolerance };
}
