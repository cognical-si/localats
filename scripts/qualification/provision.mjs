import assert from "node:assert/strict";
import { createReadStream } from "node:fs";
import { copyFile, mkdir, readFile, realpath, stat, writeFile } from "node:fs/promises";
import { createServer } from "node:https";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { run, sha256 } from "./prepare.mjs";

export const packId = "localats-v1-32m-tech-en";
const cdn = "https://models.localats.com";
const manifestName = "model_manifest.json";
const tokenizer = "tokenizer.json";

export async function pinnedPack(root) {
  const { DEFAULT_PACK_CATALOG } = await import(pathToFileURL(join(root, "node_modules/@cognical/localats/dist/catalog/index.js")));
  return DEFAULT_PACK_CATALOG.find(({ id }) => id === packId);
}

async function publicStatus(names) {
  return Object.fromEntries(await Promise.all(names.map(async (name) => {
    try {
      const response = await fetch(`${cdn}/${packId}/${name}`, {
        method: "HEAD", redirect: "error", signal: AbortSignal.timeout(15_000),
      });
      return [name, response.status];
    } catch { return [name, "unreachable"]; }
  })));
}

async function verifySource(source, { manifest, tokenizerBytes }) {
  assert(source, "Pass a directory containing the pinned pack for a local HTTPS replay.");
  assert.deepEqual(JSON.parse(await readFile(join(source, manifestName), "utf8")), manifest);
  for (const [name, bytes, digest] of [
    [manifest.filename, manifest.bytes, manifest.sha256],
    [tokenizer, tokenizerBytes, manifest.tokenizerSha256],
  ]) {
    const path = join(source, name);
    assert.equal((await stat(path)).size, bytes);
    assert.equal(await sha256(path), digest);
  }
}

async function localHttps(root, source, names) {
  const key = join(root, "loopback-key.pem");
  const cert = join(root, "loopback-cert.pem");
  await run("openssl", ["req", "-x509", "-newkey", "rsa:2048", "-sha256", "-nodes", "-days", "1",
    "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1", "-addext",
    "basicConstraints=critical,CA:TRUE", "-keyout", key, "-out", cert]);
  const requests = [];
  const server = createServer({ key: await readFile(key), cert: await readFile(cert) }, async (request, response) => {
    const name = names.find((asset) => request.url === `/${packId}/${asset}`);
    if (request.method !== "GET" || !name) return response.writeHead(404).end();
    requests.push(name);
    const path = join(source, name);
    try {
      response.writeHead(200, { "content-length": (await stat(path)).size });
      const body = createReadStream(path);
      body.on("error", () => response.destroy());
      body.pipe(response);
    } catch { response.writeHead(500).end(); }
  });
  await new Promise((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
  const base = `https://127.0.0.1:${server.address().port}`;
  return { base, cert, requests, close: () => new Promise((resolve) => server.close(resolve)) };
}

export async function provision(root, source, env, { localPackOnly = false } = {}) {
  const descriptor = await pinnedPack(root);
  const { manifest } = descriptor;
  const names = [manifestName, manifest.filename, tokenizer];
  const statuses = localPackOnly ? null : await publicStatus(names);
  const install = async (base, extraEnv = {}) => {
    const started = performance.now();
    const { stdout } = await run(join(root, "node_modules/.bin/localats"), ["model", "install", packId,
      "--model-base-url", base, "--json"], { cwd: root, env: { ...env, ...extraEnv } });
    assert.equal(JSON.parse(stdout).offlineReady, true);
    return +(performance.now() - started).toFixed(2);
  };
  let transport;
  let publicInstallFailed = false;
  let installMilliseconds;
  let networkAssets;
  if (statuses && Object.values(statuses).every((status) => status === 200)) {
    try {
      installMilliseconds = await install(cdn);
      transport = "public HTTPS";
    } catch (error) {
      if (!source) throw error;
      publicInstallFailed = true;
    }
  }
  if (!transport) {
    await verifySource(source, descriptor);
    const loopback = await localHttps(root, source, names);
    try {
      installMilliseconds = await install(loopback.base, { NODE_EXTRA_CA_CERTS: loopback.cert });
    } finally {
      await loopback.close();
    }
    assert.deepEqual(loopback.requests.sort(), [manifest.filename, tokenizer].sort());
    transport = "loopback HTTPS with a trusted ephemeral certificate";
    networkAssets = loopback.requests;
  }
  const managed = join(env.XDG_CACHE_HOME, "localats/models", packId, manifest.version);
  const flat = join(root, "read-only-pack");
  await mkdir(flat, { mode: 0o700 });
  for (const name of names) await copyFile(join(managed, name), join(flat, name));
  assert.deepEqual(JSON.parse(await readFile(join(flat, manifestName), "utf8")), manifest);
  assert.equal(await sha256(join(flat, manifest.filename)), manifest.sha256);
  assert.equal(await sha256(join(flat, tokenizer)), manifest.tokenizerSha256);
  return { flat: await realpath(flat), receipt: { transport, publicHost: cdn, publicProbe: localPackOnly ? "skipped" : "performed", publicProbeHttpStatus: statuses,
    publicInstallAttempted: transport === "public HTTPS" || publicInstallFailed, publicInstallFailed,
    pack: { id: packId, version: manifest.version, onnxSha256: manifest.sha256, tokenizerSha256: manifest.tokenizerSha256,
      manifestSha256: await sha256(join(flat, manifestName)), weights: "pinned release ONNX" },
    install: true, installMilliseconds, networkAssets } };
}

const text = "I have worked in software engineering for several years. I built and deployed Python services with the team.";
export const job = "We are hiring an engineer to develop software with Python.\nRequirements\n- Experience with Python.";
export const evaluationDate = "2026-12-18";

export async function documents(root) {
  const directory = join(root, "documents");
  const batch = join(directory, "batch");
  await mkdir(batch, { recursive: true });
  const pdf = (ordinal) => {
    const content = `BT /F1 12 Tf 32 720 Td (${text}) Tj 0 -20 Td (I maintained software on team project ${ordinal}.) Tj ET`;
    const objects = [
      "<< /Type /Catalog /Pages 2 0 R >>",
      "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
      "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
      "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
      `<< /Length ${Buffer.byteLength(content)} >>\nstream\n${content}\nendstream`,
    ];
    let bytes = "%PDF-1.4\n";
    const offsets = objects.map((object, index) => {
      const offset = Buffer.byteLength(bytes);
      bytes += `${index + 1} 0 obj\n${object}\nendobj\n`;
      return offset;
    });
    return bytes + `xref\n0 6\n0000000000 65535 f \n${offsets.map((offset) => String(offset).padStart(10, "0") + " 00000 n \n").join("")}` +
      `trailer\n<< /Root 1 0 R /Size 6 >>\nstartxref\n${Buffer.byteLength(bytes)}\n%%EOF\n`;
  };
  const resume = join(directory, "resume.txt");
  const jobPath = join(directory, "job.txt");
  const single = join(directory, "single");
  await mkdir(single);
  const pdfPath = join(single, "resume.pdf");
  await Promise.all([writeFile(resume, text), writeFile(jobPath, job), writeFile(pdfPath, pdf(0)),
    ...Array.from({ length: 100 }, (_, index) => writeFile(join(batch, `resume-${String(index).padStart(3, "0")}.pdf`), pdf(index)))]);
  return { directory, resume, jobPath, pdfPath, batch, single };
}
