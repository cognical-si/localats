import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { lstat, readdir, realpath, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

export const repo = fileURLToPath(new URL("../../", import.meta.url));
const exec = promisify(execFile);
export const parityOrtVersion = "1.22.0";

export async function run(file, args, options = {}) {
  return exec(file, args, { maxBuffer: 24 * 1024 ** 2, timeout: 180_000, ...options });
}

export async function sha256(path) {
  const digest = createHash("sha256");
  for await (const bytes of createReadStream(path)) digest.update(bytes);
  return digest.digest("hex");
}

export async function externalRoot(directory, extraExcluded = []) {
  const path = await realpath(directory);
  const bases = [await realpath(repo)];
  for (const excluded of extraExcluded) {
    const resolved = await realpath(excluded).catch(() => null);
    if (resolved) bases.push(resolved);
  }
  for (const base of bases) {
    if (path === base || !relative(base, path).startsWith("../")) {
      throw new Error("Use an external qualification directory");
    }
  }
  return path;
}

export async function footprint(directory) {
  let bytes = 0;
  let files = 0;
  for (const entry of await readdir(directory, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile()) continue;
    bytes += (await lstat(join(entry.parentPath, entry.name))).size;
    files++;
  }
  return { bytes, files };
}

async function npmPack(root, workspace) {
  const { stdout } = await run("npm", ["pack", "--pack-destination", root, "--json"], { cwd: join(repo, "packages", workspace) });
  const [pack] = JSON.parse(stdout);
  const path = join(root, pack.filename);
  assert.equal((await lstat(path)).size, pack.size);
  return { filename: pack.filename, sha256: await sha256(path), bytes: pack.size, files: pack.files.length,
    version: pack.version };
}

async function pythonArtifact(root, filename, wheel, python) {
  const path = join(root, filename);
  const { stdout } = await run(python, ["-c", `
import json, sys, tarfile, zipfile
path, wheel = sys.argv[1:]
if wheel == "true":
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        entry = next(name for name in names if name.endswith(".dist-info/entry_points.txt"))
        config = archive.read(entry).decode()
else:
    with tarfile.open(path) as archive:
        names = archive.getnames()
        entry = next(name for name in names if name.endswith("/pyproject.toml"))
        config = archive.extractfile(entry).read().decode()
print(json.dumps([names, config]))
`, path, String(wheel)]);
  const [members, config] = JSON.parse(stdout);
  for (const name of ["tech-skills.json", "router-data.json", "py.typed", "cli.py"]) {
    assert(members.some((member) => member.endsWith(`localats/${name}`)));
  }
  assert(members.some((member) => member.endsWith("/LICENSE")));
  if (wheel) {
    assert.match(config, /^localats-py\s*=\s*localats\.cli:main$/m);
  } else {
    assert.match(config, /^localats-py\s*=\s*"localats\.cli:main"$/m);
  }
  return { filename, bytes: (await lstat(path)).size, sha256: await sha256(path) };
}

export async function prepare(directory, buildPython = "python3", comparisonOrt) {
  if (comparisonOrt !== undefined) {
    assert(/^\d+\.\d+\.\d+$/.test(comparisonOrt) && comparisonOrt !== parityOrtVersion,
      "The comparison runtime must be a distinct, explicitly versioned ORT release.");
  }
  const root = await externalRoot(directory);
  assert.deepEqual(await readdir(root), [], "Provision into an empty external directory");
  const cwd = root;
  const nodePack = (async () => {
    const sdk = await npmPack(root, "sdk-ts");
    const mcp = await npmPack(root, "mcp-server");
    await run("npm", ["init", "-y"], { cwd });
    await run("npm", ["install", `./${sdk.filename}`, `./${mcp.filename}`, "--omit=optional", "--no-audit", "--no-fund"], { cwd });
    const modules = join(root, "node_modules");
    for (const name of ["localats", "localats-mcp"]) {
      const install = join(modules, "@cognical", name);
      assert.equal(await realpath(install), install, "Expected a real package directory");
    }
    const { stdout } = await run(process.execPath, ["-e",
      'for (const pkg of ["canvas", "@napi-rs/canvas"]) {try {require.resolve(pkg);process.exit(1);} catch(e) {if(e.code!=="MODULE_NOT_FOUND") throw e;}} console.log("absent");'], { cwd });
    assert.equal(stdout.trim(), "absent");
    const npm = (await run("npm", ["--version"], { cwd })).stdout.trim();
    return { sdk, mcp, npm, canvas: "absent", workspaceSymlinks: false, unpacked: {
      nodeModules: await footprint(modules),
      onnxruntimeNode: await footprint(join(modules, "onnxruntime-node")),
      pdfjsDist: await footprint(join(modules, "pdfjs-dist")),
    } };
  })();
  const pythonPack = (async () => {
    await run(buildPython, ["-m", "build", "--outdir", root], { cwd: join(repo, "packages/sdk-py") });
    const wheel = await pythonArtifact(root, "localats-1.1.3-py3-none-any.whl", true, buildPython);
    const sdist = await pythonArtifact(root, "localats-1.1.3.tar.gz", false, buildPython);
    const install = async (directory, ortVersion) => {
      const venv = join(root, directory);
      await run(buildPython, ["-m", "venv", venv], { cwd });
      const python = join(venv, "bin/python");
      await run(python, ["-m", "pip", "install", join(root, wheel.filename), `onnxruntime==${ortVersion}`], { cwd });
      const { stdout } = await run(python, ["-I", "-c",
        "import json,sys,localats,onnxruntime as ort; print(json.dumps([sys.version.split()[0],localats.__version__,ort.__version__]))"], { cwd });
      const [version, sdk, ort] = JSON.parse(stdout);
      assert.equal(sdk, "1.1.3");
      assert.equal(ort, ortVersion);
      return { version, ort };
    };
    const canonical = await install("venv", parityOrtVersion);
    const comparison = comparisonOrt ? await install("comparison-venv", comparisonOrt) : undefined;
    return { wheel, sdist, ...canonical, comparison };
  })();
  const outcomes = await Promise.allSettled([nodePack, pythonPack]);
  for (const outcome of outcomes) if (outcome.status === "rejected") throw outcome.reason;
  const [node, python] = outcomes.map(({ value }) => value);
  const artifacts = { node, python };
  await writeFile(join(root, "artifacts.json"), JSON.stringify(artifacts, null, 2) + "\n");
  return { artifacts };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const [, , root, buildPython, comparisonOrt] = process.argv;
  assert(root, `Pass an empty external folder, for example under ${dirname(tmpdir())}.`);
  try {
    const { artifacts } = await prepare(root, buildPython, comparisonOrt);
    process.stdout.write(JSON.stringify(artifacts, null, 2) + "\n");
  } catch (error) {
    // Staging failures are local diagnostics and are never copied into receipts.
    process.stderr.write(String(error) + "\n");
    process.exitCode = 1;
  }
}
