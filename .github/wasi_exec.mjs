// wasi_exec.mjs runs a wasip1 program in the WASI of Node.js, for
// go test -exec in CI: node wasi_exec.mjs prog.wasm args...
import { WASI } from "node:wasi";
import fs from "node:fs";
const [prog, ...args] = process.argv.slice(2);
const wasi = new WASI({ version: "preview1", args: [prog, ...args], env: { ...process.env, PWD: process.cwd() }, preopens: { "/": "/" }, returnOnExit: true });
const instance = await WebAssembly.instantiate(await WebAssembly.compile(fs.readFileSync(prog)), wasi.getImportObject());
process.exitCode = wasi.start(instance);
