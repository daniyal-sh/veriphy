// Zero-import isolated WebAssembly host for veriphy sandboxed compute kernels.
// Usage: node wasm_host.mjs <wasm_path> <export_fn> [numeric_args...]
// Security: instantiates the WASM module with an EMPTY import object `{}` so the
// guest bytecode has ZERO filesystem, network, process, or host access.

import { readFileSync } from "node:fs";

const [, , wasmPath, fnName, ...rawArgs] = process.argv;
if (!wasmPath || !fnName) {
  console.error("Usage: node wasm_host.mjs <wasm_path> <export_fn> [args...]");
  process.exit(2);
}

const bytes = readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(bytes, {});
const fn = instance.exports[fnName];
if (typeof fn !== "function") {
  console.error(JSON.stringify({ ok: false, error: `Export '${fnName}' is not a function` }));
  process.exit(1);
}

const args = rawArgs.map((s) => Number(s));
const result = fn(...args);
process.stdout.write(JSON.stringify({ ok: true, export: fnName, args, result }) + "\n");
