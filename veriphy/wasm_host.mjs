// Zero-import isolated WebAssembly host for veriphy sandboxed compute kernels.
//
// Modes:
//   1. Legacy scalar mode:
//        node wasm_host.mjs <wasm_path> <export_fn> [numeric_args...]
//   2. Linear-memory array + fuel-metered JSON stdin mode:
//        node wasm_host.mjs --json
//      stdin JSON:
//        {
//          "wasm_path": "...",
//          "export_fn": "sum_squares_f64",
//          "memory_export": "memory",
//          "input_f64": [1.0, 2.0, 3.0],
//          "ptr": 0,
//          "fuel_cap": 10000,
//          "read_output_len": 3,
//          "extra_args": []
//        }
//
// Security: instantiates the WASM module with an EMPTY import object `{}` so the
// guest bytecode has ZERO filesystem, network, process, or host access.

import { readFileSync } from "node:fs";

async function runJsonMode() {
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(chunk);
  }
  const req = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  const bytes = readFileSync(req.wasm_path);
  const { instance } = await WebAssembly.instantiate(bytes, {});

  const fnName = req.export_fn;
  const fn = instance.exports[fnName];
  if (typeof fn !== "function") {
    process.stderr.write(JSON.stringify({ ok: false, error: `Export '${fnName}' is not a function` }) + "\n");
    process.exit(1);
  }

  const memName = req.memory_export || "memory";
  const mem = instance.exports[memName];
  if (!(mem instanceof WebAssembly.Memory)) {
    process.stderr.write(JSON.stringify({ ok: false, error: `Export '${memName}' is not WebAssembly.Memory` }) + "\n");
    process.exit(1);
  }

  const input = Array.isArray(req.input_f64) ? req.input_f64 : [];
  const ptr = Number(req.ptr || 0);
  const fuelCap = Number(req.fuel_cap ?? 100000);
  const byteLen = input.length * 8;
  if (ptr < 0 || ptr % 8 !== 0 || ptr + byteLen > mem.buffer.byteLength) {
    process.stderr.write(
      JSON.stringify({ ok: false, error: `Linear memory bounds check failed (ptr=${ptr}, bytes=${byteLen}, cap=${mem.buffer.byteLength})` }) + "\n"
    );
    process.exit(1);
  }

  const viewIn = new Float64Array(mem.buffer, ptr, input.length);
  for (let i = 0; i < input.length; i++) {
    viewIn[i] = Number(input[i]);
  }

  const extraArgs = Array.isArray(req.extra_args) ? req.extra_args.map(Number) : [];
  const rawResult = fn(ptr, input.length, fuelCap, ...extraArgs);

  let fuelExceeded = false;
  if (instance.exports.fuel_exceeded && typeof instance.exports.fuel_exceeded.value === "number") {
    fuelExceeded = instance.exports.fuel_exceeded.value !== 0;
  }

  if (fuelExceeded || Number.isNaN(rawResult)) {
    process.stdout.write(
      JSON.stringify({
        ok: false,
        fuel_exceeded: fuelExceeded,
        error: fuelExceeded
          ? `WASM guest exceeded deterministic fuel cap (${fuelCap} steps)`
          : "WASM guest returned NaN",
      }) + "\n"
    );
    process.exit(3);
  }

  const outLen = Number(req.read_output_len || 0);
  let outputF64 = null;
  if (outLen > 0) {
    if (ptr + outLen * 8 > mem.buffer.byteLength) {
      process.stderr.write(JSON.stringify({ ok: false, error: "Output slice exceeds WASM linear memory" }) + "\n");
      process.exit(1);
    }
    outputF64 = Array.from(new Float64Array(mem.buffer, ptr, outLen));
  }

  process.stdout.write(
    JSON.stringify({
      ok: true,
      export: fnName,
      result: rawResult,
      fuel_cap: fuelCap,
      fuel_exceeded: false,
      memory_bytes: mem.buffer.byteLength,
      output_f64: outputF64,
    }) + "\n"
  );
}

if (process.argv[2] === "--json") {
  await runJsonMode();
} else {
  const [, , wasmPath, fnName, ...rawArgs] = process.argv;
  if (!wasmPath || !fnName) {
    console.error("Usage: node wasm_host.mjs <wasm_path> <export_fn> [args...] | --json");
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
}
