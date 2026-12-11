#!/usr/bin/env node
"use strict";

const { spawnSync } = require("node:child_process");

const args = process.argv.slice(2);
const binName = process.platform === "win32" ? "forkdpo.exe" : "forkdpo";

function runBinary(cmd) {
  const res = spawnSync(cmd, args, { stdio: "inherit" });
  if (res.error) return null;
  return res.status ?? 0;
}

const directStatus = runBinary(binName);
if (directStatus !== null) {
  process.exit(directStatus);
}

console.log("forkdpo by Aadrit — Counterfactual Replay & DPO Optimization");
console.log("Rust binary `forkdpo` not found on PATH.");
console.log("Install CLI with:");
console.log("  cargo install --git https://github.com/Aadrit555/forkdpo --locked forkdpo-cli");
process.exit(1);
