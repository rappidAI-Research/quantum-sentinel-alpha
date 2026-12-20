// Compile fixture text in memory. Never import fixture modules or emit code.
"use strict";
const fs = require("node:fs");
const ts = require("typescript");
const espree = require("espree");
if (ts.version !== "5.9.3" || espree.version !== "10.4.0") throw Error("wrong compiler version");

const filename = "example.ts";
const options = {strict: true, target: ts.ScriptTarget.ES2022, types: [], noEmit: true,
                 skipLibCheck: true, noResolve: true};
const host = ts.createCompilerHost(options);
const read = host.getSourceFile;
const libraries = new Map();
let source;
host.getSourceFile = (name, ...args) => {
  if (name === filename) return ts.createSourceFile(name, source, options.target, true);
  if (!libraries.has(name)) libraries.set(name, read(name, ...args));
  return libraries.get(name);
};
function diagnostics(text) {
  source = text;
  const program = ts.createProgram([filename], options, host);
  return [...program.getSyntacticDiagnostics(), ...program.getSemanticDiagnostics()]
    .map(d => d.code);
}

// Ignore locations and regroup adjacent declarations, preserving every initializer in order.
function canonical(node) {
  if (Array.isArray(node)) return node.flatMap(item =>
    item?.type === "VariableDeclaration"
      ? item.declarations.map(d => canonical({...item, declarations: [d]}))
      : [canonical(item)]);
  if (node === null || typeof node !== "object") return node;
  return Object.fromEntries(Object.entries(node).filter(([k]) => !["start", "end"].includes(k))
    .map(([k, v]) => [k, canonical(v)]));
}
function tree(text) {
  return JSON.stringify(canonical(espree.parse(text, {ecmaVersion: 2024, sourceType: "module"})));
}
const rows = JSON.parse(fs.readFileSync(0, "utf8"));
const results = rows.map(({lang, rule, before, after}) => {
  if (lang === "typescript") return [diagnostics(before), diagnostics(after)];
  if (lang === "javascript" && ["one-var", "no-extra-parens"].includes(rule))
    return tree(before) === tree(after);
  throw Error("unexpected check");
});
process.stdout.write(JSON.stringify(results));
