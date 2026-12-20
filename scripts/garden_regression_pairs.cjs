// Parse pinned fixtures as data. Never load upstream test modules.
"use strict";
const fs = require("node:fs");
const ts = require("typescript");
const postcss = require("postcss");
const { Linter } = require("eslint");
const lint = new Linter({configType: "eslintrc"});
const versions = {
  typescript: "5.9.3", eslint: "9.39.5", postcss: "8.5.23",
  "@typescript-eslint/eslint-plugin": "8.70.0", "@typescript-eslint/parser": "8.70.0",
  "eslint-plugin-react": "7.37.5",
};
for (const [name, version] of Object.entries(versions)) {
  if (require(name + "/package.json").version !== version) throw Error("version mismatch: " + name);
}
lint.defineParser("ts", require("@typescript-eslint/parser"));
for (const [prefix, plugin] of [["ts", require("@typescript-eslint/eslint-plugin")],
                                ["react", require("eslint-plugin-react")]]) {
  for (const [name, rule] of Object.entries(plugin.rules)) lint.defineRule(prefix + "/" + name, rule);
}

function literal(node) {
  if (ts.isStringLiteralLike(node)) return node.text;
  if (ts.isNumericLiteral(node)) return Number(node.text);
  if (node.kind === ts.SyntaxKind.TrueKeyword) return true;
  if (node.kind === ts.SyntaxKind.FalseKeyword) return false;
  if (ts.isArrayLiteralExpression(node)) return node.elements.map(literal);
  if (ts.isObjectLiteralExpression(node)) {
    return Object.fromEntries(node.properties.map(p => {
      if (!ts.isPropertyAssignment(p) || p.name.text == null ||
          ["__proto__", "constructor", "prototype"].includes(p.name.text)) throw Error();
      return [p.name.text, literal(p.initializer)];
    }));
  }
  throw Error("not a literal");
}

function pairs(path, lang, name) {
  const tree = ts.createSourceFile(path, fs.readFileSync(path, "utf8"), ts.ScriptTarget.Latest, true);
  if (tree.parseDiagnostics.length) throw Error("cannot parse " + path);
  const rows = [];
  function visit(node) {
    if (ts.isObjectLiteralExpression(node)) {
      const props = new Map(node.properties.map(p => [p.name?.text, p.initializer]));
      const field = lang === "css" ? "fixed" : "output";
      if (props.has("code") && props.has(field)) {
        const line = tree.getLineAndCharacterOfPosition(node.getStart(tree)).line + 1;
        try {
          const before = literal(props.get("code")), after = literal(props.get(field));
          if (typeof before !== "string" || typeof after !== "string" ||
              !props.has(lang === "css" ? "message" : "errors")) throw Error();
          let diagnostic = name, options = [];
          if (lang === "css") {
            postcss.parse(before);
            postcss.parse(after);
            const test = node.parent.parent.parent;
            options = literal(test.properties.find(p => p.name?.text === "config").initializer);
          } else {
            const id = (lang === "typescript" ? "ts/" : lang === "jsx" ? "react/" : "") + name;
            if (props.has("options")) options = literal(props.get("options"));
            if (!Array.isArray(options)) throw Error();
            const config = {
              parserOptions: {ecmaVersion: 2024, sourceType: "module", ecmaFeatures: {jsx: lang === "jsx"}},
              settings: {react: {version: "18.3.1"}}, rules: {[id]: ["error", ...options]}
            };
            if (lang === "typescript") config.parser = "ts";
            const filename = lang === "typescript" ? "example.ts" : lang === "jsx" ? "example.jsx" : "example.js";
            const findings = lint.verify(before, config, filename);
            if (!findings.length || findings.some(m => m.ruleId !== id || m.fatal)) throw Error();
            const actual = lint.verifyAndFix(before, config, {filename});
            if (!actual.fixed || actual.output !== after || actual.messages.length ||
                lint.verify(after, config, filename).length) throw Error();
            diagnostic = findings[0].message;
          }
          rows.push({before, after, line, diagnostic, options});
        } catch {
          // Skip dynamic expressions, unsupported configurations and failed replays.
        }
      }
    }
    ts.forEachChild(node, visit);
  }
  visit(tree);
  return rows;
}
// Compare the actual Stylelint fix with the literal expected output and lint that output.
async function replayCss(rows) {
  const stylelint = require("stylelint");
  if (require("stylelint/package.json").version !== "16.20.0") throw Error("wrong Stylelint");
  const results = [];
  for (const {rule, options, before, after} of rows) {
    const config = {rules: {[rule]: options}};
    const fixed = await stylelint.lint({config, code: before, fix: true});
    const clean = await stylelint.lint({config, code: after});
    results.push(fixed.code === after && clean.results[0].warnings.length === 0 &&
                 clean.results[0].invalidOptionWarnings.length === 0);
  }
  process.stdout.write(JSON.stringify(results));
}

const request = JSON.parse(fs.readFileSync(0, "utf8"));
if (process.argv[2] === "--css") {
  replayCss(request).catch(error => { console.error(error); process.exitCode = 1; });
} else {
  for (const [path, lang, rule] of request) {
    process.stdout.write(JSON.stringify([path, pairs(path, lang, rule)]) + "\n");
  }
}
