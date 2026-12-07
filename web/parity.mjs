import { chromium } from "playwright-core";
import { createServer } from "node:http";
import { readFile, writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const bundle = resolve(process.argv[2] ?? "artifacts/feature_study/export");
const assets = new Map([
  ["/", [resolve(repo, "web/parity.html"), "text/html"]],
  ["/preprocessing.mjs", [resolve(repo, "web/preprocessing.mjs"), "text/javascript"]],
  ["/tf.min.js", [resolve(repo, "node_modules/@tensorflow/tfjs/dist/tf.min.js"), "text/javascript"]],
  ["/preprocessing.json", [resolve(bundle, "web/preprocessing.json"), "application/json"]],
  ["/parity_fixtures.json", [resolve(bundle, "parity_fixtures.json"), "application/json"]],
  ["/model.json", [resolve(bundle, "web/model.json"), "application/json"]],
]);
const model = JSON.parse(await readFile(resolve(bundle, "web/model.json"), "utf8"));
for (const shard of model.weightsManifest.flatMap(group => group.paths)) {
  assets.set("/" + shard, [resolve(bundle, "web", shard), "application/octet-stream"]);
}
const server = createServer(async (req, res) => {
  const asset = assets.get(req.url);
  if (!asset) {
    res.writeHead(404).end();
    return;
  }
  try {
    res.writeHead(200, {"Content-Type": asset[1]}).end(await readFile(asset[0]));
  } catch {
    res.writeHead(500).end();
  }
});
await new Promise(resolveListen => server.listen(0, "127.0.0.1", resolveListen));
let browser;
try {
  const channel = process.env.KAZUS8_BROWSER;
  browser = await chromium.launch({channel, headless: true});
  const page = await browser.newPage();
  page.on("pageerror", error => console.error(error));
  await page.goto("http://127.0.0.1:" + server.address().port);
  const result = await page.evaluate(() => window.parity);
  if (result?.error) throw new Error(result.error);
  await writeFile(
    resolve(bundle, "browser_parity.json"),
    JSON.stringify({...result, browser: browser.version(), channel: channel ?? "chromium"}, null, 2)
  );
  console.log(result);
  if (!result.passed) process.exitCode = 1;
} finally {
  await browser?.close();
  server.close();
}
