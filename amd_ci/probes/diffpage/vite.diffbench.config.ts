import path from "node:path";
import { mergeConfig } from "vite";
import base from "./vite.config.ts";
const config = typeof base === "function" ? (base as any)({ mode: "production", command: "build" }) : base;
export default mergeConfig(config as any, {
  build: { outDir: process.env.DIFFBENCH_OUT, emptyOutDir: true, rollupOptions: { input: path.resolve(__dirname, "smoke-diffbench.html") } },
});
