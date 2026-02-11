import { defineWorkersConfig } from "@cloudflare/vitest-pool-workers/config";

export default defineWorkersConfig({
  test: {
    coverage: {
      provider: "istanbul",
      include: ["src/**/*.ts"],
      thresholds: {
        statements: 90,
        branches: 90,
        functions: 90,
        lines: 90,
      },
    },
    poolOptions: {
      workers: {
        singleWorker: true,
        wrangler: { configPath: "./wrangler.test.jsonc" },
        miniflare: {
          kvNamespaces: ["SUMMARY_KV"],
        },
      },
    },
  },
});
