// Delete the production project's traces that started more than PRUNE_DAYS
// days ago (deploy/LANGFUSE.md, "Retention"). Runs inside the langfuse-web
// container, which holds the project's keys: `sudo ./juena prod langfuse-prune`.
// A trace that started before the cutoff goes as a whole, later parts included.
const days = Number(process.env.PRUNE_DAYS);
const dryRun = process.env.PRUNE_DRY_RUN === "true";
const base = "http://127.0.0.1:3000/api/public";
const keys = `${process.env.LANGFUSE_INIT_PROJECT_PUBLIC_KEY}:${process.env.LANGFUSE_INIT_PROJECT_SECRET_KEY}`;
const headers = {
    Authorization: `Basic ${Buffer.from(keys).toString("base64")}`,
    "Content-Type": "application/json",
};

async function call(method, path, body) {
    const response = await fetch(base + path, { method, headers, body: body && JSON.stringify(body) });
    if (!response.ok) throw new Error(`${method} ${path.split("?")[0]} answered ${response.status}`);
    return response.json();
}

try {
    if (!Number.isInteger(days) || days < 1) throw new Error("PRUNE_DAYS must be a positive whole number");
    // Fixed for the whole run, so every page asks about the same traces.
    const cutoff = new Date(Date.now() - days * 86_400_000).toISOString();
    const traceIds = new Set();
    let cursor;
    do {
        const query = new URLSearchParams({ toStartTime: cutoff, fields: "core", limit: "1000" });
        if (cursor) query.set("cursor", cursor);
        const page = await call("GET", `/v2/observations?${query}`);
        for (const observation of page.data) traceIds.add(observation.traceId);
        cursor = page.meta?.cursor;
    } while (cursor);

    const ids = [...traceIds];
    if (!dryRun) {
        for (let start = 0; start < ids.length; start += 1000) {
            await call("DELETE", "/traces", { traceIds: ids.slice(start, start + 1000) });
        }
    }
    console.log(`prune.${dryRun ? "dry_run" : "completed"} traces=${ids.length} cutoff=${cutoff}`);
} catch (error) {
    console.log(`ERROR prune.failed ${error.message}`);
    process.exit(1);
}
