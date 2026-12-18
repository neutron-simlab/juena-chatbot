// Production Langfuse's 30-day retention (deploy/langfuse/LANGFUSE.md, "Retention").
// Runs daily inside the langfuse-web container, which holds the project's keys
// and ClickHouse's credentials: `sudo ./juena prod langfuse-prune [--dry-run]`.
const days = Number(process.env.PRUNE_DAYS);
const dryRun = process.env.PRUNE_DRY_RUN === "true";
const basic = (user, password) => `Basic ${Buffer.from(`${user}:${password}`).toString("base64")}`;
const apiAuth = basic(process.env.LANGFUSE_INIT_PROJECT_PUBLIC_KEY, process.env.LANGFUSE_INIT_PROJECT_SECRET_KEY);
const sqlAuth = basic(process.env.CLICKHOUSE_USER, process.env.CLICKHOUSE_PASSWORD);

async function call(method, path, body) {
    const response = await fetch(`http://127.0.0.1:3000/api/public${path}`, {
        method, body: body && JSON.stringify(body),
        headers: { Authorization: apiAuth, "Content-Type": "application/json" },
    });
    if (!response.ok) throw new Error(`${method} ${path.split("?")[0]} answered ${response.status}`);
    return response.json();
}

async function sql(query) {
    const response = await fetch(process.env.CLICKHOUSE_URL, { method: "POST", body: query, headers: { Authorization: sqlAuth } });
    const text = await response.text();
    if (!response.ok) throw new Error(`ClickHouse answered ${response.status} to ${query.split(" ").slice(0, 3).join(" ")}`);
    return text.split("\n").filter(Boolean);
}

// The distinct values `pick` takes from every page of a cursor-paged list,
// skipping items it returns nothing for.
async function collect(path, filter, limit, pick) {
    const found = new Set();
    let cursor;
    do {
        const query = new URLSearchParams({ ...filter, limit: String(limit) });
        if (cursor) query.set("cursor", cursor);
        const page = await call("GET", `${path}?${query}`);
        for (const item of page.data) {
            const value = pick(item);
            if (value !== undefined) found.add(value);
        }
        cursor = page.meta?.cursor;
    } while (cursor);
    return [...found];
}

// Log tables clickhouse/system-logs.xml switches off. An earlier configuration
// may have left them, also as numbered rotations such as query_log_0. The
// active query_log stays: Langfuse reads it, and it expires itself.
const RETIRED_LOGS = [
    "query_thread_log", "query_views_log", "query_metric_log", "part_log", "trace_log", "text_log",
    "metric_log", "latency_log", "error_log", "crash_log", "asynchronous_metric_log",
    "asynchronous_insert_log", "background_schedule_pool_log", "processors_profile_log",
    "opentelemetry_span_log", "instrumentation_trace_log", "iceberg_metadata_log",
    "delta_lake_metadata_log", "backup_log", "s3queue_log", "blob_storage_log",
    "aggregated_zookeeper_log", "zookeeper_connection_log",
];
const retired = new RegExp(`^(query_log_[0-9]+|(${RETIRED_LOGS.join("|")})(_[0-9]+)?)$`);

// Traces that started before `cutoff`, and old scores on none of them.
async function due(cutoff) {
    // A trace goes as a whole, later parts and its scores included.
    const traces = await collect("/v2/observations", { toStartTime: cutoff, fields: "core" }, 1000,
        (observation) => observation.traceId);
    const deleting = new Set(traces);
    // Scores on a chat only, or on a trace that never arrived. Langfuse
    // deletes these one at a time, about 2 minutes each.
    const scores = await collect("/v3/scores", { toTimestamp: cutoff, fields: "core,subject" }, 100,
        (score) => (score.subject?.kind === "trace" && deleting.has(score.subject.id) ? undefined : score.id));
    return { traces, scores };
}

try {
    if (!Number.isInteger(days) || days < 1) throw new Error("PRUNE_DAYS must be a positive whole number");
    // Fixed for the whole run, so every page asks about the same data.
    const cutoff = new Date(Date.now() - days * 86_400_000).toISOString();
    const before = `parseDateTime64BestEffort('${cutoff}', 3)`;
    // The previous daily run already asked Langfuse to delete what is older
    // than this; anything still readable means deletion is falling behind.
    const previous = new Date(Date.parse(cutoff) - 86_400_000).toISOString();
    const overdue = await due(previous);
    if (overdue.traces.length || overdue.scores.length)
        console.log(`WARNING prune.overdue traces=${overdue.traces.length} scores=${overdue.scores.length} before=${previous}`);

    const logTables = (await sql("SELECT name FROM system.tables WHERE database = 'system' AND engine LIKE '%MergeTree'"))
        .filter((name) => retired.test(name));
    // Langfuse's deletes only mask rows; rewriting the parts removes the text
    // from disk. So what the previous run deleted leaves the disk in this one.
    const masked = await sql("SELECT DISTINCT table FROM system.parts WHERE database = currentDatabase() AND active AND has_lightweight_delete");
    const { traces, scores } = await due(cutoff);

    if (!dryRun) {
        for (const name of logTables) await sql(`DROP TABLE system.\`${name}\``);
        for (const table of masked) await sql(`ALTER TABLE \`${table}\` APPLY DELETED MASK`);
        // IDs only: the raw-file index and the accounting rows.
        await sql(`ALTER TABLE blob_storage_file_log DELETE WHERE created_at < ${before}`);
        await sql(`ALTER TABLE billable_events DELETE WHERE ingested_at < ${before}`);
        for (const id of scores) await call("DELETE", `/scores/${encodeURIComponent(id)}`);
        for (let start = 0; start < traces.length; start += 1000)
            await call("DELETE", "/traces", { traceIds: traces.slice(start, start + 1000) });
    }
    // Langfuse deletes asynchronously: these are requests, not yet results.
    console.log(`prune.${dryRun ? "dry_run" : "submitted"} traces=${traces.length} scores=${scores.length}`
        + ` masked_tables=${masked.length} log_tables=${logTables.length} cutoff=${cutoff}`);
} catch (error) {
    console.log(`ERROR prune.failed ${error.message}`);
    process.exit(1);
}
