// Langfuse 4 uses NextAuth for its password session, CSRF and callback cookies.
// Session cookies can be split into numbered chunks. Keep those names intact.
function select(r, forLangfuse) {
    const result = [];
    r.rawHeadersIn.forEach(function (header) {
        if (header[0].toLowerCase() !== "cookie") return;
        header[1].split(";").forEach(function (field) {
            const pair = field.trim();
            const equals = pair.indexOf("=");
            if (equals < 1) return;
            const name = pair.slice(0, equals);
            if (/^(?:__Secure-|__Host-)?next-auth\./.test(name) === forLangfuse) {
                result.push(pair);
            }
        });
    });
    return result.join("; ");
}

function juena(r) { return select(r, false); }
function langfuse(r) { return select(r, true); }
export default { juena, langfuse };
