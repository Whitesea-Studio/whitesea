// include/whitesea/log.hpp: the line each level renders. The writes themselves are one call each to stderr.
#include "whitesea/log.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void is(const std::string& got, const std::string& want, const char* what) {
    const bool ok = got == want;
    std::printf("log %-52s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) {
        std::printf("   got  %s\n   want %s\n", got.c_str(), want.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    using whitesea::log::Level;
    using whitesea::log::render;
    is(render(Level::info, "whitesea generate", "session is up (engine %s)", "1.2"),
       "whitesea generate: session is up (engine 1.2)\n", "info keeps the tag and has no marker");
    is(render(Level::warning, "whitesea serve", "RAM %d MiB low", 512), "whitesea serve: warning: RAM 512 MiB low\n",
       "warning marker after the tag");
    is(render(Level::error, "whitesea generate", "cannot open %s", "x.whitesea"),
       "whitesea generate: error: cannot open x.whitesea\n", "error marker after the tag");
    is(render(Level::error, "whitesea", "kernel: %s", "bad"), "whitesea: error: kernel: bad\n", "a line of no area");
    is(render(Level::warning, "whitesea-bench", "NVML is unavailable"), "whitesea-bench: warning: NVML is unavailable\n",
       "a tool's own tag");
    is(render(Level::info, "whitesea load", "plan %s%s %llu", "copy ", "cuda1", 4096ull),
       "whitesea load: plan copy cuda1 4096\n", "a parsed progress line is unchanged");
    is(render(Level::info, "whitesea serve", "%.0f%% of %lld", 12.0, 7ll), "whitesea serve: 12% of 7\n", "percent signs");
    is(render(Level::info, "whitesea", "%s", ""), "whitesea: \n", "an empty message");
    const std::string longer(1500, 'x');
    is(render(Level::error, "whitesea generate", "%s", longer.c_str()), "whitesea generate: error: " + longer + "\n",
       "a message longer than the first buffer");
    is(render(Level::info, "whitesea serve", "two\nlines"), "whitesea serve: two\nlines\n", "an inner newline is kept");
    is(whitesea::log::line(Level::warning, "whitesea mtp", "text"), "whitesea mtp: warning: text", "line() has no newline");

    // parse() reads back what render() wrote, and the older forms
    const auto parsed = [](const std::string& l) {
        whitesea::log::Parsed p;
        if (!whitesea::log::parse(l, p)) return std::string("not a log line");
        return std::string(p.level == Level::error ? "error" : p.level == Level::warning ? "warning" : "info") + "|" +
               p.tag + "|" + p.text;
    };
    is(parsed("whitesea generate: error: no GPU"), "error|whitesea generate|no GPU", "parse: error");
    is(parsed("whitesea serve: warning: low RAM"), "warning|whitesea serve|low RAM", "parse: warning");
    is(parsed("whitesea load: cuda0 1 2"), "info|whitesea load|cuda0 1 2", "parse: info");
    is(parsed("whitesea: error: kernel: bad"), "error|whitesea|kernel: bad", "parse: no area");
    is(parsed("whitesea-bench: warning: NVML"), "warning|whitesea-bench|NVML", "parse: a tool's tag");
    is(parsed("whitesea error: old form"), "error|whitesea|old form", "parse: older error form");
    is(parsed("whitesea warning: old form"), "warning|whitesea|old form", "parse: older warning form");
    is(parsed("whitesea serve: no error here"), "info|whitesea serve|no error here", "parse: the word error is no marker");
    is(parsed("CUDA error: out of memory"), "not a log line", "parse: a line of another writer");
    is(parsed("whitesea (ms/window): x"), "not a log line", "parse: odd characters in the tag");
    return failures == 0 ? 0 : 1;
}
