import Foundation
import Testing
@testable import FreefallCore

/// "Use my Claude plan": the same trust rule as the ChatGPT plan, and a
/// subscription is told apart from an Anthropic API key login.
@Suite struct ClaudePlanTests {
    @Test func providerIsKeyFreeNotScriptedAndNotTheDefault() {
        let p = BrainLaunch.provider(named: ClaudePlan.providerName)
        #expect(p.vendor == "claude" && p.keyAccount == nil && !p.scripted)
        #expect(p.defaultModel == "haiku")
        #expect(BrainLaunch.spec(provider: p.name, model: "") == "claude:haiku")
        #expect(BrainLaunch.providers[0].name != ClaudePlan.providerName)
        #expect(!BrainLaunch.keyAccounts.contains { $0.contains("CLAUDE") })
        #expect(BrainLaunch.brainKeyAccounts(provider: p.name, liveProvider: "gemini-live:x") ==
                ["GEMINI_API_KEY", "OPENAI_API_KEY"])
        #expect(BrainLaunch.effectiveMode(requested: .background, provider: p.name, driveConsent: false) == .background)
    }

    @Test func findsClaudeInUsualFoldersThenAbsolutePathOnly() {
        let home = "/h"
        #expect(ClaudePlan.find(path: "/usr/bin:/bin", home: home, cwd: "/w",
                                isTrusted: { $0 == "/h/.local/bin/claude" }) == "/h/.local/bin/claude")
        #expect(ClaudePlan.find(path: "/opt/x", home: home, cwd: "/w", isTrusted: { $0 == "/opt/x/claude" }) == "/opt/x/claude")
        #expect(ClaudePlan.find(path: nil, home: home, cwd: "/w", isTrusted: { _ in false }) == nil)
        // Usual install folders win over an earlier PATH folder.
        #expect(ClaudePlan.find(path: "/early", home: home, cwd: "/w",
                                isTrusted: { $0 == "/early/claude" || $0 == "/h/.local/bin/claude" }) == "/h/.local/bin/claude")
        // Relative, empty and current-folder PATH entries are skipped; an explicit path is the only one tried.
        var asked: [String] = []
        for path in [".", "", ":", "./", "bin", "::bin:.", "/w", "/w/"] {
            asked = []
            _ = ClaudePlan.find(path: path, home: "/h", cwd: "/w", isTrusted: { asked.append($0); return false })
            #expect(asked.allSatisfy { $0.hasPrefix("/") && !$0.hasPrefix("/w/") }, "\(path): \(asked)")
        }
        #expect(ClaudePlan.find(path: "/opt/x", home: "/h", explicit: "/custom/claude", cwd: "/w",
                                isTrusted: { $0 == "/opt/x/claude" }) == nil)
        #expect(ClaudePlan.find(path: nil, home: "/h", explicit: "claude", cwd: "/w", isTrusted: { _ in true }) == nil)
        #expect(ClaudePlan.find(path: nil, home: "/h", explicit: "./claude", cwd: "/w", isTrusted: { _ in true }) == nil)
    }

    @Test func statusGetsATrimmedEnvironmentWithClaudeConfigFolderOnly() {
        let env = ["HOME": "/h", "USER": "u", "PATH": ".:/evil", "ANTHROPIC_API_KEY": "sk-ant-x", "OPENAI_API_KEY": "sk-x",
                   "CLAUDE_CODE_OAUTH_TOKEN": "oauth-x", "CLAUDE_CONFIG_DIR": "/h/my-claude", "CODEX_HOME": "/h/codex",
                   "FREEFALL_APP_KEYS": "OPENAI_API_KEY", "LC_ALL": "C", "HTTPS_PROXY": "http://p"]
        let out = ClaudePlan.childEnvironment(env, claude: "/h/.local/bin/claude", home: "/h", isSafeFolder: { $0 != "/h/.bun/bin" })
        #expect(out["ANTHROPIC_API_KEY"] == nil && out["OPENAI_API_KEY"] == nil && out["CLAUDE_CODE_OAUTH_TOKEN"] == nil)
        #expect(out["FREEFALL_APP_KEYS"] == nil && out["CODEX_HOME"] == nil)
        #expect(out["CLAUDE_CONFIG_DIR"] == "/h/my-claude")  // the CLI finds its own login; Freefall never opens it
        #expect(out["LC_ALL"] == "C" && out["HTTPS_PROXY"] == "http://p" && out["HOME"] == "/h")
        let path = (out["PATH"] ?? "").split(separator: ":").map(String.init)
        #expect(path.first == "/h/.local/bin" && path.allSatisfy { $0.hasPrefix("/") })
        #expect(!path.contains("/evil") && !path.contains("/h/.bun/bin"))
    }

    @Test func authStatusBecomesACategoryNeverRawOutput() {
        #expect(ClaudePlan.classify(exitCode: 0, output: "{\"loggedIn\": true, \"authMethod\": \"claude.ai\", \"subscriptionType\": \"pro\", \"email\": \"person@example.test\"}") == .claude)
        #expect(ClaudePlan.classify(exitCode: 0, output: "{\"loggedIn\": true, \"subscriptionType\": \"max\"}") == .claude)
        #expect(ClaudePlan.classify(exitCode: 0, output: "warning\n{\"loggedIn\": true, \"authMethod\": \"apiKey\"}\n") == .apiKey)
        #expect(ClaudePlan.classify(exitCode: 0, output: "{\"loggedIn\": false, \"authMethod\": \"none\"}") == .signedOut)
        #expect(ClaudePlan.classify(exitCode: 0, output: "{\"loggedIn\": true}") == .unknown)  // cannot tell plan from key
        #expect(ClaudePlan.classify(exitCode: 0, output: "not json") == .unknown)
        #expect(ClaudePlan.classify(exitCode: 1, output: "{\"loggedIn\": true, \"authMethod\": \"claude.ai\"}") == .signedOut)
        #expect(ClaudePlan.SignIn.claude.usable && !ClaudePlan.SignIn.apiKey.usable && !ClaudePlan.SignIn.missing.usable)
        #expect(ClaudePlan.SignIn.signedOut.canSignIn && ClaudePlan.SignIn.apiKey.canSignIn && !ClaudePlan.SignIn.claude.canSignIn)
        for s in [ClaudePlan.SignIn.unchecked, .missing, .claude, .apiKey, .signedOut, .unknown] {
            #expect(!s.summary.isEmpty && !s.summary.contains("person@") && !s.summary.contains("sk-"))
        }
        #expect(ClaudePlan.explainer.contains("never reads your Claude sign-in"))
        #expect(ClaudePlan.signInHint.contains("claude auth login"))
    }
}
