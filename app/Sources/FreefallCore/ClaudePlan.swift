import Foundation

/// "Use my Claude plan": the brain plans through the Claude Code CLI the user
/// installed and signed in with (`claude auth login`). Pure logic here, so it
/// is testable: where to look for `claude`, and how to read `claude auth status`.
///
/// Freefall never installs or downloads Claude Code, never runs its login for
/// it, and never opens its credential files: the CLI keeps its own sign-in.
/// The status output is reduced to a category and thrown away (it can hold an
/// email address or plan details).
public enum ClaudePlan {
    /// The name in the provider list (BrainLaunch.providers) and in UserDefaults.
    public static let providerName = "Claude plan"

    /// The one line shown next to the option.
    public static let explainer =
        "Plans with your Claude subscription through the Claude Code CLI you signed in with. No API key; Freefall only runs the CLI and never reads your Claude sign-in."

    /// What the user runs in Terminal when Claude Code is installed but not
    /// signed in with a subscription. Freefall never types it for them.
    public static let signInHint = "Run `claude auth login` in Terminal and choose your Claude subscription."

    public enum SignIn: Equatable, Sendable {
        case unchecked, missing, claude, apiKey, signedOut, unknown

        /// One plain sentence for Settings and onboarding.
        public var summary: String {
            switch self {
            case .unchecked: return "Checking for the Claude Code CLI"
            case .missing: return "Claude Code CLI not found. Install it, then run claude auth login in Terminal."
            case .claude: return "Claude Code CLI found, signed in with a Claude subscription."
            case .apiKey:
                return "Claude Code is signed in with an Anthropic API key, not a Claude subscription. Run claude auth login and choose your Claude plan."
            case .signedOut: return "Claude Code CLI found but not signed in. Run claude auth login in Terminal to use your Claude plan."
            case .unknown: return "Claude Code CLI found; could not tell if it is signed in with a subscription."
            }
        }

        /// The option can be turned on only with a Claude subscription sign-in.
        public var usable: Bool { self == .claude }

        /// The user can fix it by signing in with the CLI's own command.
        public var canSignIn: Bool { [.signedOut, .apiKey, .unknown].contains(self) }
    }

    /// The absolute path of the first trusted `claude`: usual install folders
    /// only (PATH is ignored), or an explicit choice (FREEFALL_CLAUDE_BIN) that
    /// must be absolute and trusted. Same usual folders and trust rule as `ChatGPTPlan.find`.
    public static func find(path: String?, home: String, explicit: String? = nil, nvmBins: [String] = [],
                            cwd: String? = FileManager.default.currentDirectoryPath,
                            isTrusted: (String) -> Bool) -> String? {
        ChatGPTPlan.findExecutable("claude", path: nil, home: home, explicit: explicit, nvmBins: nvmBins,
                                   cwd: cwd, isTrusted: isTrusted)
    }

    /// "Claude plan" is selectable only with a subscription sign-in, unless
    /// it is already selected (so the user can still turn it off).
    public static func selectable(provider name: String, selected: String, signIn: SignIn) -> Bool {
        name != providerName || name == selected || signIn.usable
    }

    /// The environment `claude auth status` gets: no keys, PATH of trusted
    /// folders only, and CLAUDE_CONFIG_DIR when the user set it (a folder
    /// name for the CLI's own state, never read by Freefall).
    public static func childEnvironment(_ env: [String: String], claude: String, home: String,
                                        nvmBins: [String] = [],
                                        isSafeFolder: (String) -> Bool = { ChatGPTPlan.safeItem($0) }) -> [String: String] {
        var out = ChatGPTPlan.childEnvironment(env, codex: claude, home: home, nvmBins: nvmBins,
                                               isSafeFolder: isSafeFolder)
        out.removeValue(forKey: "CODEX_HOME")
        if let config = env["CLAUDE_CONFIG_DIR"] { out["CLAUDE_CONFIG_DIR"] = config }
        return out
    }

    /// `claude auth status` JSON -> a category. Only the login boolean and the
    /// method/subscription names are read; the text itself is never kept.
    /// Kept in step with `classify_auth` in src/freefall/providers/claude.py.
    public static func classify(exitCode: Int32, output: String) -> SignIn {
        guard exitCode == 0 else { return .signedOut }
        guard let start = output.firstIndex(of: "{"), let end = output.lastIndex(of: "}"), start < end,
              let data = String(output[start...end]).data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let loggedIn = obj["loggedIn"] as? Bool
        else { return .unknown }
        guard loggedIn else { return .signedOut }
        let method = (obj["authMethod"] as? String ?? "").lowercased()
        let subscription = (obj["subscriptionType"] as? String ?? "").lowercased()
        let planTier = obj["planTier"] as? String ?? ""
        if method.contains("api") || method.contains("console") { return .apiKey }
        if ["claude.ai", "claudeai", "oauth"].contains(method) || (!subscription.isEmpty && subscription != "none")
            || !planTier.isEmpty {
            return .claude
        }
        return .unknown
    }
}
