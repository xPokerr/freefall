import Foundation
import FreefallClient
import FreefallCore
import SwiftUI

/// "Use my Claude plan" for Settings and onboarding. Off by default: it is on
/// only while the provider is Claude plan, which the user picks. Sign-in is
/// the CLI's own `claude auth login`, run by the user in Terminal; the app
/// only reads `claude auth status` and never sees or stores a token.
extension AppState {
    var useClaudePlan: Bool { provider == ClaudePlan.providerName }

    func setUseClaudePlan(_ on: Bool) {
        guard on != useClaudePlan else { return }
        if on && !claudeSignIn.usable { return }
        if on {
            defaults.set(provider, forKey: "providerBeforeClaude")
            defaults.set(model, forKey: "modelBeforeClaude")
            provider = ClaudePlan.providerName
            model = BrainLaunch.provider(named: provider).defaultModel
        } else {
            let before = defaults.string(forKey: "providerBeforeClaude")
            provider = ModelChoice.providerAfterClaudeOff(previous: before)
            model = (provider == before ? defaults.string(forKey: "modelBeforeClaude") : nil)
                ?? ModelChoice.preselectedModel(provider: provider)
        }
        brainSettingsChanged()
    }

    /// Look for the Claude Code CLI and ask it whether it is signed in with a
    /// subscription. Runs only `claude auth status`; its output becomes a
    /// category and is dropped. Claude's own credential files are never opened.
    func checkClaudePlan(then done: (() -> Void)? = nil) {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let result = Self.claudeLoginStatus()
            DispatchQueue.main.async {
                self?.claudeSignIn = result
                done?()
            }
        }
    }

    /// The trusted `claude` on this Mac and the trimmed environment it runs
    /// with (no keys, trusted PATH folders only); nil when it is not installed.
    static func claudeLaunch() -> (claude: String, env: [String: String], home: String)? {
        let env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let nvm = (try? FileManager.default.contentsOfDirectory(atPath: home + "/.nvm/versions/node"))?
            .map { "\(home)/.nvm/versions/node/\($0)/bin" } ?? []
        guard let claude = ClaudePlan.find(path: env["PATH"], home: home, explicit: env["FREEFALL_CLAUDE_BIN"],
                                           nvmBins: nvm, isTrusted: { ChatGPTPlan.trustedExecutable($0) }) else { return nil }
        return (claude, ClaudePlan.childEnvironment(env, claude: claude, home: home, nvmBins: nvm), home)
    }

    private static func claudeLoginStatus() -> ClaudePlan.SignIn {
        guard let launch = claudeLaunch() else { return .missing }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: launch.claude)
        p.arguments = ["auth", "status"]
        p.environment = launch.env  // trimmed: no keys, trusted PATH folders only
        p.currentDirectoryURL = URL(fileURLWithPath: launch.home)
        let out = Pipe()
        p.standardOutput = out
        p.standardError = out
        p.standardInput = FileHandle.nullDevice
        do { try p.run() } catch { return .unknown }
        let deadline = Date().addingTimeInterval(10)
        while p.isRunning && Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
        if p.isRunning { AppState.stop(p); return .unknown }
        let text = String(decoding: out.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        return ClaudePlan.classify(exitCode: p.terminationStatus, output: text)
    }
}

/// The option row: toggle, one-line explanation, detected state. No sign-in
/// button: the user runs `claude auth login` in Terminal, the CLI's own login.
struct ClaudePlanRow: View {
    @ObservedObject var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle(isOn: Binding(get: { state.useClaudePlan }, set: { state.setUseClaudePlan($0) })) {
                Text("Use my Claude plan")
            }
            .disabled(!state.useClaudePlan && !state.claudeSignIn.usable)
            .accessibilityHint(ClaudePlan.explainer)
            Text(ClaudePlan.explainer).font(T.callout).foregroundStyle(P.ink2)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 6) {
                Image(systemName: state.claudeSignIn.usable ? "checkmark.circle.fill" : "info.circle")
                    .foregroundStyle(state.claudeSignIn.usable ? P.landed : P.ink3).font(.system(size: 11))
                Text(state.claudeSignIn.summary).font(T.caption).foregroundStyle(P.ink3)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Check again") { state.checkClaudePlan() }.buttonStyle(LinkButton())
            }
            if state.claudeSignIn.canSignIn {
                Text(ClaudePlan.signInHint).font(T.caption).foregroundStyle(P.ink3)
                    .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            }
        }
        .onAppear { if state.claudeSignIn == .unchecked { state.checkClaudePlan() } }
    }
}
