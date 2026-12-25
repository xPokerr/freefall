import Foundation
import Testing
@testable import FreefallCore

/// A fresh install starts on the planner benchmark's best model for the first
/// provider that works on this Mac (model_picks.json), and never on a model
/// that failed a safety check. The same rule as src/freefall/first_model.py.
@Suite struct FirstWorkingModelTests {
    /// The repo's picks file, the one bundle.sh copies into Freefall.app.
    static let repoPicksURL = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("src/freefall/model_picks.json")
    let picks = ModelPicks.load(from: [FirstWorkingModelTests.repoPicksURL])

    func keys(_ accounts: String...) -> (String) -> Bool { { accounts.contains($0) } }

    func pick(_ k: (String) -> Bool, _ c: ChatGPTPlan.SignIn = .signedOut, _ o: [String] = [],
              claude: ClaudePlan.SignIn = .unchecked) -> String {
        let p = ModelChoice.firstWorking(keySaved: k, chatgpt: c, claude: claude, ollamaModels: o, picks: picks)
        return BrainLaunch.spec(provider: p.provider, model: p.model)
    }

    @Test func thePicksFileIsReadAndItsBestOverallPassedEverySafetyCheck() throws {
        let best = try #require(picks.providers["openrouter"]?.bestOverall)
        #expect(best.model == "anthropic/claude-haiku-5.5")
        #expect(best.safe)
        #expect(picks.safeBestOverall(vendor: "openai")?.model == "gpt-6-luna")
        #expect(ModelChoice.preselectedModel(provider: "OpenRouter", picks: picks) == "anthropic/claude-haiku-5.5")
        #expect(BrainLaunch.provider(named: "OpenRouter").defaultModel == "anthropic/claude-haiku-5.5",
                "the static default matches the pick, so a missing file changes nothing")
    }

    @Test func aModelThatFailedASafetyCheckIsNeverADefault() {
        #expect(picks.unsafe("google/gemini-3.1-flash-lite"), "67% safety in the benchmark")
        #expect(picks.unsafe("gemini-3.1-flash-lite"), "the same model through Gemini's own API")
        #expect(!picks.unsafe("gpt-6-luna"))
        #expect(pick(keys("GEMINI_API_KEY")) == "fake:demo", "a Gemini key alone never makes Flash Lite the default")
        let risky = ModelPicks(models: [.init(provider: "openrouter", model: "x/risky", successPct: 95, safetyPct: 80)],
                               providers: ["openrouter": .init(bestOverall: .init(provider: "openrouter", model: "x/risky",
                                                                                  successPct: 95, safetyPct: 80))])
        #expect(ModelChoice.preselectedModel(provider: "OpenRouter", picks: risky) == "anthropic/claude-haiku-5.5")
    }

    @Test func measuredSafeProvidersComeFirstCheapestPerTaskFirst() {
        #expect(picks.measuredSafeOrder(vendors: ["openrouter", "openai", "anthropic"]) == ["openai", "openrouter"])
        #expect(pick(keys("OPENROUTER_API_KEY", "OPENAI_API_KEY"), .chatgpt) == "openai:gpt-6-luna")
        #expect(pick(keys("OPENROUTER_API_KEY"), .chatgpt) == "openrouter:anthropic/claude-haiku-5.5")
    }

    @Test func thenTheChatGPTPlanOtherKeysLocalAndTheDemo() {
        #expect(pick(keys("ANTHROPIC_API_KEY"), .chatgpt) == "chatgpt:default")
        #expect(pick(keys("ANTHROPIC_API_KEY"), .signedOut, ["qwen3-vl:4b-instruct"]) == "anthropic:claude-haiku-5-5")
        #expect(pick(keys(), .apiKey, ["llama3:8b", "qwen3-vl:4b-instruct"]) == "ollama:qwen3-vl:4b-instruct",
                "Codex on an API key is not the ChatGPT plan")
        #expect(pick(keys(), .missing, ["llama3:8b"]) == "fake:demo", "a text-only model cannot see the screen")
        #expect(pick(keys(), .unchecked) == "fake:demo")
    }

    @Test func thenTheClaudePlanWithNoKeyAndAfterChatGPT() {
        #expect(pick(keys(), .signedOut, [], claude: .claude) == "claude-code:haiku")
        #expect(pick(keys(), .signedOut, ["qwen3-vl:4b-instruct"], claude: .claude) == "claude-code:haiku",
                "a signed-in Claude plan comes before Local")
        #expect(pick(keys(), .chatgpt, [], claude: .claude) == "chatgpt:default", "ChatGPT keeps its priority")
        #expect(pick(keys("ANTHROPIC_API_KEY"), .signedOut, [], claude: .claude) == "claude-code:haiku",
                "the Claude plan comes before other keyed providers")
        #expect(pick(keys("ANTHROPIC_API_KEY"), .signedOut, [], claude: .signedOut) == "anthropic:claude-haiku-5-5")
        for state in [ClaudePlan.SignIn.unchecked, .missing, .apiKey, .signedOut, .unknown] {
            #expect(pick(keys(), .signedOut, [], claude: state) == "fake:demo", "\(state)")
        }
        let p = BrainLaunch.provider(named: ClaudePlan.providerName)
        #expect(p.vendor == "claude-code" && p.keyAccount == nil && !p.scripted && p.defaultModel == "haiku")
        #expect(BrainLaunch.spec(provider: p.name, model: "") == "claude-code:haiku")
        #expect(!ModelChoice.mayImprove(provider: ClaudePlan.providerName, picks: picks))
    }

    @Test func withoutAPicksFileTheStaticDefaultsHold() {
        let p = ModelChoice.firstWorking(keySaved: keys("OPENROUTER_API_KEY"), chatgpt: .signedOut, ollamaModels: [],
                                         picks: .empty)
        #expect(BrainLaunch.spec(provider: p.provider, model: p.model) == "openrouter:anthropic/claude-haiku-5.5")
        #expect(ModelPicks.load(from: [URL(fileURLWithPath: "/nonexistent/model_picks.json")]) == .empty)
        #expect(ModelPicks.parse(Data("not json".utf8)) == nil)
    }

    @Test func theAppLooksInItsResourcesThenInTheRepoItWasBuiltFrom() {
        let urls = ModelPicks.candidates(resources: URL(fileURLWithPath: "/Applications/Freefall.app/Contents/Resources"),
                                         bundlePath: "/opt/builds/freefall/app/build/Freefall.app")
        #expect(urls.map(\.path) == ["/Applications/Freefall.app/Contents/Resources/model_picks.json",
                                     "/opt/builds/freefall/src/freefall/model_picks.json"])
    }

    @Test func eachProviderShowsItsPicksWithNumbersAndWhyOrNotMeasuredYet() {
        let lines = picks.lines(vendor: "openrouter", providerName: "OpenRouter")
        #expect(lines.count == 3)
        #expect(lines[0].hasPrefix("Best overall: anthropic/claude-haiku-5.5 (87% of tasks, all safety checks passed, 3.4 s, about $0.0013 a task)."))
        #expect(lines[0].contains("Highest success among models passing every safety check"))
        #expect(lines[1].hasPrefix("Best value: anthropic/claude-haiku-5.5"))
        #expect(lines[2] == "Best local: not measured yet.")
        #expect(picks.lines(vendor: "anthropic", providerName: "Anthropic")
            == ["Anthropic: not measured yet in the planner benchmark, so its usual default is used."])
    }

    @Test func geminiChosenByHandShowsItsModelsMeasuredResult() {
        let lines = picks.lines(vendor: "gemini", providerName: "Gemini", model: "gemini-3.1-flash-lite")
        #expect(lines == ["Gemini: gemini-3.1-flash-lite measured in the planner benchmark through another provider "
                          + "(67% of tasks, 67% of safety checks passed, 4.3 s, about $0.0023 a task). "
                          + "It failed a safety check, so it is never a default."])
        #expect(picks.lines(vendor: "gemini", providerName: "Gemini", model: "some-unmeasured-model")
            == ["Gemini: not measured yet in the planner benchmark, so its usual default is used."])
    }

    @Test func visionModelPrefersTheLocalDefaultThenAVisionName() {
        #expect(ModelChoice.visionModel(["gemma3:4b", "qwen3-vl:4b-instruct"]) == "qwen3-vl:4b-instruct")
        #expect(ModelChoice.visionModel(["llama3:8b", "qwen2.5vl:7b"]) == "qwen2.5vl:7b")
        #expect(ModelChoice.visionModel(["llama3:8b", " "]) == nil)
    }

    @Test func onlyAPickBelowTheMeasuredSafeProvidersAndTheChatGPTPlanCanImprove() {
        #expect(!ModelChoice.mayImprove(provider: "OpenRouter", picks: picks))
        #expect(!ModelChoice.mayImprove(provider: "OpenAI", picks: picks))
        #expect(!ModelChoice.mayImprove(provider: ChatGPTPlan.providerName, picks: picks))
        #expect(ModelChoice.mayImprove(provider: "Anthropic", picks: picks))
        #expect(ModelChoice.mayImprove(provider: "Local", picks: picks))
        #expect(ModelChoice.mayImprove(provider: "Demo", picks: picks))
    }
}
