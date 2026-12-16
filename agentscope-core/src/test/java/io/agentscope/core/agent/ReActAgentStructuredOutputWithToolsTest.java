/*
 * Copyright 2024-2026 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.agentscope.core.agent;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.agentscope.core.ReActAgent;
import io.agentscope.core.agent.test.TestConstants;
import io.agentscope.core.event.AgentEvent;
import io.agentscope.core.event.AgentResultEvent;
import io.agentscope.core.event.TextBlockDeltaEvent;
import io.agentscope.core.message.GenerateReason;
import io.agentscope.core.message.Msg;
import io.agentscope.core.message.MsgRole;
import io.agentscope.core.message.TextBlock;
import io.agentscope.core.message.ToolUseBlock;
import io.agentscope.core.middleware.MiddlewareBase;
import io.agentscope.core.middleware.ModelCallInput;
import io.agentscope.core.model.ChatResponse;
import io.agentscope.core.model.ChatUsage;
import io.agentscope.core.model.GenerateOptions;
import io.agentscope.core.model.Model;
import io.agentscope.core.model.ToolChoice;
import io.agentscope.core.model.ToolSchema;
import io.agentscope.core.tool.Tool;
import io.agentscope.core.tool.ToolParam;
import io.agentscope.core.tool.Toolkit;
import io.agentscope.core.util.JsonUtils;
import java.time.Duration;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import reactor.core.publisher.Flux;

/**
 * Tests for the {@code supportsNativeStructuredOutputWithTools()} routing logic
 * in {@link ReActAgent#doStructuredCall}.
 *
 * <p>Verifies that when an agent has tools registered:
 * <ul>
 *   <li>Models returning {@code supportsNativeStructuredOutputWithTools() == true}
 *       use the native {@code response_format} path.</li>
 *   <li>Models returning {@code supportsNativeStructuredOutputWithTools() == false}
 *       fall back to the synthetic {@code generate_response} tool path.</li>
 * </ul>
 */
class ReActAgentStructuredOutputWithToolsTest {

    static class WeatherInfo {
        public String city;
        public String temperature;
    }

    static class DummyTools {
        @Tool(description = "Get current weather")
        public String getWeather(@ToolParam(name = "city", description = "city") String city) {
            return "Sunny, 25°C";
        }
    }

    // ------------------------------------------------------------------
    // Configurable mock model: controls both supportsNative* flags
    // ------------------------------------------------------------------

    static class ConfigurableMockModel implements Model {

        private final boolean nativeStructuredOutput;
        private final boolean nativeStructuredOutputWithTools;
        private final Function<List<Msg>, List<ChatResponse>> responder;
        private final AtomicReference<List<ToolSchema>> capturedTools = new AtomicReference<>();
        private final AtomicReference<GenerateOptions> capturedOptions = new AtomicReference<>();

        ConfigurableMockModel(
                boolean nativeStructuredOutput,
                boolean nativeStructuredOutputWithTools,
                Function<List<Msg>, List<ChatResponse>> responder) {
            this.nativeStructuredOutput = nativeStructuredOutput;
            this.nativeStructuredOutputWithTools = nativeStructuredOutputWithTools;
            this.responder = responder;
        }

        @Override
        public Flux<ChatResponse> stream(
                List<Msg> messages, List<ToolSchema> tools, GenerateOptions options) {
            capturedTools.set(tools);
            capturedOptions.set(options);
            return Flux.fromIterable(responder.apply(messages));
        }

        @Override
        public String getModelName() {
            return "configurable-mock";
        }

        @Override
        public boolean supportsNativeStructuredOutput() {
            return nativeStructuredOutput;
        }

        @Override
        public boolean supportsNativeStructuredOutputWithTools() {
            return nativeStructuredOutputWithTools;
        }

        List<ToolSchema> getCapturedTools() {
            return capturedTools.get();
        }

        GenerateOptions getCapturedOptions() {
            return capturedOptions.get();
        }

        boolean toolListContainsGenerateResponse() {
            List<ToolSchema> tools = capturedTools.get();
            if (tools == null) {
                return false;
            }
            return tools.stream().anyMatch(t -> "generate_response".equals(t.getName()));
        }

        boolean optionsHaveResponseFormat() {
            GenerateOptions opts = capturedOptions.get();
            return opts != null && opts.getResponseFormat() != null;
        }
    }

    // ------------------------------------------------------------------
    // Responder factories
    // ------------------------------------------------------------------

    /**
     * A responder for the fallback (generate_response tool) path: the model
     * calls the generate_response tool with the structured JSON payload.
     */
    private static Function<List<Msg>, List<ChatResponse>> fallbackResponder() {
        Map<String, Object> toolInput =
                Map.of("response", Map.of("city", "Shanghai", "temperature", "32°C"));
        return msgs -> {
            boolean hasToolResults = msgs.stream().anyMatch(m -> m.getRole() == MsgRole.TOOL);
            if (!hasToolResults) {
                return List.of(
                        ChatResponse.builder()
                                .id("msg_1")
                                .content(
                                        List.of(
                                                ToolUseBlock.builder()
                                                        .id("call_1")
                                                        .name("generate_response")
                                                        .input(toolInput)
                                                        .content(
                                                                JsonUtils.getJsonCodec()
                                                                        .toJson(toolInput))
                                                        .build()))
                                .usage(new ChatUsage(10, 20, 0.5))
                                .build());
            }
            return List.of(
                    ChatResponse.builder()
                            .id("msg_2")
                            .content(List.of(TextBlock.builder().text("Done").build()))
                            .usage(new ChatUsage(5, 10, 0.1))
                            .build());
        };
    }

    /**
     * A responder for the native (response_format) path: the model returns
     * structured JSON as plain text content.
     */
    private static Function<List<Msg>, List<ChatResponse>> nativeResponder() {
        String json = "{\"city\":\"Shanghai\",\"temperature\":\"32°C\"}";
        return msgs ->
                List.of(
                        ChatResponse.builder()
                                .id("msg_1")
                                .content(List.of(TextBlock.builder().text(json).build()))
                                .usage(new ChatUsage(10, 20, 0.5))
                                .build());
    }

    private static Function<List<Msg>, List<ChatResponse>> fencedNativeResponder() {
        return msgs ->
                List.of(
                        ChatResponse.builder()
                                .id("msg_1")
                                .content(List.of(TextBlock.builder().text("```json\n").build()))
                                .build(),
                        ChatResponse.builder()
                                .id("msg_1")
                                .content(
                                        List.of(
                                                TextBlock.builder()
                                                        .text(
                                                                "{\"city\":\"Shanghai\","
                                                                    + "\"temperature\":\"32°C\"}")
                                                        .build()))
                                .build(),
                        ChatResponse.builder()
                                .id("msg_1")
                                .content(List.of(TextBlock.builder().text("\n```").build()))
                                .build());
    }

    private static final class MarkdownFenceRemovingMiddleware implements MiddlewareBase {

        @Override
        public Set<ExtensionPoint> activePoints() {
            return EnumSet.of(ExtensionPoint.ON_MODEL_CALL);
        }

        @Override
        public Flux<AgentEvent> onModelCall(
                Agent agent,
                RuntimeContext ctx,
                ModelCallInput input,
                Function<ModelCallInput, Flux<AgentEvent>> next) {
            return next.apply(input)
                    .map(
                            event -> {
                                if (!(event instanceof TextBlockDeltaEvent textDelta)) {
                                    return event;
                                }
                                String delta = textDelta.getDelta();
                                if (delta == null
                                        || (!delta.startsWith("```json")
                                                && !delta.endsWith("```"))) {
                                    return event;
                                }
                                return new TextBlockDeltaEvent(
                                        textDelta.getReplyId(), textDelta.getBlockId(), "");
                            });
        }
    }

    private static Msg userMsg() {
        return Msg.builder()
                .name("user")
                .role(MsgRole.USER)
                .content(TextBlock.builder().text("What's the weather?").build())
                .build();
    }

    // ------------------------------------------------------------------
    // Tests
    // ------------------------------------------------------------------

    @Test
    @DisplayName("No tools + native SO supported → native path (response_format)")
    void noTools_nativeSoSupported_usesNativePath() {
        ConfigurableMockModel model = new ConfigurableMockModel(true, true, nativeResponder());

        ReActAgent agent =
                ReActAgent.builder().name("test-agent").sysPrompt("test").model(model).build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertTrue(
                model.optionsHaveResponseFormat(),
                "Native path should set response_format in options");
        assertNull(
                model.getCapturedOptions().getResponseFormat().getJsonSchema().getStrict(),
                "Agent should leave strict to the model-level configuration");
        assertFalse(
                model.toolListContainsGenerateResponse(),
                "Native path should not inject generate_response tool");

        ChatUsage usage = result.getUsage();
        assertNotNull(usage, "Native structured output should preserve usage");
        assertEquals(10, usage.getInputTokens());
        assertEquals(20, usage.getOutputTokens());
        assertEquals(0.5, usage.getTime(), 0.01);
    }

    @Test
    @DisplayName("Model-call text delta replacement is used for native structured output")
    void modelCallTextDeltaReplacement_updatesNativeStructuredOutput() {
        ConfigurableMockModel model =
                new ConfigurableMockModel(true, true, fencedNativeResponder());
        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .sysPrompt("test")
                        .model(model)
                        .middlewares(List.of(new MarkdownFenceRemovingMiddleware()))
                        .build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertEquals("{\"city\":\"Shanghai\",\"temperature\":\"32°C\"}", result.getTextContent());
        assertTrue(result.hasStructuredData());
        WeatherInfo info = result.getStructuredData(WeatherInfo.class);
        assertEquals("Shanghai", info.city);
        assertEquals("32°C", info.temperature);
    }

    @Test
    @DisplayName("No tools + native SO not supported → fallback path (generate_response tool)")
    void noTools_nativeSoNotSupported_usesFallbackPath() {
        ConfigurableMockModel model = new ConfigurableMockModel(false, false, fallbackResponder());

        ReActAgent agent =
                ReActAgent.builder().name("test-agent").sysPrompt("test").model(model).build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertTrue(
                model.toolListContainsGenerateResponse(),
                "Fallback path should inject generate_response tool");
        assertFalse(
                model.optionsHaveResponseFormat(), "Fallback path should not set response_format");
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void finishesStructuredOutputAfterLastRegularToolRound(boolean stream) {
        AtomicInteger rounds = new AtomicInteger();
        ConfigurableMockModel model =
                new ConfigurableMockModel(
                        false,
                        false,
                        messages -> {
                            if (rounds.getAndIncrement() == 0) {
                                return List.of(weatherToolCall("weather-1"));
                            }
                            assertTrue(
                                    messages.get(messages.size() - 1)
                                            .getTextContent()
                                            .contains("You MUST call the `generate_response`"));
                            return fallbackResponder().apply(List.of());
                        }) {
                    @Override
                    public boolean supportsToolChoiceSpecific() {
                        return true;
                    }
                };
        Toolkit toolkit = new Toolkit();
        toolkit.registerTool(new DummyTools());
        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .sysPrompt("test")
                        .model(model)
                        .toolkit(toolkit)
                        .maxIters(1)
                        .build();

        Msg result =
                (stream
                                ? agent.streamEvents(
                                                userMsg(),
                                                WeatherInfo.class,
                                                RuntimeContext.empty())
                                        .ofType(AgentResultEvent.class)
                                        .map(AgentResultEvent::getResult)
                                        .last()
                                : agent.call(userMsg(), WeatherInfo.class))
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertTrue(result.hasStructuredData(), "The boundary round should run generate_response");
        assertEquals("Shanghai", result.getStructuredData(WeatherInfo.class).city);
        assertEquals(
                new ToolChoice.Specific("generate_response"),
                model.getCapturedOptions().getToolChoice());
        assertEquals(2, rounds.get());
    }

    @Test
    void ignoredResponseToolConsumesExactlyTheDefaultGraceWindow() {
        AtomicInteger rounds = new AtomicInteger();
        ConfigurableMockModel model =
                new ConfigurableMockModel(
                        false,
                        false,
                        messages -> {
                            int round = rounds.incrementAndGet();
                            if (round > 6) {
                                return List.of(plainResponse());
                            }
                            return List.of(weatherToolCall("weather-" + round));
                        }) {
                    @Override
                    public boolean supportsToolChoiceSpecific() {
                        return false;
                    }
                };
        Toolkit toolkit = new Toolkit();
        toolkit.registerTool(new DummyTools());
        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .sysPrompt("test")
                        .model(model)
                        .toolkit(toolkit)
                        .maxIters(1)
                        .build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertEquals(GenerateReason.MAX_ITERATIONS, result.getGenerateReason());
        assertEquals(7, rounds.get(), "one regular round, five grace rounds and a summary");
    }

    @Test
    void proseRetryDoesNotForceEverySubsequentRegularRound() {
        AtomicInteger calls = new AtomicInteger();
        ConfigurableMockModel model =
                new ConfigurableMockModel(
                        false,
                        false,
                        messages ->
                                switch (calls.incrementAndGet()) {
                                    case 1 -> List.of(plainResponse());
                                    case 2 -> List.of(weatherToolCall("weather"));
                                    default -> fallbackResponder().apply(List.of());
                                }) {
                    @Override
                    public boolean supportsToolChoiceSpecific() {
                        return true;
                    }
                };
        Toolkit toolkit = new Toolkit();
        toolkit.registerTool(new DummyTools());
        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .model(model)
                        .toolkit(toolkit)
                        .maxIters(3)
                        .structuredOutputGraceIters(1)
                        .build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertTrue(result.hasStructuredData());
        assertEquals(3, calls.get());
        assertFalse(model.getCapturedOptions().getToolChoice() instanceof ToolChoice.Specific);
    }

    @Test
    void exhaustedProseBudgetAtLastRegularRoundSummarizes() {
        AtomicInteger calls = new AtomicInteger();
        ConfigurableMockModel model =
                new ConfigurableMockModel(
                        false,
                        false,
                        messages -> {
                            calls.incrementAndGet();
                            return List.of(plainResponse());
                        });
        ReActAgent.Builder builder =
                ReActAgent.builder()
                        .name("test-agent")
                        .model(model)
                        .maxIters(2)
                        .structuredOutputGraceIters(1);
        ReActAgent agent = builder.copy().build();
        assertEquals(1, agent.getReactConfig().structuredOutputGraceIters());
        assertEquals(
                1,
                ReActAgent.Builder.fromAgent(agent)
                        .build()
                        .getReactConfig()
                        .structuredOutputGraceIters());

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertEquals(GenerateReason.MAX_ITERATIONS, result.getGenerateReason());
        assertEquals(3, calls.get(), "Initial prose, one retry and one summary");
    }

    @Test
    void proseRetriesAndPostLimitRoundsShareTheGraceBudget() {
        assertBoundedToolLoop(true, 4);
    }

    @Test
    void ordinaryReplyStillSummarizesAtTheIterationLimit() {
        assertBoundedToolLoop(false, 3);
    }

    private void assertBoundedToolLoop(boolean structured, int expectedCalls) {
        AtomicInteger rounds = new AtomicInteger();
        ConfigurableMockModel model =
                new ConfigurableMockModel(
                        false,
                        false,
                        messages -> {
                            int round = rounds.incrementAndGet();
                            if (structured ? round == 2 : round <= 2) {
                                return List.of(weatherToolCall("weather-" + round));
                            }
                            return List.of(plainResponse());
                        });
        Toolkit toolkit = new Toolkit();
        toolkit.registerTool(new DummyTools());
        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .sysPrompt("test")
                        .model(model)
                        .toolkit(toolkit)
                        .maxIters(2)
                        .structuredOutputGraceIters(2)
                        .build();

        var reply = structured ? agent.call(userMsg(), WeatherInfo.class) : agent.call(userMsg());
        Msg result = reply.block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertEquals(GenerateReason.MAX_ITERATIONS, result.getGenerateReason());
        assertEquals(expectedCalls, rounds.get());
    }

    @Test
    void restoredIterationDoesNotStartANewGraceWindow() {
        AtomicInteger rounds = new AtomicInteger();
        ConfigurableMockModel model =
                new ConfigurableMockModel(
                        false,
                        false,
                        messages -> {
                            rounds.incrementAndGet();
                            return List.of(plainResponse());
                        });
        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .model(model)
                        .maxIters(2)
                        .structuredOutputGraceIters(2)
                        .build();
        RuntimeContext context =
                RuntimeContext.builder()
                        .sessionId("resumed")
                        .put(AgentExecutionPosition.class, new AgentExecutionPosition(3, 2))
                        .build();

        Msg result =
                agent.call(List.of(userMsg()), WeatherInfo.class, context)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertEquals(GenerateReason.MAX_ITERATIONS, result.getGenerateReason());
        assertEquals(2, rounds.get(), "One remaining grace round and one summary");
    }

    private static ChatResponse plainResponse() {
        return ChatResponse.builder()
                .content(List.of(TextBlock.builder().text("Plain response").build()))
                .build();
    }

    private static ChatResponse weatherToolCall(String id) {
        Map<String, Object> input = Map.of("city", "Shanghai");
        return ChatResponse.builder()
                .id(id)
                .content(
                        List.of(
                                ToolUseBlock.builder()
                                        .id(id)
                                        .name("getWeather")
                                        .input(input)
                                        .content(JsonUtils.getJsonCodec().toJson(input))
                                        .build()))
                .build();
    }

    @Test
    @DisplayName("Has tools + supportsNativeStructuredOutputWithTools=true → native path")
    void hasTools_withToolsSupported_usesNativePath() {
        ConfigurableMockModel model = new ConfigurableMockModel(true, true, nativeResponder());

        Toolkit toolkit = new Toolkit();
        toolkit.registerTool(new DummyTools());

        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .sysPrompt("test")
                        .model(model)
                        .toolkit(toolkit)
                        .build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertTrue(
                model.optionsHaveResponseFormat(),
                "Should use native path when model supports SO with tools");
        assertFalse(
                model.toolListContainsGenerateResponse(),
                "Should not inject generate_response when using native path");

        // The real tool (getWeather) should be present
        List<ToolSchema> tools = model.getCapturedTools();
        assertNotNull(tools);
        assertTrue(
                tools.stream().anyMatch(t -> "getWeather".equals(t.getName())),
                "Real tool should be present in tool list");
    }

    @Test
    @DisplayName("Has tools + invalid native output + with-tools support → fallback path")
    void hasTools_invalidNativeOutput_fallsBackToToolPath() {
        AtomicInteger calls = new AtomicInteger();
        Map<String, Object> toolInput =
                Map.of("response", Map.of("city", "Shanghai", "temperature", "32°C"));

        Function<List<Msg>, List<ChatResponse>> responder =
                msgs -> {
                    int call = calls.getAndIncrement();
                    if (call == 0) {
                        return List.of(
                                ChatResponse.builder()
                                        .id("native_invalid")
                                        .content(
                                                List.of(
                                                        TextBlock.builder()
                                                                .text("{\"city\":42}")
                                                                .build()))
                                        .usage(new ChatUsage(10, 20, 0.5))
                                        .build());
                    }
                    if (call == 1) {
                        return List.of(
                                ChatResponse.builder()
                                        .id("fallback_tool")
                                        .content(
                                                List.of(
                                                        ToolUseBlock.builder()
                                                                .id("fallback_call")
                                                                .name("generate_response")
                                                                .input(toolInput)
                                                                .content(
                                                                        JsonUtils.getJsonCodec()
                                                                                .toJson(toolInput))
                                                                .build()))
                                        .usage(new ChatUsage(10, 20, 0.5))
                                        .build());
                    }
                    throw new AssertionError("Unexpected model call: " + call);
                };

        ConfigurableMockModel model = new ConfigurableMockModel(true, true, responder);

        Toolkit toolkit = new Toolkit();
        toolkit.registerTool(new DummyTools());

        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .sysPrompt("test")
                        .model(model)
                        .toolkit(toolkit)
                        .build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        WeatherInfo info = result.getStructuredData(WeatherInfo.class);
        assertNotNull(info);
        assertEquals("Shanghai", info.city);
        assertEquals("32°C", info.temperature);
        assertEquals(2, calls.get());
        assertFalse(
                model.optionsHaveResponseFormat(),
                "Fallback path should not retain response_format");
        assertTrue(
                model.toolListContainsGenerateResponse(),
                "Fallback path should inject generate_response");
        assertTrue(
                model.getCapturedTools().stream()
                        .anyMatch(tool -> "getWeather".equals(tool.getName())),
                "The real tool should remain available on fallback");
        assertFalse(
                agent.getAgentState().getContext().stream()
                        .anyMatch(
                                msg ->
                                        msg.getTextContent() != null
                                                && msg.getTextContent().contains("{\"city\":42}")),
                "The rejected native output should not remain in durable context");
    }

    @Test
    @DisplayName("Has tools + supportsNativeStructuredOutputWithTools=false → fallback path")
    void hasTools_withToolsNotSupported_usesFallbackPath() {
        ConfigurableMockModel model = new ConfigurableMockModel(true, false, fallbackResponder());

        Toolkit toolkit = new Toolkit();
        toolkit.registerTool(new DummyTools());

        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .sysPrompt("test")
                        .model(model)
                        .toolkit(toolkit)
                        .build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        assertTrue(
                model.toolListContainsGenerateResponse(),
                "Should inject generate_response when model doesn't support SO with tools");
        assertFalse(
                model.optionsHaveResponseFormat(),
                "Should not set response_format on fallback path");

        // The real tool (getWeather) should ALSO be present alongside generate_response
        List<ToolSchema> tools = model.getCapturedTools();
        assertNotNull(tools);
        assertTrue(
                tools.stream().anyMatch(t -> "getWeather".equals(t.getName())),
                "Real tool should still be present alongside generate_response");
    }

    @Test
    @DisplayName(
            "Has tools + supportsNativeStructuredOutputWithTools=false → structured data is"
                    + " correct")
    void hasTools_fallbackPath_structuredDataIsCorrect() {
        ConfigurableMockModel model = new ConfigurableMockModel(true, false, fallbackResponder());

        Toolkit toolkit = new Toolkit();
        toolkit.registerTool(new DummyTools());

        ReActAgent agent =
                ReActAgent.builder()
                        .name("test-agent")
                        .sysPrompt("test")
                        .model(model)
                        .toolkit(toolkit)
                        .build();

        Msg result =
                agent.call(userMsg(), WeatherInfo.class)
                        .block(Duration.ofMillis(TestConstants.DEFAULT_TEST_TIMEOUT_MS));

        assertNotNull(result);
        WeatherInfo info = result.getStructuredData(WeatherInfo.class);
        assertNotNull(info, "Structured data should be extracted");
        assertEquals("Shanghai", info.city);
        assertEquals("32°C", info.temperature);
    }

    @Test
    @DisplayName(
            "Default supportsNativeStructuredOutputWithTools follows"
                    + " supportsNativeStructuredOutput")
    void defaultWithToolsFollowsNativeFlag() {
        // Model with supportsNativeStructuredOutput=false should also return false
        // for supportsNativeStructuredOutputWithTools (default implementation)
        Model modelOff =
                new ConfigurableMockModel(false, false, nativeResponder()) {
                    @Override
                    public boolean supportsNativeStructuredOutputWithTools() {
                        // Simulate default Model interface behavior
                        return supportsNativeStructuredOutput();
                    }
                };
        assertFalse(modelOff.supportsNativeStructuredOutputWithTools());

        // Model with supportsNativeStructuredOutput=true should also return true
        Model modelOn =
                new ConfigurableMockModel(true, true, nativeResponder()) {
                    @Override
                    public boolean supportsNativeStructuredOutputWithTools() {
                        return supportsNativeStructuredOutput();
                    }
                };
        assertTrue(modelOn.supportsNativeStructuredOutputWithTools());
    }
}
