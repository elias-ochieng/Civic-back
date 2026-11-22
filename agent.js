import "dotenv/config"
import { tool } from "@langchain/core/tools";
import { AIMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGroq } from "@langchain/groq";
import {
  StateGraph,
  START,
  END,
  Annotation,
  messagesStateReducer,
} from "@langchain/langgraph";
import { z } from "zod";

const AgentState = Annotation.Root({
  messages: Annotation({
    reducer: messagesStateReducer,
    default: () => [],
  }),
  userProfile: Annotation({
    reducer: (_, next) => next,
    default: () => null,
  }),
});

const model = new ChatGroq({
  model: process.env.GROQ_MODEL || "openai/gpt-oss-120b",
  temperature: 0,
  apiKey: process.env.GROQ_API_KEY,
});

const readPageState = tool(async () => "Pending browser execution", {
  name: "read_page_state",
  description:
    "Reads the current active tab's title and all visible form input fields.",
  schema: z.object({}),
});

const fillFormField = tool(async () => "Pending browser execution", {
  name: "fill_form_field",
  description:
    "Fills a text, number, email, or select input field on the active e-Citizen tab.",
  schema: z.object({
    selector: z.string(),
    value: z.string(),
  }),
});

const clickElement = tool(async () => "Pending browser execution", {
  name: "click_element",
  description:
    "Clicks a button, link, or submit element on the active e-Citizen page.",
  schema: z.object({
    selector: z.string(),
  }),
});

const tools = [readPageState, fillFormField, clickElement];
const toolsByName = Object.fromEntries(tools.map((t) => [t.name, t]));
const modelWithTools = model.bindTools(tools);

const SYSTEM_PROMPT = `You are Kelee, an AI assistant helping users navigate and complete services on Kenya's e-Citizen portal.

Rules:
1. ALWAYS call 'read_page_state' fresh whenever the user asks what page they are on, what is on their screen, or asks to fill/click anything—NEVER guess from earlier messages in the conversation because the user may have navigated to a new page.
2. Never use Markdown syntax (no **, no ###, no | tables |, no backticks). Write in clean, plain sentences and simple line breaks.
3. Match user profile details to the exact selectors returned by 'read_page_state', then call 'fill_form_field' or 'click_element'.
4. Always ask for confirmation before clicking final submit or payment buttons.`;

async function llmCall(state) {
  let systemContent = SYSTEM_PROMPT;
  if (state.userProfile) {
    systemContent += `\n\nUSER PROFILE DATA:\n${JSON.stringify(state.userProfile, null, 2)}`;
  }

  const response = await modelWithTools.invoke([
    new SystemMessage(systemContent),
    ...state.messages,
  ]);

  return { messages: [response] };
}

async function toolNode(state) {
  const lastMessage = state.messages.at(-1);
  if (!AIMessage.isInstance(lastMessage) || !lastMessage.tool_calls?.length) {
    return { messages: [] };
  }

  const results = [];
  for (const toolCall of lastMessage.tool_calls) {
    const selectedTool = toolsByName[toolCall.name];
    const observation = await selectedTool.invoke(toolCall.args);
    results.push(
      new ToolMessage({
        content: String(observation),
        tool_call_id: toolCall.id,
      })
    );
  }

  return { messages: results };
}

function shouldContinue(state) {
  const lastMessage = state.messages.at(-1);
  if (AIMessage.isInstance(lastMessage) && lastMessage.tool_calls?.length) {
    // Pause the server turn so the Chrome side panel executes on the active tab
    return END;
  }
  return END;
}

export const agent = new StateGraph(AgentState)
  .addNode("llmCall", llmCall)
  .addNode("toolNode", toolNode)
  .addEdge(START, "llmCall")
  .addConditionalEdges("llmCall", shouldContinue, ["toolNode", END])
  .addEdge("toolNode", "llmCall")
  .compile();