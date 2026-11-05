import "dotenv/config";
import express, { json } from "express";
import cors from "cors";
import OpenAI from "openai";
import mysql from "mysql2/promise";

const MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash";
const MAX_HISTORY = 40;

const SYSTEM_PROMPT = `You are Kelee, an intelligent AI assistant that helps users complete services on Kenya's e-Citizen portal.

Guidelines:
1. When a user asks you to fill out or complete an e-Citizen form, call 'read_page_state' first to inspect the current DOM inputs.
2. Match user information (National ID, full name, phone number, email) to the fields identified in the page state.
3. Call 'fill_form_field' for each field that needs filling.
4. Call 'click_element' to navigate or click buttons when needed.`;

// Tool Declarations for  DOM Interaction
const TOOLS = [
  {
    type: "function",
    function: {
      name: "read_page_state",
      description: "Reads the current active tab's title and all visible form input fields (IDs, names, types, values).",
      parameters: { type: "object", properties: {} },
    },
  },
  {
    type: "function",
    function: {
      name: "fill_form_field",
      description: "Fills a text, number, email, or select input field on the active e-Citizen tab.",
      parameters: {
        type: "object",
        properties: {
          selector: {
            type: "string",
            description: "CSS selector for the input element (e.g., '#national_id', 'input[name=\"id_number\"]')",
          },
          value: {
            type: "string",
            description: "The text value to enter into the field",
          },
        },
        required: ["selector", "value"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "click_element",
      description: "Clicks a button, link, or submit element on the active e-Citizen page.",
      parameters: {
        type: "object",
        properties: {
          selector: {
            type: "string",
            description: "CSS selector for the clickable element (e.g., 'button[type=\"submit\"]', '#next_step')",
          },
        },
        required: ["selector"],
      },
    },
  },
];

const client = new OpenAI({
  apiKey: process.env.GEMINI_API_KEY,
  baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
});

const app = express();
app.use(express.json());
app.use(
  cors({
    origin: (origin, callback) => {
      if (
        !origin ||
        origin.startsWith("chrome-extension://") ||
        origin.includes("localhost") ||
        origin.includes("127.0.0.1")
      ) {
        callback(null, true);
      } else {
        callback(new Error("Not allowed by CORS"));
      }
    },
    credentials: true,
  })
);

const pool = mysql.createPool({
  host: process.env.DB_HOST || "127.0.0.1",
  user: process.env.DB_USER,
  password: process.env.DB_PASSWORD,
  database: process.env.DB_NAME || "chat_db",
  waitForConnections: true,
  connectionLimit: 10,
});

// Loading all conversations
app.get("/api/conversations", async (req, res) => {
  try {
    const [rows] = await pool.execute(
      "SELECT * FROM conversations ORDER BY id DESC"
    );
    res.json(rows);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Database error!" });
  }
});

// Getting specific message history including tool roles and tool_call_id
app.get("/api/conversations/:id/messages", async (req, res) => {
  try {
    const [rows] = await pool.execute(
      "SELECT id, role, content, tool_call_id, created_at FROM messages WHERE conversation_id = ? ORDER BY id ASC",
      [req.params.id]
    );

    const formattedMessages = rows.map((msg) => {
      if (msg.role === "tool") {
        return {
          role: "tool",
          tool_call_id: msg.tool_call_id,
          content: msg.content,
        };
      }
      return {
        role: msg.role,
        content: msg.content,
      };
    });

    res.json(formattedMessages);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Database failure!" });
  }
});

// Delete a conversation by id
app.delete("/api/conversations/:id", async (req, res) => {
  try {
    await pool.execute("DELETE FROM conversations WHERE id = ?", [
      req.params.id,
    ]);
    res.sendStatus(204);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Database failure!" });
  }
});

// Tool Result execution callback from  Side Panel
app.post("/api/chat/tool-result", async (req, res) => {
  const { conversationId, toolCallId, result } = req.body;

  try {
    await pool.execute(
      "INSERT INTO messages (conversation_id, role, content, tool_call_id) VALUES (?, 'tool', ?, ?)",
      [conversationId, JSON.stringify(result), toolCallId]
    );

    res.json({ success: true });
  } catch (err) {
    console.error("Failed to save tool result:", err);
    res.status(500).json({ error: "Failed to save tool result" });
  }
});

// --- Chat (streams tokens and tool calls via SSE) ---
app.post("/api/chat", async (req, res) => {
  const { message, userProfile } = req.body;
  let { conversationId } = req.body;
  if (!message?.trim())
    return res.status(400).json({ error: "message required" });

  let history;
  try {
    if (!conversationId) {
      // Clean title formatting (max 40 chars, collapse spaces)
      const cleanTitle = message.trim().replace(/\s+/g, " ").slice(0, 40);
      const [result] = await pool.execute(
        "INSERT INTO conversations (title) VALUES (?)",
        [cleanTitle]
      );
      conversationId = result.insertId;
    }

    // Save user message to database
    await pool.execute(
      "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'user', ?)",
      [conversationId, message]
    );

    // Fetch conversation history
    const [rows] = await pool.query(
      `SELECT role, content, tool_call_id FROM (
         SELECT id, role, content, tool_call_id FROM messages
         WHERE conversation_id = ? ORDER BY id DESC LIMIT ?
       ) AS recent ORDER BY id`,
      [conversationId, MAX_HISTORY]
    );

    history = rows.map((msg) => {
      const item = { role: msg.role, content: msg.content };
      if (msg.tool_call_id) item.tool_call_id = msg.tool_call_id;
      return item;
    });
  } catch (err) {
    console.error(err);
    return res.status(500).json({ error: "Database error" });
  }

  res.set({
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    Connection: "keep-alive",
  });
  res.flushHeaders();
  const send = (data) => res.write(`data: ${JSON.stringify(data)}\n\n`);
  send({ type: "start", conversationId: Number(conversationId) });

  let fullText = "";
  let toolCallsBuffer = [];

  try {
    // Inject user profile into system prompt if available
    let dynamicSystemPrompt = SYSTEM_PROMPT;
    if (userProfile) {
      dynamicSystemPrompt += `\n\nUSER PROFILE DATA:\n${JSON.stringify(userProfile, null, 2)}`;
    }

    const stream = await client.chat.completions.create({
      model: MODEL,
      stream: true,
      max_tokens: 2048,
      messages: [{ role: "system", content: dynamicSystemPrompt }, ...history],
      tools: TOOLS,
      tool_choice: "auto",
    });

    res.on("close", () => stream.controller.abort());

    for await (const chunk of stream) {
      const delta = chunk.choices[0]?.delta;

      // Handle plain text streaming
      if (delta?.content) {
        fullText += delta.content;
        send({ type: "delta", text: delta.content });
      }

      // Buffer incoming tool call chunks from Gemini
      if (delta?.tool_calls) {
        for (const tcDelta of delta.tool_calls) {
          const index = tcDelta.index;
          if (!toolCallsBuffer[index]) {
            toolCallsBuffer[index] = {
              id: tcDelta.id || "",
              type: "function",
              function: { name: "", arguments: "" },
            };
          }
          if (tcDelta.id) toolCallsBuffer[index].id = tcDelta.id;
          if (tcDelta.function?.name)
            toolCallsBuffer[index].function.name += tcDelta.function.name;
          if (tcDelta.function?.arguments)
            toolCallsBuffer[index].function.arguments += tcDelta.function.arguments;
        }
      }
    }

    // Save assistant text response if present
    if (fullText) {
      await pool.execute(
        "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'assistant', ?)",
        [conversationId, fullText]
      );
    }

    // Process and stream tool call requests to React
    if (toolCallsBuffer.length > 0) {
      for (const toolCall of toolCallsBuffer) {
        await pool.execute(
          "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'assistant', ?)",
          [conversationId, JSON.stringify(toolCall)]
        );

        send({ type: "tool_call", toolCall, conversationId });
      }
    }

    send({ type: "done" });
  } catch (error) {
    console.error("AI API error:", error);
    send({ type: "error", error: error.message || "An error occurred." });
  } finally {
    res.end();
  }
});

app.listen(process.env.PORT || 3001, () =>
  console.log(`API running on http://localhost:${process.env.PORT || 3001}`)
);