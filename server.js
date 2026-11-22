import "dotenv/config";
import express from "express";
import cors from "cors";
import mysql from "mysql2/promise";
import {
  HumanMessage,
  AIMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { agent } from "./agent.js";

const app = express();
app.use(cors());
app.use(express.json());

// MySQL connection pool for chat_db
const pool = mysql.createPool({
  host: process.env.DB_HOST || "localhost",
  port: Number(process.env.DB_PORT || 3306),
  user: process.env.DB_USER || "root",
  password: process.env.DB_PASSWORD || "",
  database: process.env.DB_NAME || "chat_db",
  waitForConnections: true,
  connectionLimit: 10,
  queueLimit: 0,
});

const TOOL_ENVELOPE_PREFIX = "__KELEE_TOOL_CALLS__:";

function encodeAssistantContent(text = "", toolCalls = []) {
  if (Array.isArray(toolCalls) && toolCalls.length > 0) {
    return `${TOOL_ENVELOPE_PREFIX}${JSON.stringify({
      text: text || "",
      tool_calls: toolCalls,
    })}`;
  }
  return text || "";
}

function decodeStoredAssistantContent(rawContent = "") {
  if (typeof rawContent === "string" && rawContent.startsWith(TOOL_ENVELOPE_PREFIX)) {
    try {
      const parsed = JSON.parse(rawContent.slice(TOOL_ENVELOPE_PREFIX.length));
      return {
        text: parsed.text || "",
        tool_calls: Array.isArray(parsed.tool_calls) ? parsed.tool_calls : [],
      };
    } catch {
      return { text: rawContent, tool_calls: [] };
    }
  }
  return { text: rawContent || "", tool_calls: [] };
}

function toLangChainMessages(rawMessages = []) {
  return rawMessages
    .filter((msg) => msg && msg.role)
    .map((msg) => {
      if (msg.role === "user") {
        return new HumanMessage(msg.content ?? "");
      }

      if (msg.role === "assistant") {
        let contentText = msg.content ?? "";
        let toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];

        if (typeof contentText === "string" && contentText.startsWith(TOOL_ENVELOPE_PREFIX)) {
          const decoded = decodeStoredAssistantContent(contentText);
          contentText = decoded.text;
          if (toolCalls.length === 0) {
            toolCalls = decoded.tool_calls;
          }
        }

        // Skip completely empty placeholder assistant bubbles
        if (!contentText && toolCalls.length === 0) {
          return null;
        }

        return new AIMessage({
          content: contentText,
          tool_calls: toolCalls,
        });
      }

      if (msg.role === "tool") {
        return new ToolMessage({
          content:
            typeof msg.content === "string"
              ? msg.content
              : JSON.stringify(msg.content ?? ""),
          tool_call_id: msg.tool_call_id ?? "",
        });
      }

      return new HumanMessage(String(msg.content ?? ""));
    })
    .filter(Boolean);
}

async function ensureConversation(conversationId, firstMessageText = "") {
  if (conversationId) {
    const [rows] = await pool.query(
      "SELECT id FROM conversations WHERE id = ? LIMIT 1",
      [conversationId]
    );
    if (rows.length > 0) {
      return Number(conversationId);
    }
  }

  const cleanTitle =
    String(firstMessageText || "New e-Citizen Chat")
      .trim()
      .slice(0, 60) || "New e-Citizen Chat";

  const [result] = await pool.query(
    "INSERT INTO conversations (title) VALUES (?)",
    [cleanTitle]
  );
  return Number(result.insertId);
}

async function saveMessage({
  conversationId,
  role,
  content,
  toolCallId = null,
}) {
  await pool.query(
    "INSERT INTO messages (conversation_id, role, content, tool_call_id) VALUES (?, ?, ?, ?)",
    [conversationId, role, String(content ?? ""), toolCallId]
  );
}

function writeSse(res, payload) {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

async function runAgentStream(res, { messages, userProfile, conversationId }) {
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");

  try {
    writeSse(res, { type: "start", conversationId });

    const stateOut = await agent.invoke({
      messages,
      userProfile: userProfile ?? null,
    });

    const lastMsg = stateOut.messages.at(-1);
    let assistantText = "";
    let formattedToolCalls = [];

    if (AIMessage.isInstance(lastMsg)) {
      if (typeof lastMsg.content === "string" && lastMsg.content.length > 0) {
        assistantText = lastMsg.content;
        writeSse(res, { type: "delta", text: assistantText });
      }

      if (Array.isArray(lastMsg.tool_calls) && lastMsg.tool_calls.length > 0) {
        formattedToolCalls = lastMsg.tool_calls.map((tc) => ({
          id: tc.id,
          type: "function",
          function: {
            name: tc.name,
            arguments: JSON.stringify(tc.args ?? {}),
          },
        }));

        for (const toolCall of formattedToolCalls) {
          writeSse(res, { type: "tool_call", toolCall });
        }
      }

      if (assistantText || formattedToolCalls.length > 0) {
        await saveMessage({
          conversationId,
          role: "assistant",
          content: encodeAssistantContent(assistantText, formattedToolCalls),
          toolCallId: null,
        });
      }
    }

    writeSse(res, { type: "done", conversationId });
    res.end();
  } catch (err) {
    console.error("Agent stream error:", err);
    writeSse(res, {
      type: "error",
      error: err.message || "Agent execution failed",
    });
    res.end();
  }
}

// List conversations for Navbar sidebar
app.get("/api/conversations", async (req, res) => {
  try {
    const [rows] = await pool.query(
      "SELECT id, title, created_at FROM conversations ORDER BY id DESC"
    );
    res.json(rows);
  } catch (err) {
    console.error("Failed to fetch conversations:", err);
    res.status(500).json({ error: "Failed to fetch conversations" });
  }
});

// Load messages for a conversation when clicked in Navbar
app.get("/api/conversations/:id/messages", async (req, res) => {
  try {
    const convId = Number(req.params.id);
    if (!Number.isInteger(convId) || convId <= 0) {
      return res.status(400).json({ error: "Invalid conversation ID" });
    }

    const [rows] = await pool.query(
      "SELECT id, conversation_id, role, content, tool_call_id, created_at FROM messages WHERE conversation_id = ? ORDER BY id ASC",
      [convId]
    );

    const formatted = rows
      .map((row) => {
        if (row.role === "assistant") {
          const decoded = decodeStoredAssistantContent(row.content);
          return {
            id: row.id,
            role: "assistant",
            content: decoded.text,
            tool_calls: decoded.tool_calls,
          };
        }

        return {
          id: row.id,
          role: row.role,
          content: row.content,
          tool_call_id: row.tool_call_id,
        };
      })
      // Hide tool-only/envelope messages that have no display text so chat bubbles stay clean
      .filter((msg) => !(msg.role === "tool") && !(msg.role === "assistant" && !msg.content));

    res.json(formatted);
  } catch (err) {
    console.error("Failed to fetch conversation messages:", err);
    res.status(500).json({ error: "Failed to fetch messages" });
  }
});

// Delete a conversation (ON DELETE CASCADE removes its messages automatically)
app.delete("/api/conversations/:id", async (req, res) => {
  try {
    const convId = Number(req.params.id);
    if (!Number.isInteger(convId) || convId <= 0) {
      return res.status(400).json({ error: "Invalid conversation ID" });
    }

    await pool.query("DELETE FROM conversations WHERE id = ?", [convId]);
    res.json({ success: true, id: convId });
  } catch (err) {
    console.error("Failed to delete conversation:", err);
    res.status(500).json({ error: "Failed to delete conversation" });
  }
});

// Start or continue a chat turn
app.post("/api/chat", async (req, res) => {
  try {
    const { message, conversationId, messages = [], userProfile } = req.body;

    if (!message || !String(message).trim()) {
      return res.status(400).json({ error: "Message is required" });
    }

    const activeConvId = await ensureConversation(conversationId, message);

    await saveMessage({
      conversationId: activeConvId,
      role: "user",
      content: message,
      toolCallId: null,
    });

    const lcMessages = toLangChainMessages(messages);
    lcMessages.push(new HumanMessage(message));

    await runAgentStream(res, {
      messages: lcMessages,
      userProfile,
      conversationId: activeConvId,
    });
  } catch (err) {
    console.error("POST /api/chat failed:", err);
    res.status(500).json({ error: "Failed to process chat request" });
  }
});

// Resume LangGraph turn after browser tool execution / HITL confirmation
app.post("/api/chat/tool-result", async (req, res) => {
  try {
    const {
      conversationId,
      toolCallId,
      toolName,
      result,
      messages = [],
      userProfile,
    } = req.body;

    const activeConvId = await ensureConversation(conversationId, "Tool Follow-up");
    const serializedResult =
      typeof result === "string" ? result : JSON.stringify(result ?? {});

    await saveMessage({
      conversationId: activeConvId,
      role: "tool",
      content: serializedResult,
      toolCallId: toolCallId || null,
    });

    const lcMessages = toLangChainMessages(messages);
    lcMessages.push(
      new ToolMessage({
        name: toolName,
        content: serializedResult,
        tool_call_id: toolCallId ?? "",
      })
    );

    await runAgentStream(res, {
      messages: lcMessages,
      userProfile,
      conversationId: activeConvId,
    });
  } catch (err) {
    console.error("POST /api/chat/tool-result failed:", err);
    res.status(500).json({ error: "Failed to process tool result" });
  }
});

const PORT = Number(process.env.PORT || 3001);
app.listen(PORT, () => {
  console.log(`Express + LangGraph JS server running on http://localhost:${PORT}`);
});