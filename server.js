import "dotenv/config";
import express, { json } from "express";
import cors from "cors";
import OpenAI from "openai";
import mysql from "mysql2/promise";

const MODEL = process.env.GEMINI_MODEL || "gemini-3.8-flash";
const SYSTEM_PROMPT = "You are a helpful assistant.";
const MAX_HISTORY = 40;

const client = new OpenAI({
  apiKey: process.env.GEMINI_API_KEY,
  baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
}); // reads API_KEY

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
  }),
);

const pool = mysql.createPool({
  host: process.env.DB_HOST || "127.0.0.1",
  user: process.env.DB_USER,
  password: process.env.DB_PASSWORD,
  database: process.env.DB_NAME || "chat_db",
  waitForConnections: true,
  connectionLimit: 10,
});

//Loading all convos
app.get("/api/conversations", async (req, res) => {
  try {
    const [rows] = await pool.execute(
      "SELECT * FROM conversations ORDER BY id DESC",
    );
    res.json(rows);
  } catch (err) {
    console.error(err);
    (res.status(500), json({ error: "Database error!" }));
  }
});

//Getting a specific message using id
app.get("/api/conversations/:id/messages", async (req, res) => {
  try {
    const [rows] = await pool.execute(
      "SELECT role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY id",
      [req.params.id],
    );
    res.json(rows);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Database failure!" });
  }
});

//Delete a convo using id
app.delete("/api/conversations/:id", async (req, res) => {
  try {
    const [rows] = await pool.execute("DELETE FROM conversations WHERE id =?", [
      req.params.id,
    ]);
    res.sendStatus(204);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Database failure!" });
  }
});

// --- Chat (streams tokens via Server-Sent Events) ---
app.post("/api/chat", async (req, res) => {
  const { message } = req.body;
  let { conversationId } = req.body;
  if (!message?.trim())
    return res.status(400).json({ error: "message required" });

  let history;
  try {
    if (!conversationId) {
      const [result] = await pool.execute(
        "INSERT INTO conversations (title) VALUES (?)",
        [message.slice(0, 60)],
      );
      conversationId = result.insertId;
    }

    await pool.execute(
      "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
      [conversationId, "user", message],
    );

    [history] = await pool.query(
      `SELECT role, content FROM (
         SELECT id, role, content FROM messages
         WHERE conversation_id = ? ORDER BY id DESC LIMIT ?
       ) AS recent ORDER BY id`,
      [conversationId, MAX_HISTORY],
    );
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

  let full = "";
  try {
    const stream = await client.chat.completions.create({
      model: MODEL,
      stream: true,
      max_tokens: 2048,
      messages: [{ role: "system", content: SYSTEM_PROMPT }, ...history],
    });

    res.on("close", () => stream.controller.abort());

    for await (const chunk of stream) {
      const text = chunk.choices[0]?.delta?.content;
      if (text) {
        full += text;
        send({ type: "delta", text });
      }
    }

    await pool.execute(
      "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
      [conversationId, "assistant", full],
    );
    send({ type: "done" });
  } catch (error) {
    console.error("AI API error:", error);
    if (error.status === 429) {
      res.write(
        `data: ${JSON.stringify({ type: "error", text: "Rate limit reached. Please wait a moment before trying again." })}\n\n`,
      );
    } else if (error.status === 503) {
      res.write(
        `data: ${JSON.stringify({ type: "error", text: "AI service is currently busy. Please try again shortly." })}\n\n`,
      );
    } else {
      res.write(
        `data: ${JSON.stringify({ type: "error", text: "An error occurred while generating a response." })}\n\n`,
      );
    }
    send({ type: "error", error: err.message });
  } finally {
    res.end();
  }
});

app.listen(process.env.PORT || 3001, () =>
  console.log(`API running on http://localhost:${process.env.PORT || 3001}`),
);
