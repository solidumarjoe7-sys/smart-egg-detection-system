import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

// Lazy initialization of Gemini AI to prevent crash on startup if key is missing
let aiClient: GoogleGenAI | null = null;
function getAI(): GoogleGenAI {
  if (!aiClient) {
    const key = process.env.GEMINI_API_KEY;
    if (!key) {
      throw new Error("GEMINI_API_KEY environment variable is required");
    }
    aiClient = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return aiClient;
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: "20mb" }));

  // API Route: AI Egg Classification (Gemini Vision Multimodal Mode)
  app.post("/api/classify-egg", async (req, res) => {
    try {
      const { imageBase64, batchName } = req.body;
      if (!imageBase64) {
        return res.status(400).json({ error: "Missing imageBase64 in request body" });
      }

      const ai = getAI();

      // Clean base64 header if present
      const cleanBase64 = imageBase64.replace(/^data:image\/\w+;base64,/, "");

      const responseSchema = {
        type: Type.OBJECT,
        properties: {
          category: {
            type: Type.STRING,
            description: "Must be exactly one of: 'Fresh Egg (0-3 days)', '1 Week Egg', '2 Weeks Egg', or 'Old / Baog Egg (Not Fertile)'.",
          },
          confidence: {
            type: Type.NUMBER,
            description: "Confidence percentage from 65 to 99.8.",
          },
          fertilityStatus: {
            type: Type.STRING,
            description: "Must be: 'Fertile', 'Not Fertile / Baog', or 'Uncertain / Table Egg'.",
          },
          colorIndicator: {
            type: Type.STRING,
            description: "Must be: 'green' (Fresh), 'yellow' (Week 1), 'orange' (Week 2), or 'red' (Old/Baog).",
          },
          eggQualityScore: {
            type: Type.INTEGER,
            description: "Overall quality rating out of 100.",
          },
          airCellSizeMm: {
            type: Type.NUMBER,
            description: "Estimated air cell depth in millimeters (e.g. 3.2 for fresh, 7.5 for week 2).",
          },
          yolkAppearance: {
            type: Type.STRING,
            description: "Visual analysis of yolk shadow opacity or shell bloom/cuticle condition.",
          },
          recommendation: {
            type: Type.STRING,
            description: "Clear Taglish advice on storage or consumption (e.g., 'Gawin nang sunny side up o ilagay sa ref agad').",
          },
          fertilityWarning: {
            type: Type.STRING,
            description: "Optional warning note if egg shows signs of hairline cracks, spoil risk, or infertility.",
          }
        },
        required: ["category", "confidence", "fertilityStatus", "colorIndicator", "eggQualityScore", "airCellSizeMm", "yolkAppearance", "recommendation"],
      };

      const systemInstruction = `You are an expert Poultry Agricultural AI and Teachable Machine classifier specializing in egg age detection and candling/surface quality inspection.
Analyze the provided egg image accurately. Classify it into one of the 4 strict classes:
1. Fresh Egg (0–3 days) [Green indicator]
2. 1 Week Egg [Yellow indicator]
3. 2 Weeks Egg [Orange indicator]
4. Old / Baog Egg (Not Fertile / Infertile / Spoiled) [Red indicator]

Give a realistic high confidence score (usually between 85% and 98.5%). Provide clear, helpful Taglish explanations suitable for Filipino farmers and home poultry keepers.`;

      const aiResponse = await ai.models.generateContent({
        model: "gemini-3.5-flash",
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: "image/jpeg",
                data: cleanBase64,
              },
            },
            {
              text: `Please inspect this egg image (Batch: ${batchName || "Standard Scan"}). Classify age, fertility status, and freshness.`,
            },
          ],
        },
        config: {
          systemInstruction,
          responseMimeType: "application/json",
          responseSchema,
          temperature: 0.2,
        },
      });

      const jsonText = aiResponse.text?.trim();
      if (!jsonText) {
        throw new Error("Empty response from AI model");
      }

      const parsedData = JSON.parse(jsonText);
      res.json({ success: true, result: parsedData });
    } catch (error: any) {
      console.error("Egg classification error:", error);
      res.status(500).json({ error: error.message || "Failed to classify egg image" });
    }
  });

  // Health route
  app.get("/api/health", (req, res) => {
    res.json({ status: "online", service: "Smart Egg Detection AI Engine" });
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`🥚 Smart Egg Detection Server running on http://localhost:${PORT}`);
  });
}

startServer();
