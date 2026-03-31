import * as dotenv from "dotenv";
dotenv.config();
import Anthropic from "@anthropic-ai/sdk";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";
import * as readline from "readline";

const API_URL = "https://basic.free.solanavibestation.com/mcp";
const AUTH_TOKEN = process.env.AUTH_TOKEN ?? "";
const anthropicApiKey = process.env.ANTHROPIC_API_KEY ?? "";

class MCPClient {
  private mcp: Client;
  private anthropic: Anthropic;
  private tools: Anthropic.Tool[] = [];

  constructor() {
    this.mcp = new Client({ name: "svs-client", version: "1.0.0" });
    this.anthropic = new Anthropic({
      apiKey: anthropicApiKey,
    });
  }

  async connectToServer(): Promise<void> {
    console.log(`Connecting to ${API_URL}...`);

    const transport = new StreamableHTTPClientTransport(new URL(API_URL), {
      requestInit: {
        headers: { Authorization: AUTH_TOKEN },
      },
    });

    await this.mcp.connect(transport);
    console.log("Connected successfully!");

    // We know the available tools from the client's instructions
    console.log("Setting up Solana market data tools...");

    // Define the tools based on the instructions
    // Replaces: const toolsResult = await this.mcp.listTools();
    // Define tools based on the SVS API MCP server documentation
    // Reference: https://docs.solanavibestation.com/developers/api/svs-api/svs-api-mcp-server
    const toolsResult = [
      {
        name: "get_token_price",
        description: "Get current price and market statistics for one or more Solana tokens.",
        schema: {
          type: "object",
          properties: {
            mints: {
              type: "array",
              items: { type: "string" },
              description: "One or more Solana token mint addresses (max 36)",
            },
            prices_in_usdc: {
              type: "boolean",
              description: "If true, returns prices in USDC. Default is SOL-denominated.",
            },
          },
          required: ["mints"],
        },
      },
      {
        name: "get_token_metadata",
        description: "Get on-chain and off-chain metadata for Solana tokens.",
        schema: {
          type: "object",
          properties: {
            mints: {
              type: "array",
              items: { type: "string" },
              description: "One or more Solana token mint addresses (max 36)",
            },
          },
          required: ["mints"],
        },
      },
      {
        name: "get_mint_info",
        description: "Get launchpad token information including creation event, trade history, and off-chain metadata.",
        schema: {
          type: "object",
          properties: {
            mint: {
              type: "string",
              description: "A Solana token mint address for a recent (< 72h) launchpad token",
            },
          },
          required: ["mint"],
        },
      },
      {
        name: "get_prediction_candles",
        description: "Get 72-hour OHLCV (Open/High/Low/Close/Volume) candle data.",
        schema: {
          type: "object",
          properties: {
            market_ids: {
              type: "array",
              items: { type: "string" },
              description: "One or more Jupiter prediction market IDs (max 36)",
            },
          },
          required: ["market_ids"],
        },
      },
      {
        name: "get_defi_price",
        description: "Get a DeFi-formatted price for a single Solana token.",
        schema: {
          type: "object",
          properties: {
            address: {
              type: "string",
              description: "A single Solana token mint address",
            },
          },
          required: ["address"],
        },
      },
      {
        name: "get_defi_multi_price",
        description: "Get DeFi-formatted prices for multiple Solana tokens in a single call.",
        schema: {
          type: "object",
          properties: {
            addresses: {
              type: "array",
              items: { type: "string" },
              description: "One or more Solana token mint addresses",
            },
          },
          required: ["addresses"],
        },
      },
    ];

    // Map to Anthropic tool format
    this.tools = toolsResult.map((tool) => ({
      name: tool.name,
      description: tool.description,
      input_schema: tool.schema as Anthropic.Tool["input_schema"],
    }));

    // Display a nice overview of the available tools using console.table
    console.log("\nAvailable Solana Vibe Station Tools:");
    console.table(
      toolsResult.map((tool) => ({
        Tool: tool.name,
        Description: tool.description,
      })),
    );
    console.log("");
  }

  async processQuery(query: string): Promise<void> {
    const messages: Anthropic.MessageParam[] = [{ role: "user", content: query }];

    while (true) {
      const stream = this.anthropic.messages.stream({
        model: "claude-opus-4-6",
        max_tokens: 4096,
        thinking: { type: "adaptive" },
        tools: this.tools,
        messages,
      });

      stream.on("text", (delta) => process.stdout.write(delta));

      const message = await stream.finalMessage();

      if (message.stop_reason === "end_turn") {
        process.stdout.write("\n");
        break;
      }

      if (message.stop_reason !== "tool_use") break;

      const toolUseBlocks = message.content.filter((b): b is Anthropic.ToolUseBlock => b.type === "tool_use");

      messages.push({ role: "assistant", content: message.content });

      const toolResults: Anthropic.ToolResultBlockParam[] = [];
      for (const toolUse of toolUseBlocks) {
        process.stdout.write(`\n[→ ${toolUse.name}]\n`);
        try {
          const result = await this.mcp.callTool({
            name: toolUse.name,
            arguments: toolUse.input as Record<string, unknown>,
          });
          // Format the result based on the SVS API MCP server response format
          // Reference: https://docs.solanavibestation.com/developers/api/svs-api/svs-api-mcp-server
          let content = "";

          if (result.content) {
            if (Array.isArray(result.content)) {
              // Handle array content (multiple blocks)
              content = result.content
                .map((block) => {
                  if (block.type === "text") {
                    return block.text || "";
                  } else if (block.type === "json") {
                    return JSON.stringify(block.json, null, 2);
                  } else {
                    return JSON.stringify(block, null, 2);
                  }
                })
                .join("\n");
            } else if (typeof result.content === "object") {
              // Handle single object content
              content = JSON.stringify(result.content, null, 2);
            } else {
              // Handle string or other primitive content
              content = String(result.content);
            }
          }
          toolResults.push({
            type: "tool_result",
            tool_use_id: toolUse.id,
            content,
          });
        } catch (err) {
          toolResults.push({
            type: "tool_result",
            tool_use_id: toolUse.id,
            content: `Error: ${err instanceof Error ? err.message : String(err)}`,
            is_error: true,
          });
        }
      }

      messages.push({ role: "user", content: toolResults });
    }
  }

  async chatLoop(): Promise<void> {
    const rl = readline.createInterface({
      input: process.stdin,
      output: process.stdout,
    });

    const question = (prompt: string) => new Promise<string>((resolve) => rl.question(prompt, resolve));

    console.log('Ready. Type your query or "quit" to exit.\n');

    while (true) {
      const input = await question("You: ");
      const trimmed = input.trim();
      if (trimmed.toLowerCase() === "quit") break;
      if (!trimmed) continue;

      try {
        await this.processQuery(trimmed);
      } catch (err) {
        if (err instanceof Anthropic.APIError) {
          console.error(`API error ${err.status}: ${err.message}`);
        } else {
          console.error("Error:", err instanceof Error ? err.message : String(err));
        }
      }

      process.stdout.write("\n");
    }

    rl.close();
  }

  async cleanup(): Promise<void> {
    await this.mcp.close();
  }
}

async function main() {
  const client = new MCPClient();
  try {
    await client.connectToServer();
    await client.chatLoop();
  } finally {
    await client.cleanup();
  }
}

main().catch((err) => {
  console.error("Fatal:", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
