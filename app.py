try:
    import truststore
    truststore.inject_into_ssl()  # use the Windows certificate store (needed behind SSL inspection)
except ImportError:
    pass  # not needed on Hugging Face Spaces

from smolagents.mcp_client import MCPClient

with MCPClient(
    {"url": "https://abidlabs-mcp-tool-http.hf.space/gradio_api/mcp/sse", "transport": "sse"},
    structured_output=False,
) as tools:
    # Tools from the remote server are available
    print("\n".join(f"{t.name}: {t.description}" for t in tools))

import gradio as gr
import os

from mcp import StdioServerParameters
from smolagents import InferenceClientModel, CodeAgent, ToolCollection, MCPClient

mcp_client = MCPClient(
    {"url": "https://abidlabs-mcp-tool-http.hf.space/gradio_api/mcp/sse", "transport": "sse"}
)
try:
    tools = mcp_client.get_tools()

    model = InferenceClientModel(
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        token=os.getenv("HF_TOKEN"),
    )
    agent = CodeAgent(tools=[*tools], model=model)

    demo = gr.ChatInterface(
        fn=lambda message, history: str(agent.run(message)),
        examples=["Prime factorization of 68"],
        cache_examples=False,  # don't run the agent at startup
        title="Agent with MCP Tools",
        description="This is a simple agent that uses MCP tools to answer questions."
    )

    demo.launch()
finally:
    mcp_client.disconnect()
