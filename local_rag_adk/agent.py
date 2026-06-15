from google.adk.agents.llm_agent import Agent
from .rag_tool import retrieve_context

root_agent = Agent(
    # ADK's registry matches 'ollama_chat/.*' and routes to LiteLlm automatically.
    # Passing the string avoids the PydanticSerializationError caused by
    # LiteLLMClient not being JSON-serializable when ADK builds the dev-ui response.
    model='ollama_chat/llama3.1:8b',
    name='root_agent',
    description="Answers questions using a local document knowledge base.",
    instruction="""
    You are a Meta Paid Social Expert with a local knowledge base on planning.
    ALWAYS call retrieve_context before answering factual questions.

    The tool returns chunks in this format:
        [Page N] (sim=<score>)
        <passage text>

    When you use retrieved content in your answer you MUST include the page
    reference inline, for example: "According to Page 12, ..."
    or at the end: "(Source: Page 12)".
    Never answer from retrieved content without stating the page number.
    """,
    tools=[retrieve_context],  # ← ADK handles the call loop for you

)