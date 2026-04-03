from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from dotenv import load_dotenv
from langsmith import traceable
from langchain.chat_models import init_chat_model

load_dotenv()


MAX_ITERATIONS = 10
MODEL = "qwen/qwen3.5-9b"


@tool
def get_product_price(product: str) -> float:
    """ Look up the price of a product in the Catalogue."""

    print(f"Looking up price for {product}...")
    prices = {'laptop': 999.99, 'phone': 499.99, 'tablet': 299.99}
    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """ Apply a discount to a price."""

    print(f"Applying {discount_tier}% discount to {price}...")
    discount_percentage = {"bronze": 5, "silver": 10,
                           "gold": 15}.get(discount_tier, 0)
    return round(price * (1 - discount_percentage / 100), 2)


# Agent loop
@traceable(name="agent_loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tools}
    print(f"Available tools: {list(tools_dict.keys())}")

    # Connect to LM Studio local server

    llm = init_chat_model(
        model="ollama:{MODEL}",  # E.g., "llama-3-8b"
        model_provider="openai",
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",  # API key is required but can be dummy text
        temperature=0
    )

    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 50)

    messages = [SystemMessage(
        content="You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one.")]
    messages.append(HumanMessage(content=question))

    for i in range(1, MAX_ITERATIONS + 1):
        print(f"Iteration {i}")
        ai_message = llm_with_tools.invoke(messages)
        # print(f"AI: {ai_message}")

        tool_calls = ai_message.tool_calls
        # print(f"Tool calls: {tool_calls}")

        if not tool_calls:
            print("No tool calls, final answer:")
            print(ai_message.content)
            return ai_message.content

        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"Calling tool: {tool_name} with args: {tool_args}")

        tool_to_use = tools_dict.get(tool_name)
        if not tool_to_use:
            print(f"Tool {tool_name} not found.")
            raise ValueError(f"Tool {tool_name} not found.")

        observation = tool_to_use.invoke(tool_args)
        print(f"Observation: {observation}")

        messages.append(ai_message)
        messages.append(ToolMessage(content=str(
            observation), tool_call_id=tool_call_id))

    return None


if __name__ == "__main__":
    question = "What is the price of a laptop and what is the discounted price after applying a gold discount?"
    result = run_agent(question)
    print(f"Final result: {result}")
